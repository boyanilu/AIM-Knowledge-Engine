import json
from types import SimpleNamespace

import pytest

from aimlab.sag._reuse_artifacts import decode_artifact
from aimlab.sag._source_reuse import extraction_fingerprint
from aimlab.sag.core.adapters.models import ModelReuseIdentity
from aimlab.sag.modules.extract import parser
from aimlab.sag.modules.extract.artifacts import PreparedExtractionInput
from aimlab.sag.operations import SourceImageIdentity


def test_canonical_pass_rebinds_recovery_halves_and_removes_reason():
    assert hasattr(parser.ResultParser, "bind_artifact"), "missing canonical binder"
    from aimlab.sag.modules.extract.artifacts import (
        CanonicalExtractionOutput,
        ExtractionPassArtifact,
    )
    from aimlab.sag.modules.extract.config import ExtractConfig, ExtractionWritePlan

    output = CanonicalExtractionOutput.from_validated(
        {
            "type": "response",
            "data": {
                "items": [
                    {
                        "reason": "secret",
                        "title": "one",
                        "content": "fact",
                        "references": [1],
                        "entities": [],
                        "children": [],
                    }
                ]
            },
        }
    )
    first = ExtractionPassArtifact(output=output, ordinals=(1,), effective_contents=("first half",))
    binder = parser.ResultParser(
        ExtractConfig(
            storage_mode="normal",
            write_plan=ExtractionWritePlan.from_storage_mode("normal"),
            data_source_id="ds",
            source_type="ARTICLE",
            source_id="src",
            source_version="v",
            chunk_ids=("chunk",),
        ),
        session_factory=object(),
    )
    events = binder.bind_artifact(
        (first,),
        [SimpleNamespace(id="new-section", content="whole")],
        parser.ParseContext("ds", "ARTICLE", "new-source", "new-chunk"),
    )
    assert events[0].references == ["new-section"]
    assert "reason" not in events[0].extra_data["raw_data"]
    assert events[0].source_id == "new-source"


def _input(content):
    return PreparedExtractionInput(
        json.dumps([{"role": "user", "content": content}]), "{}", "article", "x", "en"
    )


def test_unverified_actual_image_input_cannot_reuse():
    key = extraction_fingerprint(
        _input("![a](https://images/a.png)"),
        identity=ModelReuseIdentity("test", "http://local", "m", "{}", "v1"),
        entity_contract="x",
        semantic_options={},
    )
    assert key is None


def test_verified_image_hash_can_ignore_delivery_url_change_only():
    identity = ModelReuseIdentity("test", "http://local", "m", "{}", "v1")

    def key(url, digest):
        return extraction_fingerprint(
            _input("![a](" + url + ")"),
            identity=identity,
            entity_contract="x",
            semantic_options={},
            image_identities=(
                SourceImageIdentity(
                    delivery_url=url, content_sha256=digest, size_bytes=1, media_type="image/png"
                ),
            ),
        )

    assert key("https://images/a?version=1", "a" * 64) == key(
        "https://images/a?version=2", "a" * 64
    )
    assert key("https://images/a?version=1", "a" * 64) != key(
        "https://images/a?version=1", "b" * 64
    )


@pytest.mark.parametrize(
    "field,value",
    [("schema_version", True), ("rank", True), ("rank", 2**63), ("schema_version", "1")],
)
def test_invalid_artifact_is_safe_miss(field, value):
    raw = {
        "schema_version": 1,
        "data_source_id": "ds",
        "logical_source_id": "doc",
        "source_id": "src",
        "generation_id": "gen",
        "rank": 0,
        "extraction": None,
        "vectors": [],
    }
    raw[field] = value
    assert decode_artifact(raw) is None


def test_self_consistent_foreign_vector_binding_is_not_valid_cache():
    raw = {
        "schema_version": 1,
        "data_source_id": "ds",
        "logical_source_id": "doc",
        "source_id": "src",
        "generation_id": "gen",
        "rank": 0,
        "extraction": None,
        "vectors": [
            {
                "collection": "source_chunks",
                "record_id": "old",
                "field": "content_vector",
                "key": "a" * 64,
                "dimensions": 2,
                "generation_id": "foreign-gen",
                "source_id": "foreign-source",
                "data_source_id": "foreign-ds",
            }
        ],
    }
    assert decode_artifact(raw) is None


@pytest.mark.parametrize(
    "html", ['<img src="https://images/a.png">', "<IMG SRC='https://images/a.png'>"]
)
def test_json_encoded_actual_html_image_requires_verified_identity(html):
    identity = ModelReuseIdentity("test", "http://local", "m", "{}", "v1")
    prepared = _input(json.dumps({"data": {"items": [{"content": html}]}}))
    assert (
        extraction_fingerprint(
            prepared, identity=identity, entity_contract="x", semantic_options={}
        )
        is None
    )


def test_verified_json_encoded_html_image_uses_content_identity():
    identity = ModelReuseIdentity("test", "http://local", "m", "{}", "v1")

    def key(url):
        return extraction_fingerprint(
            _input(json.dumps({"data": {"items": [{"content": '<img src="' + url + '">'}]}})),
            identity=identity,
            entity_contract="x",
            semantic_options={},
            image_identities=(
                SourceImageIdentity(
                    delivery_url=url, content_sha256="a" * 64, size_bytes=1, media_type="image/png"
                ),
            ),
        )

    assert key("https://images/a?version=1") == key("https://images/a?version=2")


@pytest.mark.parametrize(
    "content",
    [
        "<img src=https://images/a.png>",
        '![a](https://images/a.png "title")',
        "![a][image-reference]",
    ],
)
def test_unsupported_actual_image_forms_are_safe_miss(content):
    assert (
        extraction_fingerprint(
            _input(json.dumps({"data": {"items": [{"content": content}]}})),
            identity=ModelReuseIdentity("test", "http://local", "m", "{}", "v1"),
            entity_contract="x",
            semantic_options={},
        )
        is None
    )
