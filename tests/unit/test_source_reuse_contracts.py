import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aimlab.sag import operations
from aimlab.sag._operation_store import _payload_digest, _semantic_payload
from aimlab.sag.exceptions import ValidationError


def test_public_reuse_contract_and_legacy_bytes():
    assert hasattr(operations, "SourceReuseOptions"), "missing public reuse contract"
    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures/source_reuse/operation_0_13_0.json").read_text()
    )
    request = operations.ProcessSourceRequest.model_validate(fixture["request"])
    assert request.model_dump(mode="json") == fixture["request"]
    assert _semantic_payload(request) == fixture["semantic_payload"]
    assert _payload_digest(request) == fixture["payload_digest"]


def test_reuse_time_and_images_are_validated_and_frozen():
    assert hasattr(operations, "SourceReuseOptions"), "missing public reuse contract"
    with pytest.raises(ValidationError):
        operations.SourceReuseOptions(
            logical_source_id="document", reference_time=datetime(2026, 1, 1)
        )
    image = operations.SourceImageIdentity(
        delivery_url="https://example.test/a.png",
        content_sha256="a" * 64,
        size_bytes=0,
        media_type="image/png",
    )
    value = operations.SourceReuseOptions(
        logical_source_id="document",
        reference_time=datetime(2026, 1, 1, tzinfo=UTC),
        image_identities=(image,),
    )
    assert value.reference_time.tzinfo is UTC
    assert isinstance(value.image_identities, tuple)
    with pytest.raises(ValidationError):
        operations.SourceImageIdentity(
            delivery_url="x", content_sha256="no", size_bytes=-1, media_type="image/png"
        )


@pytest.mark.parametrize("digest", ["A" * 64, " " + "a" * 64])
def test_image_identity_requires_canonical_digest(digest):
    with pytest.raises(ValidationError):
        operations.SourceImageIdentity(
            delivery_url="https://test/a",
            content_sha256=digest,
            size_bytes=1,
            media_type="image/png",
        )


@pytest.mark.parametrize("value", [True, "1", -1, 2**63])
def test_summary_counters_are_strict_and_bounded(value):
    with pytest.raises(ValidationError):
        operations.ProcessingReuseSummary(extraction_total=value)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf")])
def test_summary_times_are_finite(value):
    with pytest.raises(ValidationError):
        operations.ProcessingReuseSummary(parse_seconds=value)


@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_summary_schema_version_is_strict(value):
    with pytest.raises(ValidationError):
        operations.ProcessingReuseSummary(schema_version=value)
