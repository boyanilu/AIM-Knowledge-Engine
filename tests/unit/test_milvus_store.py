"""Milvus REST v2 contracts. No endpoint or application settings are required."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone

import httpx
import pytest

from aimlab.sag.config import MilvusVectorConfig
from aimlab.sag.core.adapters.models import Filter, VectorQuery, VectorRecord
from aimlab.sag.core.storage.milvus_store import (
    MilvusBackend,
    _definition,
    _entity,
    _expression,
    _record,
    _validate,
)
from aimlab.sag.core.storage.repositories.search_scope import (
    ActiveGeneration,
    ActiveGenerationScope,
    active_generation_vector_filter,
)
from aimlab.sag.exceptions import InvalidInputError, StorageError, StorageSchemaMismatchError

_EVENTS = "event_vectors_wide"
_CHUNKS = "source_chunks"
_IMAGES = "document_images"


@pytest.fixture
def endpoint():
    requests = []
    replies = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path.startswith("/v2/vectordb/")
        requests.append(
            (request.url.path.removeprefix("/v2/vectordb/"), json.loads(request.content))
        )
        return httpx.Response(200, json=replies.pop(0))

    config = MilvusVectorConfig(url="http://127.0.0.1:19530", namespace="testmilvus")
    backend = MilvusBackend(config, language="zh")
    backend.close()
    with httpx.Client(base_url=config.url, transport=httpx.MockTransport(handle)) as client:
        backend.client = client
        yield backend, requests, replies
    assert not replies


def test_multi_vector_schema_and_language_are_verified_before_reuse():
    body = _definition(_EVENTS, 2560, "zh")
    schema = body["schema"]
    assert body["params"]["consistencyLevel"] == "Strong"
    assert [
        (f["fieldName"], f["nullable"], f["elementTypeParams"]["dim"])
        for f in schema["fields"]
        if f["dataType"] == "FloatVector"
    ] == [("title_vector", True, "2560"), ("content_vector", True, "2560")]
    assert {idx["fieldName"] for idx in body["indexParams"] if idx["metricType"] == "BM25"} == {
        "bm25_title",
        "bm25_summary",
        "bm25_content",
    }
    # Describe returns field parameters as key/value pairs and a numeric function type.
    description = {
        "autoId": False,
        "enableDynamicField": False,
        "consistencyLevel": "Strong",
        "fields": [
            {
                "name": field["fieldName"],
                "type": field["dataType"],
                "primaryKey": field.get("isPrimary", False),
                "nullable": field.get("nullable", False),
                "params": [
                    {"key": k, "value": v} for k, v in field.get("elementTypeParams", {}).items()
                ],
            }
            for field in schema["fields"]
        ],
        "indexes": body["indexParams"],
        "functions": [{**fn, "type": 1} for fn in schema["functions"]],
    }
    assert _validate(_EVENTS, description, "zh") == 2560
    with pytest.raises(StorageSchemaMismatchError):
        _validate(_EVENTS, description, "en")
    description["functions"][0]["inputFieldNames"] = ["f_title"]
    with pytest.raises(StorageSchemaMismatchError):
        _validate(_EVENTS, description, "zh")


def test_projection_preserves_float32_nulls_and_image_identity():
    data = {"content": "短文", "heading": None, "tags": [], "metadata": {"nested": 123}}
    row = _entity(
        _CHUNKS, VectorRecord("chunk", data, {"content_vector": [0.31234568, -0.45678902]})
    )
    assert row["heading_vector"] is None and row["f_heading"] == ""
    assert "content_vector" in row["aux"]["present"]
    assert "heading_vector" not in row["aux"]["present"]
    restored = _record(_CHUNKS, row, True)
    assert restored.payload == data
    assert restored.vectors == {"content_vector": [0.3123456835746765, -0.4567890167236328]}
    images = [
        VectorRecord(k, {"id": "same", "identity_key": k}, {"vector": [1.0, 0.0]})
        for k in ("a", "b")
    ]
    assert [_record(_IMAGES, _entity(_IMAGES, r), True) for r in images] == images
    with pytest.raises(InvalidInputError, match="65535"):
        _entity(_CHUNKS, VectorRecord("too-big", {"content": "大" * 22000}))


def test_dates_presence_and_json_membership_use_typed_fields():
    row = _entity(
        _EVENTS, VectorRecord("a", {"created_time": "2026-10-02T01:02:03", "tags": ["a"]})
    )
    start = datetime(2026, 10, 2, 9, 2, 3, tzinfo=timezone(timedelta(hours=8)))
    expr = _expression(
        _EVENTS,
        Filter.all(
            Filter.range("created_time", gte=start, lt=datetime(2027, 1, 1, tzinfo=UTC)),
            Filter.one_of("tags", ["a", "b"]),
            Filter.negate(Filter.exists("title_vector")),
            Filter.eq("generation_id", ""),
        ),
    )
    assert f'f_created_time >= "{row["f_created_time"]}"' in expr
    assert 'json_contains_any(aux["tags"], ["a","b"])' in expr
    assert 'not (json_contains(aux["present"], "title_vector"))' in expr
    assert 'json_contains(aux["present"], "generation_id") and f_generation_id == ""' in expr
    assert _expression(_EVENTS, Filter.one_of("id", [])) == 'id < ""'
    with pytest.raises(InvalidInputError):
        _expression(_EVENTS, Filter.eq('id" or true', "abc"))


@pytest.mark.parametrize("owners", [("alpha",), ("alpha", "beta")])
def test_large_manifest_keeps_source_generation_and_owner_paired(owners):
    active = tuple(
        ActiveGeneration(owners[n % len(owners)], f'source"{n}', f"g{n}") for n in range(35)
    )
    managed = tuple((g.data_source_id, g.source_id) for g in active)
    scope = ActiveGenerationScope(owners, active, managed)
    expr = _expression(_CHUNKS, active_generation_vector_filter(scope))
    key = "active" if len(owners) == 2 else "generation_pair"
    assert f'aux["{key}"] in ' in expr
    for gen in ("g0", "g1"):
        row = _entity(
            _CHUNKS,
            VectorRecord(
                "id", {"data_source_id": "alpha", "source_id": 'source"0', "generation_id": gen}
            ),
        )
        assert (json.dumps(row["aux"][key]) in expr) == (gen == "g0")
    assert 'not (json_contains(aux["present"], "generation_id"))' in expr
    if len(owners) == 2:
        assert 'aux["managed"] in ' in expr


def test_bm25_and_cosine_apply_filters_before_ranking(endpoint):
    db, requests, replies = endpoint
    filters = Filter.all(Filter.eq("source_id", "paper"), Filter.eq("generation_id", "live"))

    def reply(*pairs):
        return {
            "code": 0,
            "data": [{"id": k, "payload": "{}", "distance": score} for k, score in pairs],
        }

    replies.extend(
        [reply(("a", 2), ("b", 1)), reply(("b", 2.5), ("c", 2)), reply(("b", 4), ("d", 0))]
    )
    hits = db.search(
        _EVENTS,
        VectorQuery(
            text="温度", text_fields=("title^3", "summary^2", "content"), filters=filters, limit=2
        ),
    )
    assert [(h.id, h.score) for h in hits] == [("a", 6), ("b", 5)]
    assert [body["annsField"] for _, body in requests] == [
        "bm25_title",
        "bm25_summary",
        "bm25_content",
    ]
    replies.append(reply(("a", 0.2), ("b", -1)))
    hits = db.search(
        _EVENTS,
        VectorQuery(vector=[1.0, 0.0], vector_field="title_vector", filters=filters, limit=2),
    )
    assert [h.score for h in hits] == pytest.approx([0.6, 0.0])
    assert requests[-1][1]["searchParams"]["metricType"] == "COSINE"
    for path, body in requests:
        assert path == "entities/search"
        assert body["collectionName"] == "testmilvus__event_vectors_wide"
        assert body["filter"] == '(f_source_id == "paper") and (f_generation_id == "live")'
        assert body["consistencyLevel"] == "Strong" and body["limit"] == 2
        assert body["outputFields"] == ["id", "payload"]


def test_released_collection_is_loaded_once_on_demand(endpoint):
    db, requests, replies = endpoint
    replies.extend(
        [
            {"code": 101},
            {"code": 0, "data": {}},
            {"code": 0, "data": {"loadState": "LoadStateLoaded"}},
            {"code": 101},
        ]
    )
    with pytest.raises(StorageError, match="code 101"):
        db.publish(_CHUNKS)
    assert [path for path, _ in requests] == [
        "entities/query",
        "collections/load",
        "collections/get_load_state",
        "entities/query",
    ]
    assert requests[0] == requests[-1]


def test_scan_uses_escaped_keyset_and_rejects_nonprogress(endpoint):
    db, requests, replies = endpoint
    primary = 'a"b\\c'
    page = {"code": 0, "data": [{"id": primary, "payload": "{}"}]}
    replies.extend([page, page])
    stream = db.scan(_IMAGES, Filter.eq("source_key", "src"), include_vectors=False, batch_size=1)
    assert next(stream).id == primary
    with pytest.raises(StorageError, match="increasing"):
        next(stream)
    assert requests[1][1]["filter"] == f'(f_source_key == "src") and id > {json.dumps(primary)}'
    assert "offset" not in requests[1][1]


def test_delete_and_error_handling_fail_closed(endpoint):
    db, requests, replies = endpoint
    db.delete(_IMAGES, [])
    with pytest.raises(InvalidInputError):
        db.delete_filtered(_IMAGES, Filter.all())
    assert not requests
    replies.append({"code": 0, "data": {"deleteCount": 1}})
    db.delete_filtered(
        _IMAGES,
        Filter.all(
            Filter.eq("publication_key", "a"), Filter.negate(Filter.one_of("url_key", ["b"]))
        ),
    )
    assert requests[0][0] == "entities/delete"
    assert requests[0][1]["filter"] == '(f_publication_key == "a") and (not (f_url_key in ["b"]))'
    replies.append({"code": 0, "data": {"insertCount": 0}})
    with pytest.raises(StorageError, match="Incomplete"):
        db.write(_IMAGES, [VectorRecord("id", {}, {"vector": [1.0, 0.0]})], insert_only=True)
    replies.append({"code": 200, "message": "private record content"})
    with pytest.raises(StorageError, match="code 200") as exc:
        db.dimensions(_IMAGES)
    assert "private" not in str(exc.value)
    replies.append({"code": 0})
    with pytest.raises(StorageError, match="publication"):
        db.publish(_IMAGES)
