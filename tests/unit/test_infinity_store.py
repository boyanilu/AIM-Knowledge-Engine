"""Infinity HTTP adapter contracts. No service or credentials are required."""

from __future__ import annotations

from array import array
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from aimlab.sag.config import InfinityVectorConfig
from aimlab.sag.core.adapters.models import Filter, VectorQuery, VectorRecord, _GenerationPairs
from aimlab.sag.core.storage.infinity_filters import project, where
from aimlab.sag.core.storage.infinity_store import (
    InfinityBackend,
    _columns,
    _decode,
    _encode,
    _indexes,
)
from aimlab.sag.core.storage.remote_backend import PartialWriteError
from aimlab.sag.exceptions import InvalidInputError, StorageError, StorageSchemaMismatchError

CHUNKS = "source_chunks"
EVENTS = "event_vectors_wide"


@pytest.fixture
def backend(monkeypatch):
    config = InfinityVectorConfig(url="http://127.0.0.1:23820", namespace="unit")
    client = InfinityBackend(config, language="zh")
    calls: list[tuple[str, str, Any]] = []
    replies: list[dict[str, Any]] = []

    def request(method, path, **options):
        calls.append((method, path, options["json"]))
        reply = replies.pop(0)
        return httpx.Response(
            reply.pop("status", 200),
            json={"error_code": 0, **reply},
            request=httpx.Request(method, config.url + path),
        )

    monkeypatch.setattr(client, "request", request)
    try:
        yield client, calls, replies
    finally:
        client.close()


def _chunk(key: str) -> VectorRecord:
    return VectorRecord(
        key,
        {
            "source_id": "doc",
            "generation_id": None,
            "content": "液压油温度",
            "details": {"value": None},
        },
        {"content_vector": [1.0, 0.0]},
    )


def _row(key: str, **scores: float) -> list[dict]:
    row = _encode(CHUNKS, _chunk(key))
    row["v_content_vector"] = "[1.0,0.0]"
    row["v_heading_vector"] = "null"
    return [{k: v} for k, v in {**row, **scores}.items()]


def test_filters_project_atomic_generations_arrays_and_utc_values():
    key = "轴承'β\\\0"
    metadata = {
        "entity_ids": [key, "abc"],
        "start_time": "2026-01-02T08:00:00+08:00",
        "source_id": key,
        "generation_id": "x",
    }
    row = project(EVENTS, VectorRecord(key, metadata))
    paired = where(EVENTS, _GenerationPairs.matching([(key, "x"), ("other", "y")]))
    assert row["active_pair"] in paired
    assert (
        project(EVENTS, VectorRecord("a", {**metadata, "generation_id": "y"}))["active_pair"]
        not in paired
    )
    clause = where(
        EVENTS,
        Filter.all(
            Filter.eq("id", key),
            Filter.one_of("entity_ids", [key]),
            Filter.negate(Filter.exists("end_time")),
            Filter.range("start_time", gte=datetime(2026, 1, 2, tzinfo=UTC)),
        ),
    )
    assert key not in clause and row["f_id"] in clause
    assert str(row["f_start_time"]) in clause and row["has_end_time"] == 0
    assert where(EVENTS, Filter.eq("end_time", None)) == where(
        EVENTS, Filter.negate(Filter.exists("end_time"))
    )
    assert row["f_entity_ids"].split()[0] in clause
    assert where(EVENTS, Filter.one_of("id", [])) == where(EVENTS, Filter.any())
    with pytest.raises(InvalidInputError):
        where(EVENTS, Filter.eq("unknown", "x"))


def test_vector_and_display_identifiers_roundtrip_independently():
    row = _chunk("文档\x00片段")
    row.vectors["content_vector"] = [1, 0.0]
    encoded = _encode(CHUNKS, row)
    assert "\x00" not in encoded["rid"]
    assert all(isinstance(x, float) for x in encoded["v_content_vector"])
    assert encoded["has_heading_vector"] == 0 and encoded["v_heading_vector"] is None
    assert _decode(CHUNKS, encoded, True) == row
    encoded["v_content_vector"] = "[0.12345679,0.21234567]"
    assert (
        _decode(CHUNKS, encoded, True).vectors["content_vector"]
        == array("f", [0.12345679104328156, 0.2123456746339798]).tolist()
    )
    encoded["v_content_vector"] = "[1,-0]"
    restored = _decode(CHUNKS, encoded, True).vectors["content_vector"]
    assert array("f", restored).tobytes() == array("f", [1, -0.0]).tobytes()
    assert not _decode(CHUNKS, encoded, False).vectors
    image = VectorRecord("physical", {"id": "visible", "row_key": "sample"}, {"vector": [0.0, 1.0]})
    encoded_image = _encode("document_images", image)
    assert _decode("document_images", encoded_image, True) == image
    assert encoded_image["f_id"] in where("document_images", Filter.eq("id", "physical"))


def test_pre_filter_and_score_conversion(backend):
    client, calls, replies = backend
    scope = Filter.eq("source_id", "doc")
    replies.extend(
        [
            {"output": [_row("entry", SIMILARITY=-0.5)]},
            {"output": [_row("entry", SCORE=4.25)]},
        ]
    )
    (dense,) = client.search(
        CHUNKS,
        VectorQuery(vector=[0, 1.0], vector_field="content_vector", filters=scope, limit=1),
    )
    assert (dense.id, dense.score, dense.vectors) == ("entry", 0.25, {})
    method, url, query = calls[-1]
    assert method == "GET" and url == "/databases/default_db/tables/unit__source_chunks/docs"
    assert where(CHUNKS, scope) in query["filter"] and "has_content_vector = 1" in query["filter"]
    assert query["search"][0]["metric_type"] == "cosine" and query["search"][0]["topn"] == 1
    assert all(isinstance(x, float) for x in query["search"][0]["query_vector"])
    assert "v_content_vector" not in query["output"]
    (text,) = client.search(
        CHUNKS,
        VectorQuery(
            text="液压:(油)",
            text_fields=("heading^2", "content"),
            filters=scope,
            include_vectors=True,
        ),
    )
    assert text.score == 4.25 and text.vectors == _chunk("entry").vectors
    (match,) = calls[-1][2]["search"]
    assert match["fields"] == "t_heading^2,t_content^1"
    assert match["params"]["operator"] == "or" and match["matching_text"] == "液压:(油)"
    assert _indexes(CHUNKS, "zh-CN")["t_content"]["analyzer"] == "chinese"


def test_filtered_relation_search_uses_exact_cosine_even_with_an_existing_index(backend):
    client, calls, replies = backend
    collection = "event_entity_vectors"
    assert "v_vector" not in _indexes(collection, "zh")
    scope = Filter.one_of("event_id", [str(i) for i in range(71)])
    replies.append({"output": []})
    client.search(
        collection,
        VectorQuery(vector=[0.0, 1.0], vector_field="vector", filters=scope, limit=30),
    )
    body = calls[-1][2]
    assert where(collection, scope) in body["filter"] and "has_vector = 1" in body["filter"]
    (match,) = body["search"]
    assert match["topn"] == 30 and match["metric_type"] == "cosine"
    assert match["params"] == {"ignore_index": "true"}


def test_scan_pages_and_filter_only_delete(backend):
    client, calls, replies = backend
    rows = [_row(str(i)) for i in range(3)]
    replies.extend([{"output": rows[:2]}, {"output": rows[2:]}, {}])
    assert list(client.scan(CHUNKS, None, include_vectors=True, batch_size=2)) == [
        _chunk(str(i)) for i in range(3)
    ]
    assert [q["offset"] for _, _, q in calls] == ["0", "2"]
    client.delete(CHUNKS, [])
    with pytest.raises(InvalidInputError):
        client.delete_filtered(CHUNKS, Filter.all())
    assert len(calls) == 2
    client.delete(CHUNKS, ["one"])
    assert calls[-1][0] == "DELETE"
    assert calls[-1][2]["filter"] == where(CHUNKS, Filter.one_of("id", ["one"]))


def test_scan_rejects_replayed_page(backend):
    client, calls, replies = backend
    page = {"output": [_row("a"), _row("b")]}
    replies.extend([page, page])
    with pytest.raises(StorageError, match="did not advance"):
        list(client.scan(CHUNKS, None, include_vectors=False, batch_size=2))
    assert len(calls) == 2


def test_empty_analyzed_query_is_not_an_unfiltered_search(backend):
    client, calls, replies = backend
    replies.extend(
        [
            {"status": 500, "error_code": 3052},
            {"status": 500, "error_code": 3052},
            {"status": 500, "error_code": 3001},
        ]
    )
    assert client.search(CHUNKS, VectorQuery(text="!?")) == []
    with pytest.raises(StorageError):
        client.search(CHUNKS, VectorQuery(vector=[1.0, 0.0], vector_field="content_vector"))
    with pytest.raises(StorageError):
        client.search(CHUNKS, VectorQuery(text="轴承"))
    assert len(calls) == 3


def test_insert_only_rejects_conflict_and_update_does_not_prune_first(backend):
    client, calls, replies = backend
    replies.extend([{}, {"output": [[{"rid": "a"}]]}, {"output": [[{"rid": "a"}]]}, {}, {}])
    batch = [_chunk(str(i)) for i in range(500)] + [_chunk("a")]
    with pytest.raises(StorageError):
        client.write(CHUNKS, batch, insert_only=True)
    assert [method for method, _, _ in calls] == ["GET", "GET"]
    client.write(CHUNKS, [_chunk("a"), _chunk("b")], insert_only=False)
    assert [method for method, _, _ in calls[-3:]] == ["GET", "PUT", "POST"]
    assert list(calls[-2][2]) == ["update", "filter"]
    assert calls[-2][2]["update"]["rid"] == "a" and calls[-1][2][0]["rid"] == "b"


def test_partial_write_reports_only_confirmed_logical_ids(backend):
    client, calls, replies = backend
    first = _chunk("a\x00b")
    known = {"output": [[{"rid": _encode(CHUNKS, first)["rid"]}]]}
    batch = [first, *(_chunk(str(i)) for i in range(65))]
    replies.extend([known, {}, {}, {"error_code": 3010}])
    with pytest.raises(PartialWriteError) as exc:
        client.write(CHUNKS, batch, insert_only=False)
    assert tuple(exc.value.succeeded_ids) == tuple(record.id for record in batch[:-1])
    assert [method for method, _, _ in calls] == ["GET", "PUT", "POST", "POST"]

    invalid = _chunk("invalid")
    invalid.payload["created_time"] = "invalid"
    replies.append(known)
    with pytest.raises(InvalidInputError):
        client.write(CHUNKS, [first, invalid], insert_only=False)
    assert [method for method, _, _ in calls[4:]] == ["GET"]


def test_schema_rejects_mismatched_width_and_server_errors_are_redacted(backend):
    client, calls, replies = backend
    columns = [
        {
            "name": k,
            "type": v if not v.startswith("vector") else "Embedding(float,2560)",
        }
        for k, v in _columns(CHUNKS, 2560).items()
    ]
    indexes = [
        {
            "index_column_names": k,
            "index_type": v["type"].upper(),
            "other_parameters": ", ".join(f"{key} = {value}" for key, value in v.items()),
        }
        for k, v in _indexes(CHUNKS, "zh").items()
    ]
    info = {"table_names": ["unit__source_chunks"]}
    replies.extend([{}, info, {"columns": columns}, *indexes])
    assert client.dimensions(CHUNKS) is None
    assert client.dimensions(CHUNKS) == 2560
    next(c for c in columns if c["name"] == "v_heading_vector")["type"] = "Embedding(float,12)"
    replies.extend(
        [info, {"columns": columns}, {"error_code": 3001, "error_msg": "private-response"}]
    )
    with pytest.raises(StorageSchemaMismatchError):
        client.drop(CHUNKS)
    assert all(method == "GET" for method, _, _ in calls)
    with pytest.raises(StorageError) as exc:
        client.ping()
    assert "private-response" not in str(exc.value)
