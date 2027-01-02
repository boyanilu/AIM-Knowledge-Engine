"""Qdrant wire-contract tests without an external service or private corpus."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx
import pytest

from aimlab.sag.config import QdrantVectorConfig
from aimlab.sag.core.adapters.models import (
    Filter,
    VectorQuery,
    VectorRecord,
    _GenerationPairs,
    _PartitionGroups,
)
from aimlab.sag.core.storage import qdrant_store as qd
from aimlab.sag.core.storage.remote_backend import PartialWriteError
from aimlab.sag.exceptions import InvalidInputError, StorageError, StorageSchemaMismatchError


class Service:
    """Queued responses also ensure no unplanned requests reach the network."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.responses: list[httpx.Response] = []
        config = QdrantVectorConfig(url="http://127.0.0.1:6333", namespace="test")
        self.backend = qd.QdrantBackend(config, language="zh")
        self.backend.client.close()
        self.backend.client = httpx.Client(
            base_url=config.url, transport=httpx.MockTransport(self.send)
        )

    def send(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def reply(self, *results: Any) -> None:
        self.responses.extend(
            httpx.Response(200, json={"status": "ok", "result": result}) for result in results
        )

    def body(self, pos: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[pos].content)


@pytest.fixture
def service() -> Iterator[Service]:
    server = Service()
    try:
        yield server
    finally:
        server.backend.close()
    assert not server.responses


def test_dense_filter_and_original_float32_roundtrip(service: Service) -> None:
    # One absent named vector, one non-unit vector, and a distinct display ID.
    row = VectorRecord(
        "任意/ID",
        {"id": "display", "content": "加工工艺", "auxiliary": None},
        {"content_vector": [-1.5, 2.25]},
    )
    service.reply({"status": "completed"})
    service.backend.write("source_chunks", [row], insert_only=False)
    point = service.body()["points"][0]
    assert "heading_vector" not in point["vector"]
    assert point["id"] != row.id and point["payload"]["data"]["id"] == "display"
    assert "lexical" in point["vector"]
    point["score"] = -0.25
    point.pop("vector")
    service.reply({"points": [point]})
    request = VectorQuery(
        vector=[1.0, 2.0],
        vector_field="content_vector",
        filters=Filter.one_of("id", [row.id]),
        include_vectors=True,
        limit=2,
    )
    [hit] = service.backend.search("source_chunks", request)
    assert (hit.id, hit.payload, hit.vectors) == (row.id, row.payload, row.vectors)
    assert hit.score == 0.375
    assert service.body()["filter"] == {"must": [{"has_id": [point["id"]]}]}
    assert service.body()["using"] == "content_vector"
    assert service.body()["limit"] == 2


def test_weighted_sparse_terms_and_cjk_tokens(service: Service) -> None:
    row = VectorRecord("v", {"heading": "材料", "content": "材料强度－ABC123"})
    point = qd._point("source_chunks", row, None)
    point["score"] = 2.75
    service.reply({"points": [point]})
    [hit] = service.backend.search(
        "source_chunks",
        VectorQuery(
            text="材料 abc123",
            text_fields=("heading^2", "content"),
            filters=Filter.eq("source_id", "a"),
        ),
    )
    assert hit.score == 2.75 and hit.vectors == {}
    body = service.body()
    assert body["using"] == "lexical" and body["with_payload"] == ["id", "data"]
    assert body["filter"] == {"must": [{"key": "data.source_id", "match": {"value": "a"}}]}
    query = body["query"]
    assert sorted(query["values"]) == [1.0, 1.0, 2.0, 2.0]
    assert len(set(query["indices"]) & set(point["vector"]["lexical"]["indices"])) == 3
    single = qd._sparse("source_chunks", query=VectorQuery(text="料"))
    assert single and set(single["indices"]) <= set(point["vector"]["lexical"]["indices"])
    assert service.backend.search("source_chunks", VectorQuery(text=" - ")) == []
    with pytest.raises(InvalidInputError):
        service.backend.search("source_chunks", VectorQuery(text="item", text_fields=("unknown",)))


def test_generation_pairs_empty_allowlist_and_date_boundaries() -> None:
    pairs = Filter.any(
        *(
            Filter.all(Filter.eq("source_id", owner), Filter.eq("generation_id", batch))
            for owner, batch in [("owner-1", "g1"), ("owner-2", "g2")]
        )
    )
    translated = qd._condition("source_chunks", pairs)
    assert [
        [item["match"]["value"] for item in clause["must"]] for clause in translated["should"]
    ] == [["owner-1", "g1"], ["owner-2", "g2"]]
    assert qd._condition("source_chunks", Filter.one_of("source_id", [])) == {"has_id": []}
    assert qd._condition("source_chunks", Filter.exists("content_vector")) == {
        "has_vector": "content_vector"
    }
    assert qd._condition("source_chunks", Filter.exists("generation_id")) == {
        "must_not": [{"is_empty": {"key": "data.generation_id"}}]
    }
    now = datetime(2026, 1, 2, tzinfo=UTC)
    assert qd._condition("event_vectors_wide", Filter.range("end_time", gte=now)) == {
        "key": "data.end_time",
        "range": {"gte": now.isoformat()},
    }
    with pytest.raises(InvalidInputError):
        qd._condition("source_chunks", Filter.eq("other", 1))
    with pytest.raises(InvalidInputError):
        qd._condition("event_vectors_wide", Filter.range("level", gte=None))
    with pytest.raises(InvalidInputError):
        qd._condition("source_chunks", Filter.eq("id", 17))


def test_compact_generation_keys_preserve_pairs_and_literal_identifiers() -> None:
    values = [
        ("A:B", "C", "g"),
        ("A", "B:C", "g"),
        ("a", "B:C", "G"),
        ("甲", '字"符', "é"),
        ("甲", '字"符', "e\u0301"),
    ]
    projected = [
        qd._point(
            "source_chunks",
            VectorRecord("id", {"data_source_id": a, "source_id": b, "generation_id": c}),
            None,
        )["payload"]
        for a, b, c in values
    ]
    assert len({item["active"] for item in projected}) == len(values)
    for key in ("active", "managed", "generation_pair"):
        if key == "generation_pair":
            condition = _GenerationPairs.matching([(b, c) for _, b, c in values])
        else:
            groups = _PartitionGroups(
                Filter.all(
                    Filter.eq("data_source_id", a),
                    _GenerationPairs.matching([(b, c)])
                    if key == "active"
                    else Filter.one_of("source_id", [b]),
                )
                for a, b, c in values
            )
            condition = Filter("or", children=groups)
        assert qd._condition("source_chunks", condition) == {
            "key": key,
            "match": {"any": [p[key] for p in projected]},
        }
        with pytest.raises(InvalidInputError):
            qd._condition("entity_vectors", condition)


def test_paging_keeps_scope_and_does_not_fetch_vectors(service: Service) -> None:
    points = [
        qd._point("document_images", VectorRecord(key, {"id": "display"}), None)
        for key in ("a", "b")
    ]
    service.reply(
        {"points": [points[0]], "next_page_offset": points[1]["id"]},
        {"points": [points[1]], "next_page_offset": None},
    )
    scope = Filter.all(
        Filter.one_of("publication_key", ["a", "b"]),
        Filter.negate(Filter.one_of("asset_key", ["c"])),
    )
    rows = list(service.backend.scan("document_images", scope, include_vectors=False, batch_size=1))
    assert [r.id for r in rows] == ["a", "b"] and all(r.payload["id"] == "display" for r in rows)
    assert service.body(1) == {**service.body(0), "offset": points[1]["id"]}
    assert service.body()["with_payload"] == ["id", "data"]
    assert service.body()["with_vector"] is False
    service.reply({"status": "completed"})
    service.backend.delete_filtered("document_images", scope)
    assert service.body()["filter"] == service.body(0)["filter"]
    assert service.requests[-1].url.params["wait"] == "true"


def test_paging_rejects_nonconsecutive_repeated_offsets(service: Service) -> None:
    service.reply(*({"points": [], "next_page_offset": key} for key in ("a", "b", "a")))
    with pytest.raises(StorageError, match="progress"):
        list(service.backend.scan("source_chunks", None, include_vectors=False, batch_size=1))
    assert len(service.requests) == 3


def test_insert_only_rejects_old_server_and_detects_skip(service: Service) -> None:
    row = VectorRecord("logical", {"name": "乙"}, {"vector": [1.0, 0.0]})
    service.responses.append(httpx.Response(200, json={"version": "1.16.3"}))
    with pytest.raises(StorageError, match="1.17"):
        service.backend.write("entity_vectors", [row], insert_only=True)
    assert [r.method for r in service.requests] == ["GET"]
    service.responses.append(httpx.Response(200, json={"version": "1.17.0"}))
    service.backend.ping()
    service.reply({"status": "completed"}, [{"payload": {"receipt": "unrelated"}}])
    with pytest.raises(StorageError, match="conflict"):
        service.backend.write("entity_vectors", [row], insert_only=True)
    assert service.body(-2)["update_mode"] == "insert_only"
    assert service.body()["with_payload"] == ["receipt"]


def test_partial_insert_reports_only_confirmed_original_ids(
    service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    nonce = UUID(int=42)
    monkeypatch.setattr(qd, "uuid4", lambda: nonce)
    rows = [VectorRecord(key) for key in ("新增/甲", "skipped", "missing", "新增/乙")]
    service.responses.append(httpx.Response(200, json={"version": "1.21.0"}))
    service.reply(
        {"status": "completed"},
        [
            {"id": qd._point_id(key), "payload": {"receipt": receipt}}
            for key, receipt in [
                ("新增/乙", nonce.hex),
                ("skipped", "old"),
                ("unrequested", nonce.hex),
                ("新增/甲", nonce.hex),
            ]
        ],
    )
    with pytest.raises(PartialWriteError) as error:
        service.backend.write("entity_vectors", rows, insert_only=True)
    assert error.value.succeeded_ids == ("新增/甲", "新增/乙")
    assert service.requests[-2].headers["content-type"] == "application/json"


def test_later_write_failure_preserves_earlier_batch(service: Service) -> None:
    rows = [VectorRecord(str(i)) for i in range(65)]
    service.reply({"status": "completed"}, {"status": "acknowledged"})
    with pytest.raises(PartialWriteError) as error:
        service.backend.write("entity_vectors", rows, insert_only=False)
    assert error.value.succeeded_ids == tuple(row.id for row in rows[:64])


def test_incompatible_schemas_are_never_replaced_or_dropped(service: Service) -> None:
    def config() -> dict[str, Any]:
        params = qd._schema("source_chunks", 2560)
        return {"config": {"metadata": params.pop("metadata"), "params": params}}

    service.reply(config())
    assert service.backend.dimensions("source_chunks") == 2560
    for bad in ("metric", "width", "idf", "owner"):
        result = config()
        dense = result["config"]["params"]["vectors"]["heading_vector"]
        if bad == "metric":
            dense["distance"] = "Dot"
        elif bad == "width":
            dense["size"] = 128
        elif bad == "idf":
            result["config"]["params"]["sparse_vectors"]["lexical"].clear()
        else:
            result["config"].pop("metadata")
        service.reply(result)
        with pytest.raises(StorageSchemaMismatchError):
            service.backend.drop("source_chunks")
    service.reply({"config": {"params": {"vectors": [2560]}}})
    with pytest.raises(StorageSchemaMismatchError):
        service.backend.drop("source_chunks")
    assert all(req.method == "GET" for req in service.requests)


def test_unconfirmed_mutations_and_backend_errors_fail_closed(service: Service) -> None:
    with pytest.raises(InvalidInputError):
        service.backend.delete_filtered("entity_vectors", Filter.all())
    assert not service.requests
    service.reply({"status": "acknowledged"})
    with pytest.raises(StorageError, match="confirm"):
        service.backend.delete("entity_vectors", ["x"])
    service.responses.append(httpx.Response(200, json={"status": {"error": "private value"}}))
    with pytest.raises(StorageError) as error:
        service.backend.collection_names()
    assert "private value" not in str(error.value)
