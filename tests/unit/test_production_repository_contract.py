from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, call

from aimlab.sag.core.adapters import Filter, VectorHit, VectorQuery, VectorRecord
from aimlab.sag.core.adapters.defaults import ESVectorStore
from aimlab.sag.core.storage.repositories.entity_repository import EntityVectorRepository
from aimlab.sag.core.storage.repositories.event_entity_repository import (
    _RELATION_FANOUT_FACTOR,
    EventEntityRepository,
)
from aimlab.sag.core.storage.repositories.event_repository import EventVectorRepository
from aimlab.sag.core.storage.repositories.search_scope import (
    RepositorySearchScope,
    reset_search_scope,
    set_search_scope,
)
from aimlab.sag.core.storage.repositories.source_chunk_repository import SourceChunkRepository


class ContractStore:
    provider = "fake"

    def __init__(
        self,
        handler: Callable[[str, VectorQuery], list[VectorHit]] | None = None,
        records: dict[str, VectorRecord] | None = None,
    ) -> None:
        self.requests: list[tuple[str, VectorQuery]] = []
        self.get_many_requests: list[tuple[str, tuple[str, ...]]] = []
        self.handler = handler or (lambda collection, request: [])
        self.records = records or {}

    async def query(self, collection: str, request: VectorQuery) -> list[VectorHit]:
        self.requests.append((collection, request))
        return self.handler(collection, request)

    async def get_many(
        self,
        collection: str,
        ids: Sequence[str],
    ) -> list[VectorRecord]:
        self.get_many_requests.append((collection, tuple(ids)))
        return [self.records[record_id] for record_id in ids if record_id in self.records]


def _walk(expression: Filter | None) -> list[Filter]:
    if expression is None:
        return []
    return [expression, *(item for child in expression.children for item in _walk(child))]


def _matching(
    request: VectorQuery,
    field: str,
    *,
    operator: str | None = None,
) -> list[Filter]:
    return [
        expression
        for expression in _walk(request.filters)
        if expression.field == field and (operator is None or expression.operator == operator)
    ]


def _has_negated_field(request: VectorQuery, field: str) -> bool:
    return any(
        expression.operator == "not" and any(child.field == field for child in _walk(expression))
        for expression in _walk(request.filters)
    )


def _assert_no_deletion_filters(request: VectorQuery) -> None:
    assert not _matching(request, "is_deleted")
    assert not _matching(request, "is_delete")


async def test_es_store_projects_vector_fields_from_lexical_and_filter_queries() -> None:
    raw_client = MagicMock()
    raw_client.search = AsyncMock(return_value={"hits": []})
    store = ESVectorStore()
    store._client = raw_client

    await store.query("event_vectors_wide", VectorQuery(text="雨伞", include_vectors=False))
    await store.query(
        "event_vectors_wide",
        VectorQuery(
            filters=Filter.eq("data_source_id", "source-1"),
            include_vectors=False,
        ),
    )

    raw_client.search.assert_has_awaits(
        [
            call(
                index="event_vectors_wide",
                query={"multi_match": {"query": "雨伞", "fields": ["content"]}},
                size=10,
                return_full_response=True,
                source_excludes=["vector", "*_vector"],
            ),
            call(
                index="event_vectors_wide",
                query={"bool": {"filter": [{"term": {"data_source_id": "source-1"}}]}},
                size=10,
                return_full_response=True,
                source_excludes=["vector", "*_vector"],
            ),
        ]
    )


async def test_es_store_keeps_vector_fields_for_explicit_lexical_requests() -> None:
    raw_client = MagicMock()
    raw_client.search = AsyncMock(return_value={"hits": []})
    store = ESVectorStore()
    store._client = raw_client

    await store.query("event_vectors_wide", VectorQuery(text="雨伞", include_vectors=True))

    raw_client.search.assert_awaited_once_with(
        index="event_vectors_wide",
        query={"multi_match": {"query": "雨伞", "fields": ["content"]}},
        size=10,
        return_full_response=True,
    )


async def test_es_uses_standard_subfields_for_single_characters_and_english() -> None:
    raw_client = MagicMock()
    raw_client.search = AsyncMock(return_value={"hits": []})
    store = ESVectorStore()
    store._client = raw_client
    for query in ("油", "the", "A-150"):
        await store.query(
            "source_chunks",
            VectorQuery(text=query, text_fields=("heading^2", "content", "heading.keyword")),
        )
        assert raw_client.search.await_args.kwargs["query"]["multi_match"]["fields"] == [
            "heading.standard^2",
            "content.standard",
            "heading.keyword",
        ]
    await store.query("source_chunks", VectorQuery(text="轴承 ZX-150", text_fields=("heading^2",)))
    assert raw_client.search.await_args.kwargs["query"]["multi_match"]["fields"] == ["heading^2"]


async def test_entity_queries_use_boosts_and_scope_without_deletion_filters() -> None:
    store = ContractStore()
    repository = EntityVectorRepository(store)  # type: ignore[arg-type]

    await repository.search_by_query_bm25("Acme", data_source_ids=["ds"], size=7)
    await repository.get_entities_by_ids(["entity-1", "entity-2"], ["ds"])

    bm25 = store.requests[0][1]
    by_ids = store.requests[1][1]
    assert bm25.text_fields == ("normalized_name^3", "name^2")
    assert bm25.limit == 7
    assert _matching(bm25, "data_source_id", operator="in")[0].value == ("ds",)
    _assert_no_deletion_filters(bm25)
    assert _matching(by_ids, "entity_id", operator="in")[0].value == (
        "entity-1",
        "entity-2",
    )
    _assert_no_deletion_filters(by_ids)


async def test_entity_batch_vector_search_merges_best_score_deterministically() -> None:
    def handler(collection: str, request: VectorQuery) -> list[VectorHit]:
        del collection
        if request.vector == [1.0]:
            return [
                VectorHit("entity-1", 0.5, {"entity_id": "entity-1"}),
                VectorHit("entity-2", 0.4, {"entity_id": "entity-2"}),
            ]
        return [
            VectorHit("entity-1", 0.9, {"entity_id": "entity-1"}),
            VectorHit("entity-3", 0.7, {"entity_id": "entity-3"}),
        ]

    store = ContractStore(handler)
    rows = await EntityVectorRepository(store).search_similar_batch(  # type: ignore[arg-type]
        [[1.0], [2.0]],
        k=2,
        data_source_ids=["ds"],
    )

    assert [(row["entity_id"], row["score"]) for row in rows] == [
        ("entity-1", 0.9),
        ("entity-3", 0.7),
        ("entity-2", 0.4),
    ]
    assert len(store.requests) == 2
    for _, request in store.requests:
        _assert_no_deletion_filters(request)


async def test_event_vector_query_forwards_production_filters() -> None:
    store = ContractStore()
    repository = EventVectorRepository(store)  # type: ignore[arg-type]

    await repository.search_similar_by_content(
        [1.0, 0.0],
        k=8,
        data_source_ids=["ds"],
        category="funding",
        event_ids=["event-1", "event-2"],
        exclude_event_ids=["event-2"],
        entity_ids=["entity-1"],
        source_ids=["source-1"],
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 31),
    )

    request = store.requests[0][1]
    assert request.vector_field == "content_vector"
    assert request.limit == 8
    assert request.include_vectors is False
    assert _matching(request, "event_id", operator="in")[0].value == (
        "event-1",
        "event-2",
    )
    assert _has_negated_field(request, "event_id")
    assert _matching(request, "entity_ids", operator="in")[0].value == ("entity-1",)
    assert _matching(request, "source_id", operator="in")[0].value == ("source-1",)
    assert _matching(request, "start_time", operator="range")
    _assert_no_deletion_filters(request)


async def test_event_vector_read_preserves_explicit_vector_hydration() -> None:
    store = ContractStore(
        records={
            "event-1": VectorRecord(
                "event-1",
                {"event_id": "event-1"},
                {"content_vector": [1.0, 0.0]},
            )
        }
    )

    vector = await EventVectorRepository(store).get_event_vector(  # type: ignore[arg-type]
        "event-1"
    )

    assert store.get_many_requests == [("event_vectors_wide", ("event-1",))]
    assert vector == [1.0, 0.0]


async def test_relation_queries_batch_entities_and_keep_exclusions() -> None:
    def handler(collection: str, request: VectorQuery) -> list[VectorHit]:
        del collection
        entity_ids = _matching(request, "entity_id", operator="in")[0].value
        return [
            VectorHit(
                f"relation-{entity_id}",
                1.0,
                {"entity_id": entity_id, "event_id": f"event-{entity_id}"},
            )
            for entity_id in entity_ids
        ]

    store = ContractStore(handler)
    repository = EventEntityRepository(store)  # type: ignore[arg-type]
    rows = await repository.get_relations_by_entity_ids_limited(
        ["entity-1", "entity-1", "entity-2"],
        per_entity_limit=3,
        data_source_ids=["ds"],
        exclude_event_ids=["event-old"],
    )

    assert [row["entity_id"] for row in rows] == ["entity-1", "entity-2"]
    assert len(store.requests) == 1
    request = store.requests[0][1]
    assert _matching(request, "entity_id", operator="in")[0].value == ("entity-1", "entity-2")
    assert request.limit == 2 * 3 * _RELATION_FANOUT_FACTOR
    assert _has_negated_field(request, "event_id")
    assert _matching(request, "data_source_id", operator="in")
    _assert_no_deletion_filters(request)


async def test_relation_queries_refill_starved_entities_when_batch_saturates() -> None:
    """批量 limit 被热门实体吃满时，饿死的实体必须靠补查拿回 per-entity 配额。"""

    def handler(collection: str, request: VectorQuery) -> list[VectorHit]:
        del collection
        batched = _matching(request, "entity_id", operator="in")
        entity_id = (
            batched[0].value[0]
            if batched
            else _matching(request, "entity_id", operator="eq")[0].value
        )
        return [
            VectorHit(
                f"relation-{entity_id}-{index}",
                1.0,
                {"entity_id": entity_id, "event_id": f"event-{entity_id}-{index}"},
            )
            for index in range(request.limit)
        ]

    store = ContractStore(handler)
    repository = EventEntityRepository(store)  # type: ignore[arg-type]
    rows = await repository.get_relations_by_entity_ids_limited(
        ["hot", "starved"],
        per_entity_limit=2,
    )

    by_entity: dict[str, int] = {}
    for row in rows:
        by_entity[row["entity_id"]] = by_entity.get(row["entity_id"], 0) + 1
    assert by_entity == {"hot": 2, "starved": 2}
    assert len(store.requests) == 2
    assert _matching(store.requests[1][1], "entity_id", operator="eq")[0].value == "starved"


async def test_relation_scoring_and_chunk_hydration_keep_contract_filters() -> None:
    relation_store = ContractStore()
    await EventEntityRepository(relation_store).score_relations_by_event_ids(  # type: ignore[arg-type]
        [1.0, 0.0],
        ["event-1", "event-1", "event-2"],
        data_source_ids=["ds"],
        exclude_entity_ids=["entity-old"],
        size=9,
    )
    relation_request = relation_store.requests[0][1]
    assert relation_request.limit == 9
    assert _matching(relation_request, "event_id", operator="in")[0].value == (
        "event-1",
        "event-2",
    )
    assert _has_negated_field(relation_request, "entity_id")

    chunk_store = ContractStore()
    token = set_search_scope(RepositorySearchScope(data_source_ids=("data-source-1",)))
    try:
        await SourceChunkRepository(chunk_store).get_chunks_by_ids(  # type: ignore[arg-type]
            ["chunk-1", "chunk-2"],
            include_vectors=False,
        )
    finally:
        reset_search_scope(token)
    chunk_request = chunk_store.requests[0][1]
    assert chunk_request.include_vectors is False
    assert _matching(chunk_request, "chunk_id", operator="in")[0].value == (
        "chunk-1",
        "chunk-2",
    )
    _assert_no_deletion_filters(relation_request)
    _assert_no_deletion_filters(chunk_request)
    assert _matching(chunk_request, "data_source_id", operator="in")[0].value == ("data-source-1",)


async def test_chunk_hydration_uses_get_many_for_an_empty_scope() -> None:
    store = ContractStore(
        records={
            "chunk-1": VectorRecord(
                "chunk-1",
                {"chunk_id": "chunk-1"},
                {"content_vector": [1.0]},
            ),
            "chunk-2": VectorRecord(
                "chunk-2",
                {"chunk_id": "chunk-2"},
                {"content_vector": [2.0]},
            ),
        }
    )
    token = set_search_scope(RepositorySearchScope())
    try:
        rows = await SourceChunkRepository(store).get_chunks_by_ids(  # type: ignore[arg-type]
            ["chunk-1", "chunk-2"],
            include_vectors=False,
        )
    finally:
        reset_search_scope(token)

    assert store.get_many_requests == [("source_chunks", ("chunk-1", "chunk-2"))]
    assert store.requests == []
    assert rows == [
        {"id": "chunk-1", "chunk_id": "chunk-1"},
        {"id": "chunk-2", "chunk_id": "chunk-2"},
    ]


async def test_event_hydration_uses_get_many_without_scope_and_projects_fields() -> None:
    store = ContractStore(
        records={
            "event-1": VectorRecord(
                "event-1",
                {"event_id": "event-1", "title": "One"},
                {"content_vector": [1.0]},
            ),
            "event-2": VectorRecord(
                "event-2",
                {"event_id": "event-2", "title": "Two"},
            ),
        }
    )

    rows = await EventVectorRepository(store).get_events_by_ids(  # type: ignore[arg-type]
        ["event-1", "event-2"],
        source_includes=["title"],
    )

    assert store.get_many_requests == [("event_vectors_wide", ("event-1", "event-2"))]
    assert store.requests == []
    assert rows == [
        {"id": "event-1", "event_id": "event-1", "title": "One"},
        {"id": "event-2", "event_id": "event-2", "title": "Two"},
    ]


async def test_event_hydration_uses_query_for_data_source_scope() -> None:
    store = ContractStore()
    token = set_search_scope(RepositorySearchScope(data_source_ids=("data-source-1",)))
    try:
        await EventVectorRepository(store).get_events_by_ids(  # type: ignore[arg-type]
            ["event-1"]
        )
    finally:
        reset_search_scope(token)

    assert store.get_many_requests == []
    request = store.requests[0][1]
    assert _matching(request, "event_id", operator="in")[0].value == ("event-1",)
    assert _matching(request, "data_source_id", operator="in")[0].value == ("data-source-1",)


async def test_event_by_chunk_hydration_covers_the_public_extraction_limit() -> None:
    store = ContractStore()

    await EventVectorRepository(store).get_events_by_chunk_ids(  # type: ignore[arg-type]
        ["chunk-1", "chunk-1", "chunk-2"]
    )

    request = store.requests[0][1]
    assert _matching(request, "chunk_id", operator="in")[0].value == ("chunk-1", "chunk-2")
    assert request.limit == 400


async def test_entity_hydration_uses_get_many_without_data_source_filter() -> None:
    store = ContractStore(
        records={
            "entity-1": VectorRecord(
                "entity-1",
                {"entity_id": "entity-1", "name": "One"},
                {"vector": [1.0]},
            ),
            "entity-2": VectorRecord(
                "entity-2",
                {"entity_id": "entity-2", "name": "Two"},
            ),
        }
    )

    rows = await EntityVectorRepository(store).get_entities_by_ids(  # type: ignore[arg-type]
        ["entity-1", "entity-2"]
    )

    assert store.get_many_requests == [("entity_vectors", ("entity-1", "entity-2"))]
    assert store.requests == []
    assert rows == [
        {"id": "entity-1", "entity_id": "entity-1", "name": "One"},
        {"id": "entity-2", "entity_id": "entity-2", "name": "Two"},
    ]
