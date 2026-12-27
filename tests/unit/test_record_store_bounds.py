"""Production bounds for persisted record reads."""

from __future__ import annotations

import pytest

from aimlab.sag._record_store import KnowledgeRecordStore
from aimlab.sag.exceptions import InvalidInputError


def _store() -> KnowledgeRecordStore:
    return KnowledgeRecordStore(
        session_factory=object(),
        repositories=object(),
        data_source_id="namespace",
    )


async def test_evidence_read_rejects_unbounded_chunk_and_event_requests() -> None:
    store = _store()

    with pytest.raises(InvalidInputError, match="chunk_ids exceeds maximum 200"):
        await store.read_evidence("source", tuple(f"chunk-{index}" for index in range(201)))
    with pytest.raises(InvalidInputError, match="max_events_per_chunk must be between 1 and 200"):
        await store.read_evidence("source", ("chunk",), max_events_per_chunk=201)


async def test_outline_and_graph_reads_reject_unbounded_requests() -> None:
    store = _store()

    with pytest.raises(InvalidInputError, match="limit must be between 1 and 200"):
        await store.read_outline("source", offset=0, limit=201)
    with pytest.raises(InvalidInputError, match="source_ids exceeds maximum 1000"):
        await store.read_graph(
            tuple(f"source-{index}" for index in range(1_001)),
            event_limit=300,
            entity_limit=300,
        )
    with pytest.raises(InvalidInputError, match="event_limit must be between 1 and 10000"):
        await store.read_graph(("source",), event_limit=10_001, entity_limit=300)
    with pytest.raises(InvalidInputError, match="entity_limit must be between 1 and 10000"):
        await store.read_graph(("source",), event_limit=300, entity_limit=10_001)
