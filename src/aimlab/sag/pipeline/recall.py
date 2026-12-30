"""Scoped vector recall for callers that combine evidence across channels."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING

from aimlab.sag._async_tasks import gather_or_cancel
from aimlab.sag.core.adapters import Filter, VectorHit, VectorQuery
from aimlab.sag.exceptions import InvalidInputError
from aimlab.sag.pipeline.errors import SearchStageError

if TYPE_CHECKING:
    from aimlab.sag.core.resources import ResourceContainer
    from aimlab.sag.core.storage.repositories.search_scope import ActiveGenerationScope


@dataclass(frozen=True, slots=True)
class VectorRecallResult:
    """Ranked candidates per vector field. Only events have a separate title channel."""

    content: tuple[VectorHit, ...] = ()
    title: tuple[VectorHit, ...] = ()
    embedding_ms: float = 0.0
    search_ms: float = 0.0

    @property
    def result_count(self) -> int:
        return len(
            {(hit.payload.get("data_source_id"), hit.id) for hit in (*self.content, *self.title)}
        )


def _recall_sources(
    sources: Mapping[str, tuple[str, ...] | None],
) -> dict[str, tuple[str, ...] | None]:
    """Freeze the caller's per-partition allowlists before admission or I/O."""
    allowed = {}
    for partition, ids in sources.items():
        if not isinstance(partition, str) or not partition.strip():
            raise InvalidInputError("A non-empty data source ID is required")
        if ids is not None:
            if not isinstance(ids, (tuple, list)) or any(
                not isinstance(item, str) or not item.strip() for item in ids
            ):
                raise InvalidInputError("Expected a sequence of non-empty source IDs")
            if not ids:
                continue
            ids = tuple(dict.fromkeys(ids))
        allowed[partition] = ids
    return allowed


async def _recall_vectors(
    resources: ResourceContainer,
    visibility: ActiveGenerationScope,
    sources: dict[str, tuple[str, ...] | None],
    query: str | list[float],
    *,
    events: bool,
    top_k: int,
    dimensions: int | None,
) -> VectorRecallResult:
    from aimlab.sag.core.storage.index_schemas import valid_cosine_vector
    from aimlab.sag.core.storage.repositories.search_scope import active_generation_vector_filter

    for key in visibility.inactive_data_source_ids:
        sources.pop(key, None)
    if not sources:
        return VectorRecallResult()

    # Do not turn per-partition allowlists into one cross-product of all document IDs.
    scopes = []
    for partition, ids in sources.items():
        clause = Filter.eq("data_source_id", partition)
        if ids is not None:
            clause = Filter.all(clause, Filter.one_of("source_id", ids))
        scopes.append(clause)
    filters = Filter.all(Filter.any(*scopes), active_generation_vector_filter(visibility))
    managed = set(visibility.managed_sources)
    active = {
        (item.data_source_id, item.source_id): item.generation_id for item in visibility.generations
    }

    started = perf_counter()
    if isinstance(query, str):
        if not query.strip():
            raise InvalidInputError("Query text cannot be empty")
        vector = await resources.embedding.generate(query)
    else:
        vector = query
    if not valid_cosine_vector(vector, dimensions):
        raise InvalidInputError("Expected a finite, non-zero vector of the configured width")
    embedded = perf_counter()

    async def channel(field: str) -> tuple[VectorHit, ...]:
        hits = await resources.vector.query(
            "event_vectors_wide" if events else "source_chunks",
            VectorQuery(vector=vector, vector_field=field, filters=filters, limit=top_k),
        )
        # A faulty adapter must not leak results even if it ignores a pushed-down filter.
        for hit in hits:
            partition = hit.payload.get("data_source_id", "")
            source = hit.payload.get("source_id", "")
            generation = hit.payload.get("generation_id")
            key = (partition, source)
            if (
                not isinstance(partition, str)
                or not isinstance(source, str)
                or partition not in sources
                or not source
                or ((ids := sources[partition]) is not None and source not in ids)
                or (key in managed and key not in active)
                or generation != active.get(key)
            ):
                raise SearchStageError(
                    "Vector backend returned a result outside the requested scope",
                    stage="search",
                    code="search_scope_violation",
                )
            if not hit.id.strip() or not math.isfinite(hit.score):
                raise SearchStageError(
                    "Vector backend returned an invalid result",
                    stage="search",
                    code="search_result_contract_violation",
                )
        return tuple(hits)

    if events:
        content, title = await gather_or_cancel(channel("content_vector"), channel("title_vector"))
    else:
        content, title = await channel("content_vector"), ()
        if any(hit.payload.get("chunk_type") == "TABLE" for hit in content):
            from aimlab.sag.core.storage.repositories.source_chunk_repository import (
                hydrate_table_locations,
            )

            rows = await hydrate_table_locations(
                [{**hit.payload, "chunk_id": hit.id} for hit in content],
                resources.relational.session_factory(),
            )
            content = tuple(
                replace(hit, payload={**hit.payload, "extra_data": row["extra_data"]})
                if "extra_data" in row
                else hit
                for hit, row in zip(content, rows, strict=True)
            )
    return VectorRecallResult(
        content=content,
        title=title,
        embedding_ms=(embedded - started) * 1000 if isinstance(query, str) else 0.0,
        search_ms=(perf_counter() - embedded) * 1000,
    )
