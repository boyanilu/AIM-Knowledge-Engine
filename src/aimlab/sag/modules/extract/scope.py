"""Check the persisted extraction target both before inference and at commit."""

from collections.abc import Sequence
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import aliased

from aimlab.sag.db import SourceChunk, SourceEvent
from aimlab.sag.pipeline.errors import StageInputError, StalePipelineReferenceError


async def validate_chunk_scope(
    session: Any,
    *,
    data_source_id: str,
    source_type: str,
    source_id: str,
    generation_id: str | None,
    chunk_ids: Sequence[str],
    allow_partial: bool,
) -> bool:
    """Return whether this refresh is local to a subset of independent chunks."""
    persisted = set(
        await session.scalars(
            select(SourceChunk.id).where(
                SourceChunk.data_source_id == data_source_id,
                SourceChunk.source_type == source_type,
                SourceChunk.source_id == source_id,
                SourceChunk.generation_id == generation_id,
            )
        )
    )
    selected = set(chunk_ids)
    if not selected or not selected <= persisted:
        raise StalePipelineReferenceError(
            "抽取目标包含已失效的分块", stage="extract", code="stale_chunk_reference"
        )
    if selected == persisted:
        return False
    if not allow_partial or generation_id is not None:
        raise StalePipelineReferenceError(
            "整源抽取需要完整的持久化分块集合", stage="extract", code="incomplete_chunk_set"
        )

    # Source summaries or other cross-chunk links cannot be refreshed in isolation.
    parent = aliased(SourceEvent)
    shared = await session.scalar(
        select(SourceEvent.id)
        .outerjoin(parent, SourceEvent.parent_id == parent.id)
        .where(
            SourceEvent.data_source_id == data_source_id,
            SourceEvent.source_type == source_type,
            SourceEvent.source_id == source_id,
            SourceEvent.generation_id.is_(None),
            SourceEvent.not_deleted(),
            or_(
                SourceEvent.chunk_id.is_(None),
                parent.chunk_id != SourceEvent.chunk_id,
            ),
        )
        .limit(1)
    )
    if shared is not None:
        raise StageInputError(
            "存在跨分块父事项，需整源刷新", stage="extract", code="partial_summary_not_supported"
        )
    return True
