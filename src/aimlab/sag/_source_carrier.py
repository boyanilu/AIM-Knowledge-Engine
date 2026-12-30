"""Stage the shared source fields separately from immutable generation rows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from aimlab.sag.db import Article, ArticleParseStatus, ChatConversation, SourceChunk
from aimlab.sag.exceptions import OperationConflictError
from aimlab.sag.pipeline.contracts import ChunkSet, SourceDescriptor


@dataclass(slots=True)
class CarrierUpdate:
    """Small checkpoint for fields not recoverable from the candidate chunks."""

    title: str | None
    messages_count: int = 0
    last_message_time: str | None = None
    summary: str | None = None
    summary_metadata: dict[str, Any] | None = None

    @classmethod
    def from_chunks(cls, descriptor: SourceDescriptor, chunks: ChunkSet) -> CarrierUpdate:
        if descriptor.source_type in {"article", "text"}:
            return cls(title=descriptor.title or "Untitled")
        last = next((unit.timestamp for unit in reversed(chunks.units) if unit.timestamp), None)
        if last is not None and last.tzinfo is not None:
            last = last.astimezone(UTC).replace(tzinfo=None)
        return cls(
            title=descriptor.title,
            messages_count=len(chunks.units),
            last_message_time=last.isoformat() if last is not None else None,
        )

    def apply(
        self,
        carrier: Article | ChatConversation,
        descriptor: SourceDescriptor,
        *,
        source_version: str,
        chunk_version: str,
        contract_version: str,
        generation_id: str | None,
        content: str,
        published: bool = False,
    ) -> None:
        previous = carrier.extra_data or {}
        same_source = (previous.get("sag_pipeline") or {}).get("source_version") == source_version
        extra = dict(descriptor.metadata)
        extra.pop("sag_summary", None)
        if self.summary_metadata is not None:
            extra["sag_summary"] = self.summary_metadata
        elif same_source and previous.get("sag_summary"):
            extra["sag_summary"] = previous["sag_summary"]
        extra["sag_pipeline"] = {
            "source_version": source_version,
            "chunk_version": chunk_version,
            "contract_version": contract_version,
            "source_type": str(descriptor.source_type),
            "generation_id": generation_id,
        }
        carrier.extra_data = extra
        if isinstance(carrier, Article):
            carrier.title = self.title or "Untitled"
            carrier.document_id = descriptor.external_id
            carrier.content = content
            if self.summary is not None or not same_source:
                carrier.summary = self.summary
            carrier.status = "COMPLETED" if published else "PENDING"
            carrier.parse_status = (
                ArticleParseStatus.COMPLETED if published else ArticleParseStatus.PARSED
            )
            carrier.error = None
        else:
            carrier.title = self.title
            carrier.creator_id = descriptor.creator_id
            carrier.source_id = descriptor.external_id
            carrier.messages_count = self.messages_count
            carrier.last_message_time = (
                datetime.fromisoformat(self.last_message_time) if self.last_message_time else None
            )
            carrier.parse_status = "COMPLETED" if published else "PARSED"

    async def publish(
        self,
        session: Any,
        descriptor: SourceDescriptor,
        *,
        generation_id: str,
        source_version: str,
        chunk_version: str,
        contract_version: str,
        chunk_count: int,
    ) -> None:
        model = Article if descriptor.source_type in {"article", "text"} else ChatConversation
        carrier = await session.get(model, descriptor.source_id)
        if carrier is None or carrier.data_source_id != descriptor.data_source_id:
            raise OperationConflictError("candidate source carrier is missing")
        content = ""
        if isinstance(carrier, Article):
            content = await generation_content(
                session, carrier.data_source_id, carrier.id, generation_id, chunk_count
            )
        self.apply(
            carrier,
            descriptor,
            source_version=source_version,
            chunk_version=chunk_version,
            contract_version=contract_version,
            generation_id=generation_id,
            content=content,
            published=True,
        )


async def generation_content(
    session: Any, data_source_id: str, source_id: str, generation_id: str, chunk_count: int
) -> str:
    """Reconstruct the body without copying it into every extraction checkpoint."""
    rows = (
        await session.scalars(
            select(SourceChunk.content)
            .where(
                SourceChunk.data_source_id == data_source_id,
                SourceChunk.source_id == source_id,
                SourceChunk.source_type == "ARTICLE",
                SourceChunk.generation_id == generation_id,
            )
            .order_by(SourceChunk.rank)
        )
    ).all()
    if len(rows) != chunk_count:
        raise OperationConflictError("candidate source chunks changed before publication")
    return "\n\n".join(rows)
