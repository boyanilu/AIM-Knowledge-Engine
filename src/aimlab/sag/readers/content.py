"""Published article, literal search and chunk data."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, NamedTuple
from urllib.parse import quote

from sqlalchemy import case, or_, select

from aimlab.sag.db.models import Article, ArticleSection, SourceChunk

from ._scope import PublishedQueries, any_id, check_limit, same_id


class Heading(NamedTuple):
    id: str
    heading: str | None
    rank: int


class TextHit(NamedTuple):
    id: str
    heading: str | None
    content: str | None
    source_id: str


class Chunk(NamedTuple):
    id: str
    heading: str | None
    content: str | None
    raw_content: str | None
    rank: int
    source_id: str
    repeated_header_sections: tuple[tuple[str, dict[str, Any]], ...] = ()


class ContentQueries(PublishedQueries):
    """Read published bodies and pieces of evidence from one or more partitions."""

    async def headings(self, *, limit: int) -> list[Heading]:
        check_limit(limit)
        stmt = (
            select(SourceChunk.id, SourceChunk.heading, SourceChunk.rank)
            .where(self._where(SourceChunk))
            .order_by(SourceChunk.rank, SourceChunk.id)
            .limit(limit)
        )
        return [Heading(*row) for row in await self._session.execute(stmt)]

    async def article(self, article_id: str) -> str | None:
        return await self._session.scalar(
            select(Article.content).where(
                same_id(Article.id, article_id), self._where(Article, point=True)
            )
        )

    async def grep(self, pattern: str, *, limit: int) -> list[TextHit]:
        """Case-insensitive literal matches, including SQL wildcard characters."""
        check_limit(limit)
        needle = pattern.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        stmt = (
            select(SourceChunk.id, SourceChunk.heading, SourceChunk.content, SourceChunk.source_id)
            .where(self._where(SourceChunk), SourceChunk.content.ilike(f"%{needle}%", escape="\\"))
            .order_by(SourceChunk.rank, SourceChunk.id)
            .limit(limit)
        )
        return [TextHit(*row) for row in await self._session.execute(stmt)]

    async def image_references(self, paths: Collection[str], *, limit: int) -> list[Chunk]:
        """Return possible references, prioritizing exact path matches for caller-side parsing."""
        check_limit(limit)
        if not paths:
            return []
        columns = (SourceChunk.content, SourceChunk.raw_content)

        def mentions(values: Collection[str]):
            terms = {spelling for value in values for spelling in (value, quote(value, safe="/"))}
            return or_(
                *(
                    column.contains(term, autoescape=True)
                    for column in columns
                    for term in sorted(terms)
                )
            )

        # A partially percent-encoded filename may match neither spelling.
        # HTML can also use character references, even in the /images/ separator.
        # Only the Markdown parser in the caller can prove an exact reference.
        possible = or_(
            mentions({path.rsplit("/", 1)[-1] for path in paths}),
            *(column.like("%/images/%!%%", escape="!") for column in columns),
            *(column.ilike("%<img%&%") for column in columns),
        )
        stmt = (
            select(
                SourceChunk.id,
                SourceChunk.heading,
                SourceChunk.content,
                SourceChunk.raw_content,
                SourceChunk.rank,
                SourceChunk.source_id,
            )
            .where(self._where(SourceChunk, point=True), possible)
            .order_by(case((mentions(paths), 0), else_=1), SourceChunk.rank, SourceChunk.id)
            .limit(limit)
        )
        return [Chunk(*row) for row in await self._session.execute(stmt)]

    async def chunk(self, chunk_id: str) -> Chunk | None:
        """Return chunk data and the matching sections of a split table, in original order."""
        row = await self._session.scalar(
            select(SourceChunk).where(
                same_id(SourceChunk.id, chunk_id), self._where(SourceChunk, point=True)
            )
        )
        if row is None:
            return None
        sections: tuple[tuple[str, dict[str, Any]], ...] = ()
        metadata = row.extra_data if isinstance(row.extra_data, dict) else {}
        if (
            metadata.get("header_repeated")
            and isinstance(row.references, list)
            and all(isinstance(ref, str) for ref in row.references)
        ):
            result = await self._session.execute(
                select(ArticleSection.raw_content, ArticleSection.extra_data)
                .where(
                    same_id(ArticleSection.article_id, row.source_id),
                    same_id(ArticleSection.generation_id, row.generation_id),
                    any_id(ArticleSection.id, row.references),
                )
                .order_by(ArticleSection.order_index)
            )
            sections = tuple(
                (raw, extra) for raw, extra in result if raw and isinstance(extra, dict)
            )
        return Chunk(
            row.id, row.heading, row.content, row.raw_content, row.rank, row.source_id, sections
        )
