"""Published article, literal search and chunk data."""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any, NamedTuple
from urllib.parse import quote, unquote

from sqlalchemy import case, func, or_, select

from aimlab.sag._table_location import table_location
from aimlab.sag.db.models import Article, ArticleSection, SourceChunk
from aimlab.sag.exceptions import InvalidInputError
from aimlab.sag.utils import normalize_heading_text

from ._scope import PublishedQueries, any_id, check_limit, literal_match, same_id


class Heading(NamedTuple):
    id: str
    heading: str | None
    rank: int


class SectionHeading(NamedTuple):
    """A heading occurrence. Continuation chunks have no opening section or level."""

    id: str
    heading: str | None
    rank: int
    section_id: str | None
    level: int | None


def _section_heading(
    chunk_id: str, heading: str | None, rank: int, references: Any, prefix: str | None
) -> SectionHeading:
    # A repeated label can be a new sibling, a child, or a continuation.
    # Only an opening Markdown heading establishes a new section.
    first_line = (prefix or "").lstrip("\r\n\ufeff").partition("\n")[0]
    match = re.match(r"^ {0,3}(#{1,6})[ \t]+(.+)$", first_line)
    if (
        not match
        or not heading
        or normalize_heading_text(match[2]) != normalize_heading_text(heading)
    ):
        return SectionHeading(chunk_id, heading, rank, None, None)
    first = references[0] if isinstance(references, list) and references else None
    section_id = first if isinstance(first, str) and first else chunk_id
    return SectionHeading(chunk_id, heading, rank, section_id, len(match[1]))


class TextHit(NamedTuple):
    id: str
    heading: str | None
    content: str | None
    source_id: str


class LocatedTextHit(NamedTuple):
    id: str
    heading: str | None
    content: str | None
    source_id: str
    metadata: dict[str, Any]


class Chunk(NamedTuple):
    id: str
    heading: str | None
    content: str | None
    raw_content: str | None
    rank: int
    source_id: str
    repeated_header_sections: tuple[tuple[str, dict[str, Any]], ...] = ()


def _image_spellings(path: str) -> set[str]:
    # Keep an encoded slash inside its segment. It must not become a directory boundary.
    parts = [unquote(part) for part in path.split("/")]
    decoded = path if any("/" in part for part in parts) else "/".join(parts)
    return {
        path,
        quote(path, safe="/"),
        decoded,
        decoded.replace(" ", "%20"),
        quote(decoded, safe="/"),
    }


def _image_reference_pattern(paths: Collection[str]) -> str:
    # Match a complete Markdown destination or HTML src before applying the
    # page limit. A directory suffix and a longer filename are both near misses.
    spellings = {
        spelling for path in paths for spelling in _image_spellings(path.removeprefix("./"))
    }
    return (
        r"""(^|\]\(\s*<?|\s[sS][rR][cC]\s*=\s*["']?)(\./)?("""
        + "|".join(re.escape(value) for value in sorted(spellings))
        + r""")($|[)>"']|\s+["'()>]|\s+/>)"""
    )


class ContentQueries(PublishedQueries):
    """Read published bodies and pieces of evidence from one or more partitions."""

    def _heading_page(self, offset: int):
        if not isinstance(offset, int) or offset < 0:
            raise InvalidInputError("Read offset must be a nonnegative integer")
        return (
            select(SourceChunk.id, SourceChunk.heading, SourceChunk.rank)
            .where(self._where(SourceChunk))
            .order_by(SourceChunk.rank, SourceChunk.id)
            .offset(offset)
        )

    async def headings(self, *, limit: int, offset: int = 0) -> list[Heading]:
        check_limit(limit)
        stmt = self._heading_page(offset).limit(limit)
        return [Heading(*row) for row in await self._session.execute(stmt)]

    async def section_headings(self, *, limit: int | None, offset: int = 0) -> list[SectionHeading]:
        """Pass limit=None for a full outline from a single published snapshot."""
        if limit is not None:
            check_limit(limit)
        body = func.coalesce(func.nullif(SourceChunk.raw_content, ""), SourceChunk.content)
        # Stored headings are at most 500 characters. Read a bounded prefix
        # with room for the Markdown marker and inline formatting.
        stmt = self._heading_page(offset).add_columns(
            SourceChunk.references, func.substr(body, 1, 1024)
        )
        rows = await self._session.stream(stmt.limit(limit).execution_options(yield_per=300))
        try:
            return [_section_heading(*row) async for row in rows]
        finally:
            await rows.close()

    async def article(self, article_id: str) -> str | None:
        return await self._session.scalar(
            select(Article.content).where(
                same_id(Article.id, article_id), self._where(Article, point=True)
            )
        )

    async def _grep_query(self, pattern: str, limit: int):
        check_limit(limit)
        # Unicode case folding cannot add, remove or change these ideographs
        # or ASCII digits. Avoid folding the entire body for each lookup term.
        if re.fullmatch(r"[0-9\u3400-\u4dbf\u4e00-\u9fff]+", pattern):
            if self._session.get_bind().dialect.name == "sqlite":
                matches = func.instr(SourceChunk.content, pattern) > 0
            else:
                matches = SourceChunk.content.like(f"%{pattern}%")
        else:
            matches = await literal_match(self._session, SourceChunk.content, pattern)
        return (
            select(SourceChunk.id, SourceChunk.heading, SourceChunk.content, SourceChunk.source_id)
            .where(self._where(SourceChunk), matches)
            .order_by(SourceChunk.rank, SourceChunk.id)
            .limit(limit)
        )

    async def grep(self, pattern: str, *, limit: int) -> list[TextHit]:
        """Case-insensitive literal matches, including SQL wildcard characters."""
        stmt = await self._grep_query(pattern, limit)
        return [TextHit(*row) for row in await self._session.execute(stmt)]

    async def grep_with_locations(self, pattern: str, *, limit: int) -> list[LocatedTextHit]:
        """The same literal hits as grep, with available worksheet coordinates."""
        stmt = (await self._grep_query(pattern, limit)).add_columns(SourceChunk.extra_data)
        return [
            LocatedTextHit(chunk_id, heading, content, source_id, table_location(extra))
            for chunk_id, heading, content, source_id, extra in await self._session.execute(stmt)
        ]

    async def image_references(self, paths: Collection[str], *, limit: int) -> list[Chunk]:
        """Return possible references, prioritizing exact path matches for caller-side parsing."""
        check_limit(limit)
        if not paths:
            return []
        columns = (SourceChunk.content, SourceChunk.raw_content)

        pattern = _image_reference_pattern(paths)
        # MySQL's default collation folds case. Asset paths are case-sensitive.
        if self._session.get_bind().dialect.name in {"mysql", "mariadb"}:
            pattern = "(?-i)" + pattern
        exact = or_(*(column.regexp_match(pattern) for column in columns))
        names = {name for path in paths for name in _image_spellings(path.rsplit("/", 1)[-1])}

        # Retain broad candidates for partial escapes and ambiguous references.
        # HTML can also use character references, even in the /images/ separator.
        # Only the Markdown parser in the caller can prove an exact reference.
        possible = or_(
            *(
                column.contains(name, autoescape=True)
                for column in columns
                for name in sorted(names)
            ),
            *(column.like("%/images/%!%%", escape="!") for column in columns),
            *(column.like("%(images/%!%%", escape="!") for column in columns),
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
            .order_by(case((exact, 0), else_=1), SourceChunk.rank, SourceChunk.id)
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
