"""OceanBase MySQL-mode full-text schema and BM25 scoring."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from sqlalchemy import RowMapping, text
from sqlalchemy.ext.asyncio import AsyncConnection

from aimlab.sag.exceptions import InvalidInputError, StorageSchemaMismatchError

# MATCH requires an index on exactly its column list. One index per searched
# field allows each repository to keep its own boosts.
_FIELDS = {
    "entity_vectors": ("name", "normalized_name"),
    "event_vectors_wide": ("title", "summary", "content"),
    "source_chunks": ("heading", "content"),
}
_FULLTEXT = re.compile(
    r"^\s*FULLTEXT\s+KEY\s+`([^`]+)`\s*\(\s*`([^`]+)`\s*\)\s+WITH\s+PARSER\s+`?ngram`?\s+"
    r"PARSER_PROPERTIES\s*=\s*\(\s*ngram_token_size\s*=\s*2\s*\)",
    re.MULTILINE | re.IGNORECASE,
)


def _supports_fulltext(version: str) -> bool:
    # OB_VERSION() returns the OceanBase release, VERSION() includes a MySQL prefix.
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?(?:[-+_ ]|$)", version)
    return bool(match and tuple(map(int, match.groups("0"))) >= (4, 3, 5, 1))


class OceanBaseFullText:
    """Per-store state. Never infer full-text support from the provider name."""

    def __init__(self) -> None:
        self._supported: bool | None = None
        self._verified: set[str] = set()
        self._incomplete: set[str] = set()

    @property
    def unavailable_reason(self) -> str | None:
        if self._supported is False:
            return "oceanbase_requires_4.3.5.1"
        if self._incomplete:
            return "oceanbase_fts_incomplete"
        if self._verified != _FIELDS.keys():
            return "oceanbase_fts_not_validated"
        return None

    async def supported(self, conn: AsyncConnection) -> bool:
        if self._supported is None:
            self._supported = _supports_fulltext(
                str(await conn.scalar(text("SELECT OB_VERSION()")))
            )
        return self._supported

    async def keys(self, conn: AsyncConnection, table: str) -> list[str]:
        if table not in _FIELDS or not await self.supported(conn):
            return []
        return [
            f"FULLTEXT KEY `ft_{col}` (`{col}`) WITH PARSER NGRAM PARSER_PROPERTIES=(ngram_token_size=2)"
            for col in _FIELDS[table]
        ]

    def forget(self, table: str) -> None:
        self._verified.discard(table)
        self._incomplete.discard(table)

    async def validate(
        self, conn: AsyncConnection, table: str, rows: Iterable[RowMapping] | None = None
    ) -> None:
        if table not in _FIELDS or not await self.supported(conn):
            return
        # information_schema.statistics exposes hidden __word_segment_* fields.
        # SHOW INDEX exposes real columns. The parser is only in SHOW CREATE TABLE.
        ddl = (await conn.execute(text(f"SHOW CREATE TABLE `{table}`"))).one()[1]
        parser_keys = set(_FULLTEXT.findall(ddl))
        if rows is None:
            rows = (await conn.execute(text(f"SHOW INDEX FROM `{table}`"))).mappings()
        visible = {
            row["Column_name"]
            for row in rows
            if row["Index_type"] == "FULLTEXT"
            and row["Visible"] == "YES"
            and str(row["Comment"]).lower() == "available"
            and (row["Key_name"], row["Column_name"]) in parser_keys
        }
        missing = [f"{table}.{field}" for field in _FIELDS[table] if field not in visible]
        if missing:
            self._verified.discard(table)
            self._incomplete.add(table)
            raise StorageSchemaMismatchError(
                "OceanBase 缺少可用的 NGRAM(2) 全文索引，请重建试用向量库",
                diffs=missing,
            )
        self._incomplete.discard(table)
        self._verified.add(table)


def ranked_matches(
    table: str,
    needle: str,
    fields: list[tuple[str, float]],
    params: dict[str, Any],
    *,
    projection: str,
    where: str,
    limit: int,
    offset: int = 0,
    per_source: bool = False,
) -> str:
    """One native full-text scan per field, with exact MAX aggregation before paging."""
    if per_source and (table != "entity_vectors" or offset):
        raise InvalidInputError("Per-source ranking requires the first page of entity matches")
    if not fields:
        raise InvalidInputError("OceanBase 全文检索至少需要一个索引字段")
    # NGRAM splits English and identifiers too. On plain ASCII queries require
    # at least one whole term in the matching field (e.g. oil vs. boiler).
    terms = needle.lower().split()
    exact_terms = (
        bool(terms)
        and len(needle) <= 128
        and all(re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", term) for term in terms)
    )
    if exact_terms:
        params["words"] = f"(^|[^a-z0-9])({'|'.join(terms)})([^a-z0-9]|$)"
    params["needle"] = needle

    # Joining MATCH predicates with OR yields a table scan on OceanBase 4.3.5.
    # With max aggregation, the winners must be in a field's top (offset + limit)
    # when every branch uses the same filters and deterministic tie-breaker.
    # A global field limit could discard every hit for a smaller partition.
    owner = ", BINARY `data_source_id` AS partition_id" if per_source else ""
    page = "" if per_source else f" ORDER BY _score DESC, `id` ASC LIMIT {offset + limit}"
    candidates: list[str] = []
    filters = f"({where}) AND " if where else ""
    for i, (field, boost) in enumerate(fields):
        column = field.removesuffix(".keyword")
        if column not in _FIELDS.get(table, ()) or not math.isfinite(boost) or boost <= 0:
            raise InvalidInputError(f"OceanBase 全文检索字段或权重无效: {field}")
        clause = f"MATCH(`{column}`) AGAINST (:needle IN NATURAL LANGUAGE MODE)"
        boundary = f" AND LOWER(`{column}`) REGEXP :words" if exact_terms else ""
        params[f"boost_{i}"] = boost
        statement = (
            f"SELECT `id`{owner}, :boost_{i} * {clause} AS _score FROM `{table}` "
            f"WHERE {filters}{clause}{boundary}{page}"
        )
        candidates.append(statement)
    union = (
        " UNION ALL ".join(f"({sql})" for sql in candidates)
        if len(candidates) > 1
        else candidates[0]
    )
    if per_source:
        return (
            f"SELECT {projection}, ranked._score AS _score FROM ("
            "SELECT matched_id, partition_id, _score, ROW_NUMBER() OVER ("
            "PARTITION BY partition_id ORDER BY _score DESC, matched_id ASC) AS hit_rank FROM ("
            f"SELECT `id` AS matched_id, partition_id, MAX(_score) AS _score FROM ({union}) AS candidates "
            "GROUP BY partition_id, `id`) AS matches"
            f") AS ranked JOIN `{table}` AS records ON records.`id` = ranked.matched_id "
            f"WHERE ranked.hit_rank <= {limit} ORDER BY ranked.partition_id, ranked.hit_rank"
        )
    return (
        f"SELECT {projection}, ranked._score AS _score FROM ("
        f"SELECT `id` AS matched_id, MAX(_score) AS _score FROM ({union}) AS candidates "
        f"GROUP BY `id` ORDER BY _score DESC, `id` ASC LIMIT {limit} OFFSET {offset}"
        f") AS ranked JOIN `{table}` AS records ON records.`id` = ranked.matched_id "
        f"ORDER BY ranked._score DESC, records.`id` ASC"
    )
