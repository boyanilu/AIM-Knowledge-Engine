"""ParadeDB 将 pgvector 的余弦检索与 pg_search 的分字段 BM25 放在同一张表。"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

from sqlalchemy import text

from aimlab.sag.core.storage.index_schemas import INDEX_SCHEMAS
from aimlab.sag.core.storage.lexical import split_lexical
from aimlab.sag.core.storage.pgvector_store import (
    PgVectorStore,
    _decode_vectors,
    _ident,
    _table_ident,
)
from aimlab.sag.exceptions import InvalidInputError


def _tokenizer_for(language: str | None) -> str:
    """按语言选 pg_search 分词器;接受 ``zh-CN`` 这类带地区码的写法。

    默认分词器走 Unicode Annex #29 词边界,对 CJK 基本等于不切分,故必须显式指定。
    """
    primary = (language or "").replace("_", "-").split("-")[0].lower()
    return {"zh": "jieba", "ja": "japanese_lindera", "ko": "korean_lindera"}.get(primary, "default")


def _text_columns(index: str) -> list[str]:
    schema = INDEX_SCHEMAS.get(index)
    return [*schema.text_fields, *schema.text_keyword_fields] if schema else []


class ParadeDBStore(PgVectorStore):
    """pgvector 向量 + pg_search BM25 的单库实现。"""

    def __init__(
        self,
        *,
        runtime: Any | None = None,
        storage_mode: str = "normal",
        embedding_dimensions: int | None = None,
        language: str = "en",
    ) -> None:
        super().__init__(
            runtime=runtime,
            storage_mode=storage_mode,
            embedding_dimensions=embedding_dimensions,
        )
        self._language = language

    # ── 建表:在 pgvector 表结构之上补 BM25 索引 ──────────────
    async def _create_secondary_indexes(self, conn: Any, index: str, table: str) -> None:
        """与建表共用事务，分词器或扩展缺失时不能留下只有向量的半成品。"""
        statement = self._bm25_index_sql(
            table, _text_columns(index), tokenizer=_tokenizer_for(self._language)
        )
        if statement is not None:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_search"))
            await conn.execute(text(statement))

    def _secondary_index_diffs(self, index: str, definitions: Sequence[str]) -> list[str]:
        """只读验证已有表，按 pg_search 的 text_fields 或显式类型转换识别分词器。"""
        columns = _text_columns(index)
        tokenizer = _tokenizer_for(self._language)
        for definition in definitions:
            if not re.search(r" using (?:bm25|paradedb) ", definition):
                continue
            fields, _, options = definition.partition(" with ")
            if not re.search(r"\bkey_field\s*=\s*'?id'?\s*[,)]", options):
                continue
            match = re.search(r"\btext_fields\s*=\s*'([^']+)'", options)
            settings = json.loads(match[1]) if match else {}
            if all(
                re.search(rf"\b{col}\b", fields)
                and (
                    settings.get(col, {}).get("tokenizer", {}).get("type") == tokenizer
                    or re.search(rf'\b{col}\b[" )]*::pdb\.{tokenizer}\b', fields)
                )
                for col in columns
            ):
                return []
        return [f"{index}: 缺少覆盖 {', '.join(columns)} 的 BM25 索引（{tokenizer}）"]

    @staticmethod
    def _bm25_index_sql(table: str, columns: list[str], *, tokenizer: str) -> str | None:
        """构建 pg_search BM25 索引 DDL;无可索引文本列时返回 ``None``。"""
        if not columns:
            return None
        # pg_search 用 serde_json 解析 text_fields,必须是合法 JSON(双引号 key);
        # 且要作为字符串字面量传入——写成 "..." 会被 PG 当标识符并截断到 63 字节。
        fields = json.dumps(
            {_ident(col): {"tokenizer": {"type": tokenizer}} for col in columns},
            ensure_ascii=False,
        ).replace("'", "''")
        quoted = ", ".join(f'"{_ident(col)}"' for col in columns)
        return (
            f'CREATE INDEX IF NOT EXISTS "{table}_bm25_idx" ON "{table}" '
            f"USING bm25 (id, {quoted}) "
            f"WITH (key_field='id', text_fields='{fields}')"
        )

    @staticmethod
    def _lexical_sql(
        table: str,
        select_columns: list[str],
        *,
        limit: int,
        offset: int = 0,
        where: str = "",
        match_field: str = "",
    ) -> str:
        """使用索引分词器匹配自然语言，避免将用户问题中的标点解析成查询语法。"""
        field = _ident(match_field or select_columns[0])
        bm25_where = f'"{field}" @@@ pdb.match_disjunction(CAST(:q AS TEXT))'
        where_sql = f"({where}) AND {bm25_where}" if where else bm25_where
        select_cols = ", ".join(f'"{c}"' for c in select_columns)
        return (
            f"SELECT {select_cols}, pdb.score(id) AS _score "
            f'FROM "{table}" WHERE {where_sql} '
            f"ORDER BY _score DESC, id LIMIT {int(limit)} OFFSET {int(offset)}"
        )

    _split_lexical = staticmethod(split_lexical)

    # ── 词法检索:ES DSL multi_match/match → pg_search @@@ + 真 BM25 分数 ──
    async def search(
        self,
        index: str,
        query: dict[str, Any],
        size: int = 10,
        from_: int = 0,
        routing: str | None = None,
        return_full_response: bool = False,
        include_vector: bool = False,
        **kwargs: Any,
    ) -> Any:
        lexical = self._split_lexical(query)
        if lexical is None:
            # 无词法子句:纯过滤/排序,交回 pgvector 实现(行为一致)。
            return await super().search(
                index,
                query,
                size=size,
                from_=from_,
                routing=routing,
                return_full_response=return_full_response,
                include_vector=include_vector,
                **kwargs,
            )

        table = _table_ident(index)
        if table not in self._ready_tables and not await self._table_exists(table):
            return {"total": 0, "max_score": 0, "hits": []} if return_full_response else []

        needle, requested = lexical
        where, params = self._translate_filter(query, index=index)

        available = _text_columns(index)
        fields: list[tuple[str, float]] = []
        for raw_field, boost in requested:
            if not math.isfinite(boost) or boost <= 0:
                raise InvalidInputError("Expected a finite positive BM25 boost")
            field = raw_field.removesuffix(".keyword")
            if field in available:
                fields.append((field, boost))
        if not fields:
            # Falling back to a pure filter would silently discard the search text.
            return {"total": 0, "max_score": 0, "hits": []} if return_full_response else []

        columns = await self._scalar_columns(table, include_vector)
        rows = await self._bm25_rows(
            table,
            list(columns),
            needle,
            fields,
            where,
            params,
            limit=from_ + size,
        )
        rows = rows[from_ : from_ + size]
        if include_vector:
            _decode_vectors(index, rows)

        if not return_full_response:
            return [{k: v for k, v in row.items() if k != "_score"} for row in rows]
        scores = [float(row.get("_score") or 0.0) for row in rows]
        return {
            "total": len(rows),
            "max_score": max(scores, default=0),
            "hits": [
                {
                    "id": row.get("id"),
                    "score": float(row.get("_score") or 0.0),
                    "source": {k: v for k, v in row.items() if k != "_score"},
                    "index": index,
                }
                for row in rows
            ],
        }

    async def _bm25_rows(
        self,
        table: str,
        columns: list[str],
        needle: str,
        fields: list[tuple[str, float]],
        where: str,
        params: dict[str, Any],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        """逐字段 BM25 检索,按 id 合并取 max(权重×score),分数降序返回。

        pg_search 的 ``@@@`` 是单字段操作符,multi_match 需逐字段查询后在
        Python 侧合并;权重乘到 ``pdb.score`` 上(与 LanceDB 一致)。
        """
        merged: dict[str, tuple[dict[str, Any], float]] = {}
        qparams = {**params, "q": needle}
        async with self._engine().connect() as conn:
            for field, boost in fields:
                sql = self._lexical_sql(table, columns, limit=limit, where=where, match_field=field)
                result = await conn.execute(text(sql), qparams)
                for record in result.fetchall():
                    row = dict(record._mapping)
                    rid = row["id"]
                    score = float(row["_score"]) * boost
                    if not math.isfinite(score):
                        raise InvalidInputError("BM25 boost produced a non-finite score")
                    prev = merged.get(rid)
                    if prev is None or prev[1] < score:
                        merged[rid] = (row, score)
        ordered = sorted(merged.values(), key=lambda item: (-item[1], item[0]["id"]))
        return [dict(row, _score=score) for row, score in ordered]
