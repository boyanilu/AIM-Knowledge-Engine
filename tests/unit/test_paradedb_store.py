"""ParadeDB(pg_search)向量后端的 SQL 生成与能力声明单测(纯函数,免真机)。

端到端(建 BM25 索引/@@@ 检索/中文分词)需真机 ParadeDB,见 docker-compose.yml 的
`paradedb` 服务与 tests/integration。此处只验证分词器选择、DDL/SQL 构建与
LEXICAL_SEARCH 能力声明——这是无实例时的回归防线。

关键回归点:裸 pgvector 走 ILIKE 降级且相关性打死分 1.0,RRF 融合拿不到排序信号;
ParadeDB 必须给出真实 paradedb.score。
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aimlab.sag.core.adapters import VectorQuery
from aimlab.sag.core.adapters.capabilities import Capability, has_capability
from aimlab.sag.core.adapters.defaults import ParadeDBVectorStoreAdapter, PgVectorStoreAdapter
from aimlab.sag.core.storage import paradedb_store as pdb
from aimlab.sag.core.storage.paradedb_store import ParadeDBStore
from aimlab.sag.core.storage.pgvector_store import PgVectorStore
from aimlab.sag.exceptions import InvalidInputError


def test_tokenizer_selection_by_language() -> None:
    assert pdb._tokenizer_for("zh") == "jieba"
    assert pdb._tokenizer_for("zh-CN") == "jieba"
    assert pdb._tokenizer_for("ja") == "lindera"
    assert pdb._tokenizer_for("ko") == "lindera"
    assert pdb._tokenizer_for("en") == "default"
    assert pdb._tokenizer_for(None) == "default"


def test_store_subclasses_pgvector_store() -> None:
    """向量路径复用 pgvector 实现,只覆盖 BM25 那一路。"""
    assert issubclass(ParadeDBStore, PgVectorStore)


def test_bm25_index_ddl_uses_declared_text_fields() -> None:
    sql = ParadeDBStore._bm25_index_sql(
        "entity_vectors", ["event_desc", "entity_name"], tokenizer="jieba"
    )
    assert "CREATE INDEX IF NOT EXISTS" in sql
    assert "entity_vectors_bm25_idx" in sql
    assert "USING bm25" in sql
    assert "jieba" in sql
    assert "event_desc" in sql and "entity_name" in sql


def test_bm25_index_ddl_text_fields_is_valid_json_literal() -> None:
    """text_fields 必须是单引号字符串里的合法 JSON。

    pg_search 用 serde_json 解析该值,Python 风格的单引号 dict 会报
    ``key must be a string``;写成 "..." 则被 PG 当标识符截断到 63 字节。
    两种写法都只在建索引时 warning,词法检索静默失效,故在此固定契约。
    """
    sql = ParadeDBStore._bm25_index_sql(
        "entity_vectors", ["event_desc", "entity_name"], tokenizer="jieba"
    )
    assert 'text_fields="' not in sql, "text_fields 不能用双引号(会被当标识符截断)"
    payload = sql.split("text_fields='")[1].rstrip("')")
    assert json.loads(payload) == {
        "event_desc": {"tokenizer": {"type": "jieba"}},
        "entity_name": {"tokenizer": {"type": "jieba"}},
    }


def test_bm25_index_ddl_omitted_without_text_fields() -> None:
    assert ParadeDBStore._bm25_index_sql("entity_vectors", [], tokenizer="jieba") is None


def test_lexical_search_uses_at_at_at_and_real_score() -> None:
    """@@@ 操作符 + paradedb.score,而非 ILIKE + 死分 1.0。"""
    sql = ParadeDBStore._lexical_sql("entity_vectors", ["event_desc"], limit=10)
    assert "@@@" in sql
    assert "paradedb.score" in sql
    assert "ILIKE" not in sql
    assert "1.0 AS" not in sql


def test_capabilities_declare_lexical_search() -> None:
    """声明 LEXICAL_SEARCH 才能放开 pruned_expand_llm / pruned_expand_rff。"""
    caps = ParadeDBVectorStoreAdapter.capabilities
    assert Capability.LEXICAL_SEARCH in caps
    assert Capability.VECTOR_KNN in caps
    assert Capability.FILTERED_KNN in caps


def test_bare_pgvector_still_fails_fast_on_lexical() -> None:
    """新 provider 不得放宽裸 pgvector 的 fail-fast 行为(未装扩展的用户应拿到明确报错)。"""
    assert Capability.LEXICAL_SEARCH not in PgVectorStoreAdapter.capabilities
    assert has_capability(PgVectorStoreAdapter, Capability.LEXICAL_SEARCH) is False


# ── multi_match / match → BM25 解析与合并(仓库层发 multi_match)─────────


def test_split_lexical_handles_multi_match_with_boosts() -> None:
    """仓库层真实查询形态:multi_match + title^2 权重。"""
    text, fields = ParadeDBStore._split_lexical(
        {"multi_match": {"query": "特朗普", "fields": ["title^2", "content"]}}
    )
    assert text == "特朗普"
    assert fields == [("title", 2.0), ("content", 1.0)]


def test_split_lexical_handles_match_in_bool_must() -> None:
    text, fields = ParadeDBStore._split_lexical(
        {
            "bool": {
                "must": [{"match": {"content": {"query": "稳定币"}}}],
                "filter": [{"terms": {"event_id": ["e1", "e2"]}}],
            }
        }
    )
    assert text == "稳定币"
    assert fields == [("content", 1.0)]


def test_split_lexical_returns_none_without_text_clause() -> None:
    assert ParadeDBStore._split_lexical({"match_all": {}}) is None
    assert ParadeDBStore._split_lexical({"bool": {"filter": [{"term": {"type": "CHAT"}}]}}) is None
    assert ParadeDBStore._split_lexical(None) is None


class _FakeRow:
    def __init__(self, mapping: dict) -> None:
        self._mapping = mapping


class _FakeResult:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = [_FakeRow(r) for r in rows]

    def fetchall(self) -> list[_FakeRow]:
        return self._rows


def _store_with_engine(
    columns: list[str], *, execute_results: list[list[dict]]
) -> tuple[ParadeDBStore, MagicMock]:
    """构造注入假引擎的 ParadeDBStore:逐字段 BM25 调用依次返回 execute_results。"""
    store = ParadeDBStore(runtime=None)
    store._table_exists = AsyncMock(return_value=True)
    store._existing_columns = AsyncMock(return_value=set(columns))
    store._scalar_columns = AsyncMock(return_value=list(columns))
    conn = MagicMock()
    conn.execute = AsyncMock(side_effect=[_FakeResult(rows) for rows in execute_results])
    engine = MagicMock()
    engine.connect.return_value = AsyncMock()
    engine.connect.return_value.__aenter__.return_value = conn
    store._engine = MagicMock(return_value=engine)
    return store, conn


def test_search_multi_match_runs_bm25_and_merges_scores() -> None:
    """核心回归:multi_match 必须走 @@@ + 真分数,而非 ILIKE 死分 1.0。

    title^2(1.0→2.0)与 content(0.5→1.0)合并取 max,RRF 因此拿到排序信号。
    """
    columns = ["id", "event_id", "title", "content"]
    store, conn = _store_with_engine(
        columns,
        execute_results=[
            [{"id": "e1", "event_id": "e1", "title": "a", "content": "b", "_score": 1.0}],
            [{"id": "e1", "event_id": "e1", "title": "a", "content": "b", "_score": 0.5}],
        ],
    )
    query = {"multi_match": {"query": "特朗普", "fields": ["title^2", "content"]}}
    resp = asyncio.run(
        store.search("event_vectors_wide", query, size=10, return_full_response=True)
    )
    calls = conn.execute.call_args_list
    assert len(calls) == 2  # 每字段一次独立 BM25
    for call in calls:
        sql, params = call.args
        assert "@@@" in sql.text and "ILIKE" not in sql.text
        assert params["q"] == "特朗普"
    assert resp["total"] == 1
    assert resp["hits"][0]["score"] == 2.0  # title 加权 2.0 胜出


def test_search_skips_unknown_multi_match_fields() -> None:
    """multi_match 引用 schema 外字段时跳过,不产生非法 SQL。"""
    columns = ["id", "event_id", "title", "content"]
    store, conn = _store_with_engine(columns, execute_results=[[]])
    query = {"multi_match": {"query": "x", "fields": ["nope^3", "title"]}}
    asyncio.run(store.search("event_vectors_wide", query, size=10))
    calls = conn.execute.call_args_list
    assert len(calls) == 1  # nope 被跳过,只剩 title
    sql = calls[0].args[0].text
    assert '"title"' in sql and '"nope"' not in sql


def test_only_filter_queries_fall_back_to_pgvector() -> None:
    columns = ["id", "event_id", "title"]
    store, conn = _store_with_engine(columns, execute_results=[])
    query = {"multi_match": {"query": "x", "fields": ["nope^3"]}}
    assert asyncio.run(store.search("event_vectors_wide", query)) == []
    conn.execute.assert_not_called()
    with patch.object(PgVectorStore, "search", new=AsyncMock(return_value=[])) as fallback:
        asyncio.run(store.search("event_vectors_wide", {"term": {"event_id": "event"}}))
    fallback.assert_awaited_once()


async def test_paradedb_text_projection_and_invalid_boosts() -> None:
    row = {"id": "e", "title": "alpha", "title_vector": "[1,0]", "_score": 2.0}
    raw, conn = _store_with_engine(list(row), execute_results=[[row], [row]])
    store = ParadeDBVectorStoreAdapter()
    store._client = raw
    query = VectorQuery(text="alpha", text_fields=("title^2",), include_vectors=True)
    [hit] = await store.query("event_vectors_wide", query)
    assert hit.vectors == {"title_vector": [1.0, 0.0]} and hit.payload == {"title": "alpha"}
    assert hit.score == 4.0
    raw._scalar_columns.assert_awaited_once_with("event_vectors_wide", True)
    for boost in ("nan", "inf", "-1"):
        with pytest.raises(InvalidInputError):
            await store.query(
                "event_vectors_wide", VectorQuery(text="x", text_fields=(f"title^{boost}",))
            )
    conn.execute.assert_awaited_once()
    with pytest.raises(InvalidInputError):
        await store.query("event_vectors_wide", VectorQuery(text="x", text_fields=("title^1e308",)))
