"""Offline ParadeDB checks. Real pg_search coverage lives in test_paradedb_retrieval.py."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aimlab.sag.config import PostgresConnectionConfig
from aimlab.sag.core.adapters import Filter, VectorQuery
from aimlab.sag.core.adapters.capabilities import Capability, has_capability
from aimlab.sag.core.adapters.defaults import (
    ParadeDBVectorStoreAdapter,
    PgVectorStoreAdapter,
    _backend_filter,
)
from aimlab.sag.core.storage import paradedb_store as pdb
from aimlab.sag.core.storage import pgvector_store
from aimlab.sag.core.storage.paradedb_store import ParadeDBStore
from aimlab.sag.core.storage.pgvector_store import PgVectorStore
from aimlab.sag.exceptions import DatabaseError, InvalidInputError
from aimlab.sag.multimodal.postgres import PgImageStore
from aimlab.sag.multimodal.types import ImageScope


def test_tokenizer_selection_by_language() -> None:
    assert pdb._tokenizer_for("zh") == "jieba"
    assert pdb._tokenizer_for("zh-CN") == "jieba"
    assert pdb._tokenizer_for("ja") == "japanese_lindera"
    assert pdb._tokenizer_for("ko") == "korean_lindera"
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


def test_schema_requires_all_analyzed_columns_and_the_configured_tokenizer() -> None:
    store = ParadeDBStore(language="zh")
    index = "entity_vectors"
    fields = ["description", "name", "normalized_name"]
    ddl = store._bm25_index_sql(index, fields, tokenizer="jieba")
    assert ddl
    assert store._secondary_index_diffs(index, [ddl.lower()]) == []
    assert store._secondary_index_diffs(index, [])  # a bare pgvector table
    assert store._secondary_index_diffs(index, [ddl.lower().replace("jieba", "default", 1)])
    assert store._secondary_index_diffs(index, [ddl.lower().replace('"name", ', "")])
    casts = ", ".join(f"(({col})::pdb.jieba)" for col in fields)
    modern = f"create index x on t using paradedb (id, {casts}) with (key_field=id)"
    assert store._secondary_index_diffs(index, [modern]) == []
    assert store._secondary_index_diffs(index, [modern.replace("key_field=id", "key_field=name")])


def test_lexical_search_uses_at_at_at_and_real_score() -> None:
    """含标点的自然语言文本必须交给分词器。"""
    sql = ParadeDBStore._lexical_sql("entity_vectors", ["event_desc"], limit=10)
    assert "@@@ pdb.match_disjunction(CAST(:q AS TEXT))" in sql
    assert "pdb.score(id)" in sql
    assert "ORDER BY _score DESC, id LIMIT 10" in sql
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


def test_shared_pg_filters_match_json_elements_and_compare_utc_timestamps() -> None:
    filters = Filter.all(
        Filter.one_of("entity_ids", ["e'1", "other"]),
        Filter.eq("tags", "tag"),
        Filter.one_of("event_id", ["event"]),
        Filter.range("start_time", gte="2026-01-01T08:00:00+08:00"),
        Filter.range("end_time", lt=datetime(2026, 1, 2)),
        Filter.eq("generation_id", None),
    )
    where, params = PgVectorStore()._translate_filter(
        _backend_filter(filters, provider="pgvector"), index="event_vectors_wide"
    )
    assert '"entity_ids" ?|' in where and '"tags" ?|' in where
    assert '"event_id" = ANY(' in where and '"generation_id" IS NULL' in where
    assert "e'1" not in where and params["f1"] == ["e'1", "other"]
    assert params["f4"] == datetime(2026, 1, 1, tzinfo=UTC)
    assert params["f5"] == datetime(2026, 1, 2, tzinfo=UTC)


@pytest.mark.parametrize(
    "filters", [Filter.any(), Filter.one_of("entity_ids", []), Filter.all(Filter.any())]
)
def test_empty_membership_never_drops_the_filter(filters) -> None:
    where, params = ParadeDBStore()._translate_filter(
        _backend_filter(filters, provider="paradedb"), index="event_vectors_wide"
    )
    assert "FALSE" in where and not params


async def test_insert_batches_report_conflicts_without_overwriting_rows(monkeypatch) -> None:
    monkeypatch.setattr(pgvector_store, "_INSERT_BATCH_SIZE", 2)
    conn = MagicMock()
    first, last = MagicMock(), MagicMock()
    first.scalars.return_value = ["new"]
    last.scalars.return_value = ["last"]
    conn.execute = AsyncMock(side_effect=[first, last])
    rows = [("new", {"vector": [0.25, 0.5]}), ("existing", {}), ("last", {})]
    failed = await PgVectorStore._insert_declared(conn, "test", ["id", "vector"], rows)
    assert failed == ["existing"]
    initial, final = conn.execute.call_args_list
    assert "ON CONFLICT (id) DO NOTHING" in str(initial.args[0])
    assert json.loads(initial.args[1]["docs"])[0] == {"id": "new", "vector": [0.25, 0.5]}
    assert json.loads(final.args[1]["docs"]) == [{"id": "last"}]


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
    query = {"multi_match": {"query": "x", "fields": ["nope^3", "event_id", "title.keyword"]}}
    asyncio.run(store.search("event_vectors_wide", query, size=10))
    calls = conn.execute.call_args_list
    assert len(calls) == 1  # nope 被跳过,只剩 title
    sql = calls[0].args[0].text
    assert '"title"' in sql and '"nope"' not in sql


async def test_equal_weighted_scores_have_stable_page_boundaries() -> None:
    store, _ = _store_with_engine(
        ["id", "title", "content"],
        execute_results=[[{"id": "z", "_score": 1.0}], [{"id": "a", "_score": 3.0}]],
    )
    query = {"multi_match": {"query": "化学", "fields": ["title^3", "content"]}}
    assert await store.search("event_vectors_wide", query, size=1, from_=1) == [{"id": "z"}]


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


@pytest.mark.parametrize("provider", ["pgvector", "paradedb"])
def test_image_connection_failure_keeps_provider_without_credentials(provider) -> None:
    driver = pytest.importorskip("psycopg2")
    conn = PostgresConnectionConfig(user="test", database="test", password="private-value")
    images = PgImageStore(conn, provider=provider)
    with (
        patch.object(driver, "connect", side_effect=driver.OperationalError("private-value")),
        pytest.raises(DatabaseError) as caught,
    ):
        images.dimensions()
    assert caught.value.provider == provider and caught.value.retryable
    assert "private-value" not in str(caught.value)


def test_scoped_images_break_distance_ties_without_affecting_unfiltered_hnsw() -> None:
    conn = PostgresConnectionConfig(user="test", database="test", password="")
    images = PgImageStore(conn, provider="paradedb")
    with (
        patch.object(images, "_transaction") as transaction,
        patch("aimlab.sag.multimodal.postgres._dimension", return_value=2),
    ):
        cursor = transaction.return_value.__enter__.return_value
        images.nearest(ImageScope(publications_by_source={"src": ("rev",)}), [1.0, 0.0], 1)
        images.nearest(ImageScope(), [1.0, 0.0], 1)
        scoped, unfiltered = cursor.execute.call_args_list
        assert "ORDER BY (_distance + 0), asset_key" in scoped.args[0]
        assert "ORDER BY _distance LIMIT" in unfiltered.args[0]
