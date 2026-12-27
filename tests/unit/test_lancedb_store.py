"""LanceDBStore 嵌入式向量后端单测(免真机:tmp 目录 + 合成向量,无网络)。

覆盖 repositories 实际调用的方法面:upsert 幂等、cosine kNN 排序 + 过滤、
真 BM25(multi_match 权重 / 嵌套 match)、软删除过滤、range/exists、FTS 写后新鲜度、
get/delete/update、缺表安全、以及一个 repository 级端到端。
"""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from aimlab.sag.core.storage.lancedb_store import LanceDBStore, _is_stale_snapshot_error

DIM = 16


def unit(axis: int) -> list[float]:
    """沿某坐标轴的单位向量(方向不同 → cosine 可区分)。"""
    v = [0.0] * DIM
    v[axis % DIM] = 1.0
    return v


def mixed(a: int, b: int, wa: float = 0.9, wb: float = 0.1) -> list[float]:
    v = [0.0] * DIM
    v[a % DIM] += wa
    v[b % DIM] += wb
    return v


@pytest.fixture
def store(tmp_path) -> LanceDBStore:
    return LanceDBStore(str(tmp_path / "lancedb"))


@pytest.mark.parametrize("dimensions", [1, 8])
async def test_short_declared_embeddings_survive_reopen(tmp_path, store, dimensions):
    vector = [1.0] * dimensions
    index = "entity_vectors"
    await store.create_declared_table(index, dimensions)
    await store.index_document(index, {"vector": vector}, "match")
    await store.close()

    reopened = LanceDBStore(str(tmp_path / "lancedb"))
    try:
        await reopened.validate_declared_table(index, dimensions)
        hits = await reopened.vector_search(index, "vector", vector)
        assert [hit["id"] for hit in hits] == ["match"]
        assert hits[0]["_score"] == pytest.approx(1.0)
    finally:
        await reopened.close()


@pytest.fixture
def vector_store(store: LanceDBStore):
    """Use the public VectorStore adapter at repository boundaries."""
    from aimlab.sag.config import LanceDBVectorConfig
    from aimlab.sag.core.adapters.defaults import LanceDBVectorStore

    adapter = LanceDBVectorStore(LanceDBVectorConfig(path="unused"))
    adapter._client = store
    return adapter


def _entities() -> list[dict]:
    return [
        {
            "id": "e1",
            "vector": unit(0),
            "name": "Alice Zhang",
            "type": "PERSON",
            "data_source_id": "s1",
            "created_time": "2024-01-01T00:00:00",
        },
        {
            "id": "e2",
            "vector": unit(1),
            "name": "Beijing University",
            "type": "ORG",
            "data_source_id": "s1",
            "created_time": "2024-01-02T00:00:00",
        },
        {
            "id": "e3",
            "vector": mixed(0, 2),
            "name": "Alice Wonderland",
            "type": "PERSON",
            "data_source_id": "s2",
            "created_time": "2024-01-03T00:00:00",
        },
    ]


async def test_bulk_index_upsert_is_idempotent(store: LanceDBStore) -> None:
    n = await store.bulk_index("entity_vectors", _entities())
    assert n == 3
    assert await store.count_documents("entity_vectors") == 3
    # 重复写入同 id → 不新增(merge_insert upsert)
    await store.bulk_index("entity_vectors", _entities())
    assert await store.count_documents("entity_vectors") == 3


async def test_filter_sort_happens_before_limit(store: LanceDBStore) -> None:
    """排序必须由后端在 LIMIT 前执行，不能只对已截断的 100 条做内存排序。"""
    documents = [
        {
            "id": f"c-{rank:03d}",
            "chunk_id": f"c-{rank:03d}",
            "source_id": "source-1",
            "rank": rank,
            "content": f"chunk {rank}",
            "content_vector": unit(0),
        }
        for rank in reversed(range(120))
    ]
    await store.bulk_index("source_chunks", documents)

    result = await store.search(
        "source_chunks",
        {"bool": {"filter": [{"term": {"source_id": "source-1"}}]}},
        size=100,
        sort=(("rank", "asc"),),
    )

    assert [row["rank"] for row in result] == list(range(100))


async def test_vector_search_orders_by_cosine_and_excludes_vector(store: LanceDBStore) -> None:
    await store.bulk_index("entity_vectors", _entities())
    hits = await store.vector_search("entity_vectors", "vector", unit(0), size=3)
    assert [h["id"] for h in hits][0] == "e1"  # 与 unit(0) 最近
    assert "vector" not in hits[0]  # 默认不返回向量列
    assert hits[0]["_score"] == pytest.approx(1.0, abs=1e-4)
    assert hits[0]["_score"] >= hits[1]["_score"]
    # _score 是 ES 的 (1 + cos) / 2 尺度：与 unit(0) 正交的 e2 → 0.5，而非裸余弦的 0.0。
    # 检索侧的 0.9 / 0.4 阈值按此标定，尺度错了会静默改变召回。
    assert hits[2]["id"] == "e2"
    assert hits[2]["_score"] == pytest.approx(0.5, abs=1e-4)


async def test_vector_search_include_vector(store: LanceDBStore) -> None:
    await store.bulk_index("entity_vectors", _entities())
    hits = await store.vector_search(
        "entity_vectors", "vector", unit(0), size=1, include_vector=True
    )
    assert len(hits[0]["vector"]) == DIM


async def test_filtered_knn_terms_combined(store: LanceDBStore) -> None:
    """combine terms + term 过滤;kNN 检索先过滤后取 topN。"""
    await store.bulk_index("entity_vectors", _entities())
    hits = await store.vector_search(
        "entity_vectors",
        "vector",
        unit(0),
        size=5,
        filter_query={
            "bool": {
                "filter": [
                    {"terms": {"data_source_id": ["s1"]}},
                    {"term": {"type": "PERSON"}},
                ]
            }
        },
    )
    ids = {h["id"] for h in hits}
    assert ids == {"e1"}  # e3(s2/PERSON) 被 source 排除,e2(ORG) 被 type 排除


async def test_search_nested_match_full_response(store: LanceDBStore) -> None:
    """entity_repository 风格:{"match": {"name": {"query": ..., "operator": "or"}}}。"""
    await store.bulk_index("entity_vectors", _entities())
    res = await store.search(
        "entity_vectors",
        {
            "bool": {
                "must": [{"match": {"name": {"query": "Alice", "operator": "or"}}}],
                "filter": [{"term": {"data_source_id": "s1"}}],
            }
        },
        size=5,
        return_full_response=True,
    )
    assert res["total"] == 1  # e1 命中;e3(Alice Wonderland)被 source 过滤
    assert res["hits"][0]["id"] == "e1"
    assert res["hits"][0]["score"] > 0


def _chunks() -> list[dict]:
    return [
        {
            "chunk_id": "c1",
            "heading_vector": unit(0),
            "content_vector": unit(0),
            "heading": "Python tutorial",
            "content": "learn python basics",
            "data_source_id": "s1",
            "rank": 1,
            "content_length": 18,
        },
        {
            "chunk_id": "c2",
            "heading_vector": unit(1),
            "content_vector": unit(1),
            "heading": "cooking guide",
            "content": "python snake care",
            "data_source_id": "s1",
            "rank": 2,
            "content_length": 17,
        },
    ]


async def test_multi_match_boost(store: LanceDBStore) -> None:
    """source_chunk_repository 风格:multi_match + 字段权重;heading 命中权重更高。"""
    await store.bulk_index("source_chunks", _chunks())
    res = await store.search(
        "source_chunks",
        {"multi_match": {"query": "python", "fields": ["heading^3", "content"]}},
        size=5,
        return_full_response=True,
    )
    ids = [h["id"] for h in res["hits"]]
    assert ids[0] == "c1"  # heading 含 python(权重×3)排在前
    assert set(ids) == {"c1", "c2"}
    assert (await store.get_document("source_chunks", "c1"))["content"] == "learn python basics"


async def test_fts_upgrades_legacy_index_once_and_keeps_scoped_words(store, tmp_path) -> None:
    from lancedb.index import FTS

    table = "source_chunks"
    await store.bulk_index(
        table,
        [
            {
                "id": key,
                "data_source_id": source,
                "content": text,
                "content_vector": unit(0),
            }
            for key, source, text in (
                ("a", "s1", "航空发动机的轴承温度超过设计限制时应当立即停机检查"),
                ("b", "s1", "工作压力 ZX-150传感器 monitors pressure"),
                ("c", "s1", "press the button"),
                ("d", "s2", "轴承"),
            )
        ],
    )
    tbl = await store._open_table(table)
    await tbl.create_index("content", config=FTS())
    before = await tbl.version()
    query = {
        "bool": {
            "must": [{"match": {"content": "轴承"}}],
            "filter": [{"term": {"data_source_id": "s1"}}],
        }
    }
    assert [r["id"] for r in await store.search(table, query, size=1)] == ["a"]
    upgraded = await tbl.version()
    assert upgraded > before
    await store.close()

    reopened = LanceDBStore(str(tmp_path / "lancedb"))
    try:
        for term in ("传感器", "ZX-150", "pressure"):
            hits = await reopened.search(table, {"match": {"content": term}})
            assert [r["id"] for r in hits] == ["b"]
        current = await reopened._open_table(table)
        assert await current.version() == upgraded
        assert await reopened.count_documents(table) == 4
        vector_hits = await reopened.vector_search(table, "content_vector", unit(0), size=4)
        assert {hit["id"] for hit in vector_hits} == {"a", "b", "c", "d"}
    finally:
        await reopened.close()


async def test_fts_failure_does_not_mark_the_column_ready(store, monkeypatch) -> None:
    await store.bulk_index("source_chunks", _chunks())
    tbl = await store._open_table("source_chunks")
    query = {"match": {"content": "python"}}
    with monkeypatch.context() as patch:
        patch.setattr(tbl, "create_index", AsyncMock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            await store.search("source_chunks", query)
    assert len(await store.search("source_chunks", query)) == 2


async def test_fts_freshness_after_write(store: LanceDBStore) -> None:
    """建 FTS 索引后再写入的新行也应可检索(写后 optimize/刷新)。"""
    await store.bulk_index("source_chunks", _chunks())
    first = await store.search("source_chunks", {"match": {"heading": "python"}}, size=5)
    assert {r["chunk_id"] for r in first} == {"c1"}
    await store.bulk_index(
        "source_chunks",
        [
            {
                "chunk_id": "c3",
                "heading_vector": unit(2),
                "content_vector": unit(2),
                "heading": "python advanced",
                "content": "decorators",
                "data_source_id": "s1",
                "rank": 3,
                "content_length": 10,
            }
        ],
    )
    second = await store.search("source_chunks", {"match": {"heading": "python"}}, size=5)
    assert {r["chunk_id"] for r in second} == {"c1", "c3"}


async def test_range_and_exists_filter(store: LanceDBStore) -> None:
    await store.bulk_index("source_chunks", _chunks())
    n = await store.count_documents(
        "source_chunks", {"bool": {"filter": [{"range": {"rank": {"gte": 2}}}]}}
    )
    assert n == 1  # 仅 c2(rank=2)
    n2 = await store.count_documents(
        "source_chunks", {"bool": {"filter": [{"exists": {"field": "heading"}}]}}
    )
    assert n2 == 2


async def test_must_not_filter(store: LanceDBStore) -> None:
    await store.bulk_index("entity_vectors", _entities())
    hits = await store.vector_search(
        "entity_vectors",
        "vector",
        unit(0),
        size=5,
        filter_query={"bool": {"must_not": [{"term": {"type": "ORG"}}]}},
    )
    assert "e2" not in {h["id"] for h in hits}  # ORG 被排除


async def test_get_delete_update_document(store: LanceDBStore) -> None:
    await store.bulk_index("entity_vectors", _entities())
    assert (await store.get_document("entity_vectors", "e1"))["name"] == "Alice Zhang"
    assert await store.delete_document("entity_vectors", "e2") is True
    assert await store.get_document("entity_vectors", "e2") is None
    assert await store.count_documents("entity_vectors") == 2
    assert await store.update_document("entity_vectors", "e1", {"name": "Alice UPDATED"}) is True
    assert (await store.get_document("entity_vectors", "e1"))["name"] == "Alice UPDATED"
    assert await store.delete_document("entity_vectors", "missing") is False


async def test_get_documents_batches_by_id(store: LanceDBStore) -> None:
    """批量取文档:单次 IN 扫描替代逐条全表扫,语义与 get_document 保持一致。"""
    await store.bulk_index("entity_vectors", _entities())

    rows = await store.get_documents("entity_vectors", ["e1", "e3"])
    assert {row["id"] for row in rows} == {"e1", "e3"}
    # 投影与 get_document 一致:剔除向量列
    assert "vector" not in rows[0]
    # 缺失 id 静默跳过,不报错也不占位
    assert {r["id"] for r in await store.get_documents("entity_vectors", ["e1", "nope"])} == {"e1"}
    assert await store.get_documents("entity_vectors", []) == []
    assert await store.get_documents("nope", ["e1"]) == []


async def test_vector_store_get_many_preserves_request_order(store: LanceDBStore, vector_store):
    """适配器走批量路径后,仍须按请求顺序返回并跳过缺失 id。"""
    await store.bulk_index("entity_vectors", _entities())

    records = await vector_store.get_many("entity_vectors", ["e3", "missing", "e1"])
    assert [record.id for record in records] == ["e3", "e1"]
    assert records[0].payload["name"] == "Alice Wonderland"


async def test_missing_index_is_safe(store: LanceDBStore) -> None:
    assert await store.vector_search("nope", "vector", unit(0)) == []
    assert await store.search("nope", {"match": {"x": "y"}}) == []
    assert await store.count_documents("nope") == 0
    assert await store.get_document("nope", "x") is None
    assert await store.index_exists("nope") is False


async def test_ping_and_index_lifecycle(store: LanceDBStore) -> None:
    assert await store.ping() is True
    await store.bulk_index("entity_vectors", _entities())
    assert await store.index_exists("entity_vectors") is True
    assert await store.delete_index("entity_vectors") is True
    assert await store.index_exists("entity_vectors") is False
    await store.close()


async def test_cached_table_is_checked_out_to_latest_version(store: LanceDBStore) -> None:
    """跨进程写入后，复用表对象前必须主动跟进最新版本。"""

    table = AsyncMock()
    store._tables["entity_vectors"] = table

    assert await store._open_table("entity_vectors") is table
    table.checkout_latest.assert_awaited_once_with()


def test_stale_snapshot_error_is_narrowly_classified() -> None:
    assert _is_stale_snapshot_error(
        RuntimeError("lance error: Not found: /data/event_vectors_wide.lance/data/old.lance")
    )
    assert _is_stale_snapshot_error(
        RuntimeError("Object at location /data/source_chunks.lance/data/old.lance is missing")
    )
    assert not _is_stale_snapshot_error(RuntimeError("connection timed out"))


async def test_optimize_keeps_lancedb_reader_retention_window(
    store: LanceDBStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不得再用 cleanup_older_than=0 删除其它进程仍在读取的片段。"""

    table = AsyncMock()
    monkeypatch.setattr(store, "_open_table", AsyncMock(return_value=table))
    monkeypatch.setattr(store, "_build_indices", AsyncMock(return_value=True))

    assert await store.optimize("entity_vectors") is True
    table.optimize.assert_awaited_once_with(cleanup_older_than=timedelta(days=7))


async def test_optimize_builds_scalar_indices_and_is_idempotent(store: LanceDBStore) -> None:
    """optimize() 必须压实并建标量索引;小表不建向量索引(样本不足)。"""
    await store.bulk_index("entity_vectors", _entities())

    assert await store.optimize("entity_vectors") is True
    tbl = await store._open_table("entity_vectors")
    cols = await store._existing_index_columns(tbl)
    # keyword_fields 应全部建上 BTree,消除 where / get_document 全表扫
    assert {"entity_id", "data_source_id", "source_config_id", "type"} <= cols
    # 行数 < _MIN_ROWS_FOR_VECTOR_INDEX 时保持 brute-force
    assert "vector" not in cols

    # 幂等:重复调用不报错,结果不变
    assert await store.optimize("entity_vectors") is True
    assert await store._existing_index_columns(tbl) == cols
    # 建索引后检索语义不变
    hits = await store.vector_search("entity_vectors", "vector", unit(0), size=5)
    assert hits and hits[0]["id"] == "e1"


async def test_vector_index_preserves_exact_scores(store: LanceDBStore) -> None:
    """向量索引必须用 IVF_FLAT 而非 IVF_PQ:PQ 量化失真会改变 0.9/0.4 阈值下的召回。"""
    import inspect

    src = inspect.getsource(LanceDBStore._build_indices)
    assert "IvfFlat" in src, "向量索引应使用 IvfFlat 以保留精确距离"
    assert "IvfPq" not in src, "IvfPq 会失真分数(实测 recall@20 0.76、top1 1.0→0.90),不得使用"


async def test_repository_methods_use_neutral_vector_store(
    store: LanceDBStore, vector_store
) -> None:
    """曾硬编码 ES ["hits"]["hits"] 的仓库方法,现应在非 ES store 上正常返回(不再 TypeError)。"""
    from aimlab.sag.core.storage.repositories.entity_repository import EntityVectorRepository
    from aimlab.sag.core.storage.repositories.source_chunk_repository import SourceChunkRepository

    await store.bulk_index("entity_vectors", _entities())
    await store.bulk_index("source_chunks", _chunks())

    ent_repo = EntityVectorRepository(vector_store)
    chunk_repo = SourceChunkRepository(vector_store)

    # entity.search_by_name(match)、get_by_source —— 返回 list,不崩
    by_name = await ent_repo.search_by_name("Alice", data_source_id="s1")
    assert isinstance(by_name, list)
    by_src = await ent_repo.get_by_source("s1")
    assert isinstance(by_src, list) and by_src

    # source_chunk.get_by_source、search_by_text
    chunks = await chunk_repo.get_by_source("s1")
    assert isinstance(chunks, list)
    text_hits = await chunk_repo.search_by_text("python", data_source_id="s1")
    assert isinstance(text_hits, list)


async def test_base_bulk_index_delegates_to_store(vector_store) -> None:
    """BaseRepository.bulk_index 应委托 VectorStore.upsert。"""
    from aimlab.sag.core.storage.repositories.entity_repository import EntityVectorRepository

    repo = EntityVectorRepository(vector_store)
    stats = await repo.bulk_index("entity_vectors", _entities())
    assert stats == {"success": 3, "failed": 0}


async def test_entity_repository_bm25_end_to_end(store: LanceDBStore, vector_store) -> None:
    """Repository 通过中立 VectorStore 跑 LanceDB BM25 实体召回。"""
    from aimlab.sag.core.storage.repositories.entity_repository import EntityVectorRepository

    await store.bulk_index("entity_vectors", _entities())
    repo = EntityVectorRepository(vector_store)
    results = await repo.search_by_query_bm25("Alice", data_source_ids=["s1"], size=10)
    ids = {r.get("entity_id") or r.get("id") for r in results}
    assert "e1" in ids  # s1 的 Alice 命中;s2 的 e3 被 source 过滤


async def test_get_many_roundtrips_named_vectors_without_changing_scalar_reads(store, vector_store):
    from aimlab.sag.core.adapters.models import VectorRecord

    heading = [0.123456789] + [0.0] * (DIM - 1)
    content = [0.0, 0.987654321] + [0.0] * (DIM - 2)
    result = await vector_store.upsert(
        "source_chunks",
        [
            VectorRecord(
                id="c1",
                payload={
                    "chunk_id": "c1",
                    "heading": "Title",
                    "content": "Text",
                    "data_source_id": "s1",
                },
                vectors={"heading_vector": heading, "content_vector": content},
            )
        ],
    )
    assert result.succeeded_ids == ("c1",)
    records = await vector_store.get_many("source_chunks", ["missing", "c1"])
    assert [record.id for record in records] == ["c1"]
    assert records[0].vectors["heading_vector"] == pytest.approx(heading)
    assert records[0].vectors["content_vector"] == pytest.approx(content)
    assert records[0].payload["heading"] == "Title"
    scalar = await store.get_document("source_chunks", "c1")
    assert "heading_vector" not in scalar and "content_vector" not in scalar
    batch_scalar = await store.get_documents("source_chunks", ["c1"])
    assert "heading_vector" not in batch_scalar[0] and "content_vector" not in batch_scalar[0]
