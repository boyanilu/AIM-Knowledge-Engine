"""OceanBase 向量后端的 SQL 生成单测(纯函数,免真机)。

端到端(建表/写入/APPROXIMATE 检索)需真机 OceanBase V4.3.3+(含向量索引租户配置),
见 tests/integration。此处只验证 SQL 构建的正确性——这是无 OB 实例时的回归防线。
"""

from __future__ import annotations

import json
from array import array

import pytest

from aimlab.sag.core.storage import oceanbase_store as ob
from aimlab.sag.core.storage.oceanbase_projection import needs_split
from aimlab.sag.core.storage.oceanbase_store import OceanBaseVectorStore
from aimlab.sag.exceptions import InvalidInputError, StorageSchemaMismatchError

VEC = [0.1 * i for i in range(16)]  # 长度 16 > 8 → 判定为向量


def test_helpers_types_and_literal() -> None:
    assert ob._is_vector(VEC) is True
    assert ob._is_vector([1, 2, 3]) is False  # 太短
    assert ob._is_vector([True] * 16) is False  # bool 不算数值向量
    assert ob._col_type(VEC) == "VECTOR(16)"
    assert ob._col_type(True) == "tinyint(1)"
    assert ob._col_type(3) == "bigint"
    assert ob._col_type(1.5) == "double"
    assert ob._col_type("x") == "longtext"
    assert ob._col_type({"a": 1}) == "json"
    assert ob._vec_literal([1, 2]) == "[1.0,2.0]"
    assert ob._ident("name.keyword") == "name_keyword"
    assert ob._doc_id({"chunk_id": "c1"}) == "c1"


def test_vector_json_preserves_float_values_and_rejects_nonfinite() -> None:
    values = [-0.0, 1.0, 1.0000001192092896, -1.25e-30, 1.0e30]
    assert json.loads(ob._vec_literal(tuple(values))) == values
    for invalid in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(InvalidInputError, match="finite"):
            ob._vec_literal([1.0, invalid])


def test_vector_ddl_uses_declared_width_and_table_local_index_names() -> None:
    from aimlab.sag.core.storage.index_schemas import INDEX_SCHEMAS

    assert ob._col_type([1, 2, 3], declared=True) == "VECTOR(3)"
    for table, schema in INDEX_SCHEMAS.items():
        names = set()
        for column in schema.vector_fields:
            sql = OceanBaseVectorStore._vector_index_sql(table, column)
            name = sql.split("`")[1]
            assert name not in names and len(name) <= 25
            assert f"ON `{table}`(`{column}`) WITH (distance=cosine, type=hnsw)" in sql
            names.add(name)


@pytest.fixture
def existing_chunk_store(monkeypatch):
    from contextlib import asynccontextmanager

    from aimlab.sag.core.storage.index_schemas import declared_schema_document

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def mappings(self):
            return self

        def all(self):
            return self.rows

        def fetchall(self):
            return self.rows

    class DB:
        @asynccontextmanager
        async def connect(self):
            yield self

        async def scalar(self, sql):
            assert str(sql) == "SELECT OB_VERSION()"
            return "4.3.3.0"

        async def execute(self, sql, params=None):
            if str(sql).startswith("SHOW INDEX"):
                return Result(
                    [
                        {
                            "Index_type": "VECTOR",
                            "Column_name": "content_vector",
                            "Comment": "available",
                            "Visible": "YES",
                        },
                        {
                            "Index_type": "VECTOR",
                            "Column_name": "heading_vector",
                            "Comment": "unavailable",
                        },
                        {
                            "Index_type": "VECTOR",
                            "Column_name": "heading_vector",
                            "Comment": "available",
                            "Visible": "NO",
                        },
                        {"Index_type": "BTREE", "Column_name": "id", "Comment": "available"},
                    ]
                )
            assert params["table"] == "source_chunks"
            rows = [("id", "varchar(255)", "PRI")]
            for name, value in declared_schema_document("source_chunks", 16).items():
                kind = ob._col_type(value)
                rows.append((name, "bigint(20)" if kind == "bigint" else kind, ""))
            return Result(rows)

    async def exists(table):
        return True

    def make_store(dimensions=None):
        store = OceanBaseVectorStore(embedding_dimensions=dimensions)
        monkeypatch.setattr(store, "_table_exists", exists)
        monkeypatch.setattr(store, "_engine", DB)
        return store

    return make_store


async def test_existing_vector_indexes_are_discovered_by_column(existing_chunk_store) -> None:
    store = existing_chunk_store()
    store._approx_cols = {"source_chunks.heading_vector", "entity_vectors.vector"}
    await store.validate_declared_table("source_chunks", 16)
    assert store._approx_cols == {"source_chunks.content_vector", "entity_vectors.vector"}


async def test_projection_reuses_validated_columns_until_drop(existing_chunk_store, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    store = existing_chunk_store()
    await store.validate_declared_table("source_chunks", 16)
    engine = MagicMock()
    engine.begin.return_value.__aenter__.return_value = AsyncMock()
    monkeypatch.setattr(store, "_engine", lambda: engine)
    assert "content_vector" in await store._scalar_columns("source_chunks", True)
    assert "content_vector" not in await store._scalar_columns("source_chunks", False)
    engine.connect.assert_not_called()
    await store.delete_index("source_chunks")
    assert "source_chunks" not in store._columns


async def test_physical_inspection_does_not_authorize_wrong_width(existing_chunk_store) -> None:
    store = existing_chunk_store(dimensions=4)
    assert await store.validate_declared_table("source_chunks") == 16
    with pytest.raises(StorageSchemaMismatchError):
        await store.index_document("source_chunks", {"heading_vector": None}, "keep")


async def test_vector_projection_checks_exact_ids_without_returning_hidden_id() -> None:
    from unittest.mock import AsyncMock, MagicMock

    store = OceanBaseVectorStore()
    store._table_exists = AsyncMock(return_value=True)
    store._split_widths["source_chunks"] = None
    store._engine = MagicMock()
    conn = store._engine.return_value.connect.return_value.__aenter__.return_value
    result = MagicMock()
    result.mappings.return_value.all.return_value = [
        {"id": "A", "content_vector": "[1,2]"},
        {"id": "b", "content_vector": "[3,4]"},
    ]
    conn.execute = AsyncMock(return_value=result)
    rows = await store.get_documents(
        "source_chunks", ["A", "B"], fields=["content_vector"], include_vector=True
    )
    assert conn.execute.await_args.args[0].text.startswith("SELECT `id`, ")
    assert rows == [{"content_vector": [1, 2]}]


def test_projection_preserves_vector_precision_and_decodes_json() -> None:
    projected = ob._select_columns("source_chunks", ["id", "content_vector", "references"])
    assert (
        projected
        == "`id`, ARRAY_MAP(x -> CAST(x AS DOUBLE), `content_vector`) AS `content_vector`, `references`"
    )
    data = {"content_vector": "[0.3123456835746765]", "references": '["a"]', "content": "[0]"}
    assert ob._decode_row("source_chunks", data) == {
        "content_vector": [0.3123456835746765],
        "references": ["a"],
        "content": "[0]",
    }


def test_legacy_projection_restores_float32_and_nullable_columns() -> None:
    # Two columns returned by OceanBase 4.3.3.1 for the vector below. Reading
    # VECTOR directly instead would round the first component to 0.312346.
    row = {
        "id": "example",
        "content_vector": b"[0.0000762641,-0.00011152,0,0.000000000000301426]",
        "__low_content_vector": b"[-0.0000322461,-0.00000190735,0,-0.0000000000000712763]",
        "heading_vector": None,
        "__low_heading_vector": None,
    }
    assert ob._decode_row("source_chunks", row) == {
        "id": "example",
        "content_vector": array("f", [0.3123456789, -0.4567890123, 0, 1.2345678e-9]).tolist(),
        "heading_vector": None,
    }
    with pytest.raises(StorageSchemaMismatchError):
        ob._decode_row("source_chunks", {"content_vector": "[1]", "__low_content_vector": None})


def test_legacy_sql_keeps_distance_and_binds_vectors_on_update() -> None:
    assert needs_split("4.3.3.1")
    assert needs_split("4.3.5.0")
    assert not needs_split("4.3.5.1")
    assert not needs_split("4.3.5.6")
    projected = ob._select_columns("source_chunks", ["id", "content_vector"], 2560)
    assert "ARRAY_MAP" not in projected and "REPEAT" not in projected
    assert "AS `__low_content_vector`" in projected
    assert "heading_vector" not in projected
    sql = OceanBaseVectorStore._upsert_sql(
        "entity_vectors", ["id", "name", "vector"], [":id", ":name", ":vector"], rebind=("vector",)
    )
    assert sql.endswith("ON DUPLICATE KEY UPDATE `name` = VALUES(`name`), `vector` = :vector")
    knn = OceanBaseVectorStore()._knn_sql("entity_vectors", "vector", ["id", "vector"], "", 1, 2)
    assert "AS `__low_vector`" in knn
    assert knn.endswith("ORDER BY cosine_distance(`vector`, :query_vector) LIMIT 1")


def test_upsert_sql_mysql_on_duplicate_key() -> None:
    sql = OceanBaseVectorStore._upsert_sql(
        "entity_vectors", ["id", "name", "vector"], [":id", ":name", ":vector"]
    )
    assert sql == (
        "INSERT INTO `entity_vectors` (`id`, `name`, `vector`) VALUES (:id, :name, :vector) "
        "ON DUPLICATE KEY UPDATE `name` = VALUES(`name`), `vector` = VALUES(`vector`)"
    )
    # 仅 id 时退化为幂等 no-op upsert
    only_id = OceanBaseVectorStore._upsert_sql("t", ["id"], [":id"])
    assert "ON DUPLICATE KEY UPDATE `id` = VALUES(`id`)" in only_id


def test_knn_sql_exact_and_approximate() -> None:
    store = OceanBaseVectorStore()
    # 无索引 → 精确(无 APPROXIMATE 关键字)
    exact = store._knn_sql("entity_vectors", "vector", ["id", "name"], "", 5)
    assert "cosine_distance(`vector`, :query_vector)" in exact
    # _score 归一到 ES 的 (1 + cos) / 2 尺度，而非裸余弦
    assert (
        "(1 - (LEAST(2, GREATEST(0, cosine_distance(`vector`, :query_vector))) / 2)) AS _score"
    ) in exact
    assert "ORDER BY cosine_distance(`vector`, :query_vector) LIMIT 5" in exact
    assert "APPROXIMATE" not in exact
    # 有向量索引 → APPROXIMATE(ANN)
    store._approx_cols.add("entity_vectors.vector")
    approx = store._knn_sql("entity_vectors", "vector", ["id"], "", 5)
    assert "ORDER BY cosine_distance(`vector`, :query_vector) APPROXIMATE LIMIT 5" in approx


def test_exact_mode_ignores_an_existing_hnsw_index() -> None:
    store = OceanBaseVectorStore(use_hnsw=False)
    store._approx_cols.add("entity_vectors.vector")
    sql = store._knn_sql("entity_vectors", "vector", ["id"], "", 5)
    assert "APPROXIMATE" not in sql
    assert "cosine_distance" in sql


@pytest.mark.parametrize("legacy", [False, True])
async def test_writes_keep_order_and_explicit_vector_nulls(monkeypatch, legacy):
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock, Mock

    conn = AsyncMock()

    @asynccontextmanager
    async def begin():
        yield conn

    store = OceanBaseVectorStore(embedding_dimensions=len(VEC))
    monkeypatch.setattr(store, "_engine", lambda: Mock(begin=begin))
    monkeypatch.setattr(store, "_ensure_table", AsyncMock())
    monkeypatch.setattr(store, "_split_width", AsyncMock(return_value=16 if legacy else None))
    records = [(str(i), {"content_vector": VEC}) for i in range(33)]
    records += [("0", {"content": "changed"}), ("0", {"content_vector": None})]
    await store._write("source_chunks", records)
    batches = [call.args[1] for call in conn.execute.await_args_list]
    if legacy:
        assert all(isinstance(row, dict) for row in batches)
        rows = batches
    else:
        assert [len(batch) for batch in batches] == [32, 1, 1, 1]
        rows = [row for batch in batches for row in batch]
    assert [row["id"] for row in rows] == [key for key, _ in records]
    assert "content_vector" not in rows[-2]
    assert rows[-1]["content_vector"] is None


async def test_knn_binds_each_query_vector_separately() -> None:
    from unittest.mock import AsyncMock, MagicMock, Mock

    runtime = MagicMock()
    conn = runtime.engine.return_value.connect.return_value.__aenter__.return_value
    conn.execute = AsyncMock(return_value=Mock())
    conn.execute.return_value.fetchall.return_value = []
    store = OceanBaseVectorStore(runtime=runtime)
    store._ready_tables.add("entity_vectors")
    store._columns["entity_vectors"] = (("id", "varchar"), ("vector", "vector"))
    for vec in ([1.0, 2.0], [3.0, 4.0]):
        await store.vector_search(
            "entity_vectors", "vector", vec, filter_query={"term": {"data_source_id": "a"}}
        )
    first, second = (call.args for call in conn.execute.await_args_list)
    assert str(first[0]) == str(second[0])
    assert str(first[0]).count(":query_vector") == 2
    assert first[1] == {"f1": "a", "query_vector": "[1.0,2.0]"}
    assert second[1] == {"f1": "a", "query_vector": "[3.0,4.0]"}


def test_knn_sql_with_where() -> None:
    store = OceanBaseVectorStore()
    store._approx_cols.add("t.vector")
    sql = store._knn_sql("t", "vector", ["id"], "`data_source_id` = :f1", 3)
    assert "WHERE `data_source_id` = :f1 AND `vector` IS NOT NULL" in sql
    assert "APPROXIMATE" not in sql


def test_translate_filter_term_terms_bool() -> None:
    store = OceanBaseVectorStore()
    where, params = store._translate_filter(
        {
            "bool": {
                "filter": [
                    {"terms": {"data_source_id": ["s1", "s2"]}},
                    {"term": {"active": False}},
                ]
            }
        }
    )
    assert "BINARY `data_source_id` IN (:f1, :f2)" in where
    assert "(`active` = 0 OR `active` IS NULL)" in where
    assert params["f1"] == "s1" and params["f2"] == "s2"


def test_translate_filter_id_alias_and_keyword() -> None:
    store = OceanBaseVectorStore()
    where, params = store._translate_filter({"term": {"_id": "x"}})
    assert where == "BINARY `id` = :f1" and params["f1"] == "x"
    # ES 的 name.keyword 子字段映射到扁平 schema 的基础列 name
    where2, _ = store._translate_filter({"term": {"name.keyword": "Alice"}})
    assert where2 == "`name` = :f1"


def test_graph_filter_keeps_binary_identity_and_an_indexable_predicate():
    store = OceanBaseVectorStore()
    values = ["node", "NODE "]
    where, params = store._translate_filter({"terms": {"entity_id": values}})
    assert params == {"f1": "node", "f2": "NODE "}
    assert where == "(`entity_id` IN (:f1, :f2) AND BINARY `entity_id` IN (:f1, :f2))"
    where, _ = store._translate_filter({"term": {"event_id": "event"}})
    assert where == "(`event_id` = :f1 AND BINARY `event_id` = :f1)"
    excluded, _ = store._translate_filter(
        {"bool": {"must_not": [{"terms": {"entity_id": values}}]}}
    )
    assert excluded == "(BINARY `entity_id` NOT IN (:f1, :f2))"


def test_translate_filter_range_exists_mustnot_should() -> None:
    store = OceanBaseVectorStore()
    where, params = store._translate_filter({"bool": {"filter": [{"range": {"rank": {"gte": 2}}}]}})
    assert "`rank` >= :f1" in where and params["f1"] == 2
    where2, _ = store._translate_filter({"exists": {"field": "heading"}})
    assert where2 == "`heading` IS NOT NULL"
    where3, _ = store._translate_filter({"bool": {"must_not": [{"term": {"type": "ORG"}}]}})
    assert "NOT (`type` = :f1)" in where3
    where4, _ = store._translate_filter(
        {"bool": {"should": [{"term": {"a": 1}}, {"term": {"b": 2}}], "minimum_should_match": 1}}
    )
    assert "(`a` = :f1) OR (`b` = :f2)" in where4


def test_registry_and_capabilities() -> None:
    from aimlab.sag.core.adapters import Capability, defaults, registry

    store = registry.create_vector_store("oceanbase")
    assert isinstance(store, defaults.OceanBaseVectorStoreAdapter)
    caps = registry.capabilities("vector", "oceanbase")
    assert Capability.VECTOR_KNN in caps
    assert Capability.FILTERED_KNN in caps
    assert Capability.LEXICAL_SEARCH not in caps  # 静态构造时尚未校验服务版本和全文索引


def test_legacy_vector_client_getter_is_removed() -> None:
    """M6 完成后不得再暴露兼容向量客户端 getter。"""
    import aimlab.sag.core.storage as storage

    assert not hasattr(storage, "get_vector_client")
    assert not hasattr(storage, "get_es_client")
