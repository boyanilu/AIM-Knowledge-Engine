"""OceanBase 向量后端的 SQL 生成单测(纯函数,免真机)。

端到端(建表/写入/APPROXIMATE 检索)需真机 OceanBase V4.3.3+(含向量索引租户配置),
见 tests/integration。此处只验证 SQL 构建的正确性——这是无 OB 实例时的回归防线。
"""

from __future__ import annotations

from aimlab.sag.core.storage import oceanbase_store as ob
from aimlab.sag.core.storage.oceanbase_store import OceanBaseVectorStore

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


def test_add_column_and_vector_index_sql() -> None:
    assert (
        OceanBaseVectorStore._add_column_sql("entity_vectors", "vector", VEC)
        == "ALTER TABLE `entity_vectors` ADD COLUMN `vector` VECTOR(16)"
    )
    assert OceanBaseVectorStore._vector_index_sql("entity_vectors", "vector") == (
        "CREATE VECTOR INDEX `entity_vectors_vector_vidx` ON `entity_vectors`(`vector`) "
        "WITH (distance=cosine, type=hnsw)"
    )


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
    exact = store._knn_sql("entity_vectors", "vector", [1.0, 2.0], ["id", "name"], "", 5)
    assert "cosine_distance(`vector`, '[1.0,2.0]')" in exact
    # _score 归一到 ES 的 (1 + cos) / 2 尺度，而非裸余弦
    assert (
        "(1 - (LEAST(2, GREATEST(0, cosine_distance(`vector`, '[1.0,2.0]'))) / 2)) AS _score"
    ) in exact
    assert "ORDER BY cosine_distance(`vector`, '[1.0,2.0]') LIMIT 5" in exact
    assert "APPROXIMATE" not in exact
    # 有向量索引 → APPROXIMATE(ANN)
    store._approx_cols.add("entity_vectors.vector")
    approx = store._knn_sql("entity_vectors", "vector", [1.0, 2.0], ["id"], "", 5)
    assert "ORDER BY cosine_distance(`vector`, '[1.0,2.0]') APPROXIMATE LIMIT 5" in approx


def test_knn_sql_with_where() -> None:
    store = OceanBaseVectorStore()
    sql = store._knn_sql("t", "vector", [1.0], ["id"], "`data_source_id` = :f1", 3)
    assert "WHERE `data_source_id` = :f1" in sql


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
    assert "`data_source_id` IN (:f1, :f2)" in where
    assert "(`active` = 0 OR `active` IS NULL)" in where
    assert params["f1"] == "s1" and params["f2"] == "s2"


def test_translate_filter_id_alias_and_keyword() -> None:
    store = OceanBaseVectorStore()
    where, params = store._translate_filter({"term": {"_id": "x"}})
    assert where == "`id` = :f1" and params["f1"] == "x"
    # ES 的 name.keyword 子字段映射到扁平 schema 的基础列 name
    where2, _ = store._translate_filter({"term": {"name.keyword": "Alice"}})
    assert where2 == "`name` = :f1"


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


def test_extract_match_multi_and_nested() -> None:
    assert OceanBaseVectorStore._extract_match(
        {"multi_match": {"query": "python", "fields": ["heading^3", "content"]}}
    ) == ("heading", "python")
    assert OceanBaseVectorStore._extract_match(
        {"bool": {"must": [{"match": {"name": {"query": "Alice", "operator": "or"}}}]}}
    ) == ("name", "Alice")
    assert OceanBaseVectorStore._extract_match({"match": {"content": "hi"}}) == ("content", "hi")


def test_registry_and_capabilities() -> None:
    from aimlab.sag.core.adapters import Capability, defaults, registry

    store = registry.create_vector_store("oceanbase")
    assert isinstance(store, defaults.OceanBaseVectorStoreAdapter)
    caps = registry.capabilities("vector", "oceanbase")
    assert Capability.VECTOR_KNN in caps
    assert Capability.FILTERED_KNN in caps
    assert Capability.LEXICAL_SEARCH not in caps  # LIKE 降级,非真 BM25


def test_legacy_vector_client_getter_is_removed() -> None:
    """M6 完成后不得再暴露兼容向量客户端 getter。"""
    import aimlab.sag.core.storage as storage

    assert not hasattr(storage, "get_vector_client")
    assert not hasattr(storage, "get_es_client")
