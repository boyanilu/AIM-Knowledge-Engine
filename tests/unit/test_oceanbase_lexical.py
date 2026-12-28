"""OceanBase native BM25 is gated by the actual tenant and full-text definitions."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from aimlab.sag.core.adapters import Capability, Filter, VectorQuery
from aimlab.sag.core.adapters.defaults import OceanBaseVectorStoreAdapter
from aimlab.sag.core.adapters.limited import LimitedVectorStore
from aimlab.sag.core.storage.lexical import split_lexical
from aimlab.sag.core.storage.oceanbase_lexical import OceanBaseFullText, ranked_matches
from aimlab.sag.core.storage.oceanbase_store import OceanBaseVectorStore
from aimlab.sag.exceptions import InvalidInputError, StorageSchemaMismatchError

_TABLES = {
    "entity_vectors": ("name", "normalized_name"),
    "event_vectors_wide": ("title", "summary", "content"),
    "source_chunks": ("heading", "content"),
}


def _connection(version: str, *, missing: str = "", wrong_parser: str = "", invisible: str = ""):
    conn = MagicMock()
    conn.scalar = AsyncMock(return_value=version)

    def execute(statement, params=None):
        command, table = statement.text.split("`")[:2]
        names = [name for name in _TABLES[table] if name != missing]
        result = MagicMock()
        if command == "SHOW CREATE TABLE ":
            definitions = []
            for name in names:
                mode = 3 if name == wrong_parser else 2
                definitions.append(
                    f"  FULLTEXT KEY `f_{name}` (`{name}`) WITH PARSER ngram PARSER_PROPERTIES=(ngram_token_size={mode})"
                )
            result.one.return_value = table, ",\n".join(definitions)
        else:
            assert command == "SHOW INDEX FROM "
            result.mappings.return_value = [
                {
                    "Index_type": "FULLTEXT",
                    "Visible": "NO" if name == invisible else "YES",
                    "Comment": "available",
                    "Column_name": name,
                    "Key_name": "f_" + name,
                }
                for name in names
            ]
        return result

    conn.execute = AsyncMock(side_effect=execute)
    return conn


@pytest.mark.parametrize("version", ["4.3.3.0", "4.3.5.0", "4.3.5", "unknown"])
async def test_old_tenants_keep_vector_search_without_ddl(version: str) -> None:
    conn = _connection(version)
    state = OceanBaseFullText()
    assert not await state.keys(conn, "entity_vectors")
    await state.validate(conn, "source_chunks")
    assert state.unavailable_reason == "oceanbase_requires_4.3.5.1"
    conn.execute.assert_not_awaited()


async def test_limited_store_waits_for_all_seven_indexes() -> None:
    conn = _connection("4.3.5.1")
    adapter = OceanBaseVectorStoreAdapter()
    limited = LimitedVectorStore(adapter, MagicMock())
    assert Capability.LEXICAL_SEARCH not in limited.capabilities
    raw = OceanBaseVectorStore()
    adapter._client = raw
    assert limited.lexical_unavailable_reason == "oceanbase_fts_not_validated"
    for table, fields in _TABLES.items():
        keys = await raw.fulltext.keys(conn, table)
        assert len(keys) == len(fields)
        for key, field in zip(keys, fields, strict=True):
            assert f"(`{field}`) WITH PARSER NGRAM PARSER_PROPERTIES=(ngram_token_size=2)" in key
        assert Capability.LEXICAL_SEARCH not in limited.capabilities
        await raw.fulltext.validate(conn, table)
    assert await raw.fulltext.keys(conn, "event_entity_vectors") == []
    assert limited.lexical_unavailable_reason is None
    assert Capability.LEXICAL_SEARCH in limited.capabilities
    conn.scalar.assert_awaited_once()
    await limited.close()
    assert Capability.LEXICAL_SEARCH not in limited.capabilities


@pytest.mark.parametrize("failure", ["missing", "wrong_parser", "invisible"])
async def test_incomplete_index_disables_lexical_and_reports_rebuild(failure: str) -> None:
    conn = _connection("4.3.5.6", **{failure: "summary"})
    raw = OceanBaseVectorStore()
    adapter = OceanBaseVectorStoreAdapter()
    adapter._client = raw
    raw._engine = MagicMock()
    raw._engine.return_value.connect.return_value.__aenter__.return_value = conn
    raw.schema_table_names = AsyncMock(return_value=frozenset(_TABLES))
    assert not await adapter.detect_lexical_support()
    assert adapter.lexical_unavailable_reason == "oceanbase_fts_incomplete"
    assert Capability.LEXICAL_SEARCH not in adapter.capabilities
    with pytest.raises(StorageSchemaMismatchError, match="重建"):
        await raw.fulltext.validate(conn, "event_vectors_wide")
    assert all(call.args[0].text.startswith("SHOW ") for call in conn.execute.call_args_list)


async def test_revalidation_drops_and_restores_capability_on_the_same_instance() -> None:
    state = OceanBaseFullText()
    for table in _TABLES:
        await state.validate(_connection("4.3.5.6"), table)
    assert state.unavailable_reason is None
    with pytest.raises(StorageSchemaMismatchError):
        await state.validate(_connection("4.3.5.6", missing="heading"), "source_chunks")
    assert state.unavailable_reason == "oceanbase_fts_incomplete"
    await state.validate(_connection("4.3.5.6"), "source_chunks")
    assert state.unavailable_reason is None


async def test_lexical_query_weights_all_matching_columns_before_source_bound_limit() -> None:
    raw = OceanBaseVectorStore()
    adapter = OceanBaseVectorStoreAdapter()
    adapter._client = raw
    for table in _TABLES:
        await raw.fulltext.validate(_connection("4.3.5.6"), table)
    raw._table_exists = AsyncMock(return_value=True)
    raw._scalar_columns = AsyncMock(return_value=["id", "title", "content"])
    raw._engine = MagicMock()
    conn = raw._engine.return_value.connect.return_value.__aenter__.return_value
    result = MagicMock()
    result.fetchall.return_value = [
        SimpleNamespace(_mapping={"id": "first", "content": "轴承", "_score": 3.25}),
        SimpleNamespace(_mapping={"id": "second", "title": "轴承", "_score": 1.5}),
    ]
    conn.execute = AsyncMock(return_value=result)
    request = VectorQuery(
        text="轴承 'ZX-150'",
        text_fields=("title^3", "summary^2", "content"),
        filters=Filter.eq("data_source_id", "scope"),
        limit=2,
    )
    hits = await adapter.query("event_vectors_wide", request)
    assert [(hit.id, hit.score) for hit in hits] == [("first", 3.25), ("second", 1.5)]
    sql, params = conn.execute.await_args.args
    assert "LIKE" not in sql.text and request.text not in sql.text and "scope" not in sql.text
    assert sql.text.count("UNION ALL") == 2
    assert sql.text.count("ORDER BY _score DESC, `id` ASC LIMIT 2") == 4
    assert "MAX(_score) AS _score" in sql.text
    assert sql.text.count("`data_source_id`") == 3
    for field in _TABLES["event_vectors_wide"]:
        assert f"MATCH(`{field}`) AGAINST (:needle IN NATURAL LANGUAGE MODE)" in sql.text
    assert params["needle"] == request.text and params["f1"] == "scope"
    assert [params[f"boost_{i}"] for i in range(3)] == [3.0, 2.0, 1.0]


@pytest.mark.parametrize("field", ["", "name", "title`", "data_source_id", "title^nan", "title^0"])
def test_lexical_rejects_non_indexed_field_instead_of_returning_every_row(field: str) -> None:
    request = split_lexical({"multi_match": {"query": "轴承", "fields": [field]}})
    assert request is not None
    with pytest.raises(InvalidInputError):
        ranked_matches("event_vectors_wide", *request, {}, projection="id", where="", limit=1)


@pytest.mark.parametrize(
    "query",
    [
        {"match": {}},
        {"bool": {"must": {"match": {"title": "x", "content": "y"}}}},
        {"multi_match": {"query": "x", "fields": ["title^abc"]}},
    ],
)
def test_sql_lexical_rejects_malformed_match_or_boost(query) -> None:
    with pytest.raises(InvalidInputError):
        split_lexical(query)


def test_each_matching_field_covers_the_requested_page_before_max_aggregation() -> None:
    sql = ranked_matches(
        "source_chunks",
        "轴承",
        [("heading", 2.0), ("content", 1.0)],
        {},
        projection="id",
        where="",
        limit=10,
        offset=20,
    )
    assert sql.count("LIMIT 30") == 2
    assert sql.count("LIMIT 10 OFFSET 20") == 1


def test_plain_ascii_terms_filter_unrelated_partial_bigrams_with_bound_parameters() -> None:
    params = {}
    sql = ranked_matches(
        "source_chunks",
        "Oil ZX-150",
        [("content", 1.0)],
        params,
        projection="id",
        where="",
        limit=1,
    )
    assert "REGEXP :words" in sql and "UNION ALL" not in sql
    assert "ZX-150" not in sql
    assert params["words"] == "(^|[^a-z0-9])(oil|zx-150)([^a-z0-9]|$)"
    for query in ("油泵 ZX-150", "a|b", "pump.*"):
        params = {}
        ranked_matches(
            "source_chunks", query, [("content", 1.0)], params, projection="id", where="", limit=1
        )
        assert "words" not in params
