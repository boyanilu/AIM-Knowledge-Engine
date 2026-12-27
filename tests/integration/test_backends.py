"""真机多后端端到端:同一条 ingest → extract → search 管线,跑遍所有可达的存储后端。

覆盖:零基础设施(SQLite+LanceDB,始终跑)、MySQL/PostgreSQL/OceanBase + Elasticsearch、
单库 PostgreSQL(pgvector)、单库 OceanBase(SQL+向量)。后端连不上则该用例 skip。连接默认值对齐仓库根 docker-compose.yml,
一般 ``make up`` 后无需额外配置(可用 DB_*/PG_*/OB_*/ES_HOSTS 覆盖)。

需要真机 LLM/Embedding(见 conftest.py)。首次创建服务端向量表时，将
EMBEDDING_SCHEMA_DIMENSIONS 设置为模型实际输出的向量维度。
"""

from __future__ import annotations

import os
import socket
from urllib.parse import urlsplit

import pytest

from aimlab.sag import DataEngine
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EngineConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    PgVectorConfig,
    PostgresConnectionConfig,
    RelationalConfig,
)
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope

pytestmark = pytest.mark.integration


def reachable(host: str, port: int, timeout: float = 2.0) -> bool:
    """TCP 探活:能连上返回 True,用于按后端可达性 skip。"""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


_SAMPLE_DOC = """# Acme Corp

Acme Corp was founded by Jane Smith in 2010 in San Francisco.
In 2015, Acme acquired Globex to enter the cloud computing market.
Jane Smith is currently the CEO of Acme.
"""


def _es_hostport() -> tuple[str, int]:
    hosts = os.getenv("ES_HOSTS", "http://localhost:9200").split(",")[0].strip()
    u = urlsplit(hosts)
    return u.hostname or "localhost", u.port or 9200


def _mysql_es(llm, emb) -> EngineConfig:
    return EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(
            provider="mysql",
            host=os.getenv("DB_HOST", "localhost"),
            port=int(os.getenv("DB_PORT", "3306")),
            user=os.getenv("DB_USER", "sag2"),
            password=os.getenv("DB_PASSWORD", "sag2"),
            database=os.getenv("DB_NAME", "sag2"),
        ),
        vector=ElasticsearchVectorConfig(
            hosts=[os.getenv("ES_HOSTS", "http://localhost:9200").split(",")[0]]
        ),
        llm=llm,
        embedding=emb,
    )


def _postgres(llm, emb) -> EngineConfig:
    return EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(
            provider="postgres",
            host=os.getenv("PG_HOST", "localhost"),
            port=int(os.getenv("PG_PORT", "5432")),
            user=os.getenv("PG_USER", "sag2"),
            password=os.getenv("PG_PASSWORD", "sag2"),
            database=os.getenv("PG_NAME", "sag2"),
        ),
        vector=PgVectorConfig(
            connection=PostgresConnectionConfig(
                host=os.getenv("PG_HOST", "localhost"),
                port=int(os.getenv("PG_PORT", "5432")),
                user=os.getenv("PG_USER", "sag2"),
                password=os.getenv("PG_PASSWORD", "sag2"),
                database=os.getenv("PG_NAME", "sag2"),
            )
        ),
        llm=llm,
        embedding=emb,
    )


def _postgres_es(llm, emb) -> EngineConfig:
    config = _postgres(llm, emb)
    return config.model_copy(
        update={
            "vector": ElasticsearchVectorConfig(
                hosts=[os.getenv("ES_HOSTS", "http://localhost:9200").split(",")[0]]
            )
        }
    )


def _oceanbase(llm, emb) -> EngineConfig:
    return EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(
            provider="oceanbase",
            host=os.getenv("OB_HOST", "localhost"),
            port=int(os.getenv("OB_PORT", "2881")),
            user=os.getenv("OB_USER", "root"),
            password=os.getenv("OB_PASSWORD", ""),
            database=os.getenv("OB_DATABASE", "sag2"),
        ),
        vector=OceanBaseVectorConfig(
            connection=OceanBaseConnectionConfig(
                host=os.getenv("OB_HOST", "localhost"),
                port=int(os.getenv("OB_PORT", "2881")),
                user=os.getenv("OB_USER", "root"),
                password=os.getenv("OB_PASSWORD", ""),
                database=os.getenv("OB_DATABASE", "sag2"),
            )
        ),
        llm=llm,
        embedding=emb,
    )


def _oceanbase_es(llm, emb) -> EngineConfig:
    config = _oceanbase(llm, emb)
    return config.model_copy(
        update={
            "vector": ElasticsearchVectorConfig(
                hosts=[os.getenv("ES_HOSTS", "http://localhost:9200").split(",")[0]]
            )
        }
    )


# (id, config builder, [(host, port) 全部需可达], 是否支持真 BM25)
_BACKENDS = [
    ("zero_infra", None, [], True),
    ("mysql_es", _mysql_es, [("DB_HOST", 3306, "DB_PORT"), ("ES", 0, "ES")], True),
    (
        "postgres_es",
        _postgres_es,
        [("PG_HOST", 5432, "PG_PORT"), ("ES", 0, "ES")],
        True,
    ),
    (
        "oceanbase_es",
        _oceanbase_es,
        [("OB_HOST", 2881, "OB_PORT"), ("ES", 0, "ES")],
        True,
    ),
    ("postgres_pgvector", _postgres, [("PG_HOST", 5432, "PG_PORT")], False),
    ("oceanbase", _oceanbase, [("OB_HOST", 2881, "OB_PORT")], None),
]


def _all_reachable(pings: list[tuple[str, int, str]]) -> bool:
    for host_var, default_port, port_var in pings:
        if host_var == "ES":
            host, port = _es_hostport()
        else:
            host = os.getenv(host_var, "localhost")
            port = int(os.getenv(port_var, str(default_port)))
        if not reachable(host, port):
            return False
    return True


@pytest.mark.parametrize(
    "backend_id,builder,pings,has_bm25", _BACKENDS, ids=[b[0] for b in _BACKENDS]
)
async def test_pipeline_on_backend(
    backend_id, builder, pings, has_bm25, llm_config, embedding_config, tmp_path
) -> None:
    """建表 → 灌文档 → 抽取事件/实体 → 多策略检索,断言真实结果。"""
    if pings and not _all_reachable(pings):
        pytest.skip(f"后端 {backend_id} 不可达(未起服务?)")

    if builder is None:  # zero-infra:落到临时目录,不污染仓库
        config = EngineConfig(
            storage_mode="normal",
            data_dir=str(tmp_path / "zdata"),
            llm=llm_config,
            embedding=embedding_config,
        )
    else:
        config = builder(llm_config, embedding_config)

    doc = tmp_path / "acme.md"
    doc.write_text(_SAMPLE_DOC, encoding="utf-8")

    engine = DataEngine(config)
    if config.relational and config.relational.provider != "sqlite":
        # 服务端 start() 只做校验；首次建库必须在启动前显式执行。
        await engine.init_schema()

    async with engine:
        ing = await engine.ingest(str(doc))
        assert ing.chunk_count > 0 and ing.chunk_ids and ing.data_source_id

        ext = await engine.extract(ing)
        assert ext.event_count > 0, f"{backend_id}: 应抽取出事件"
        assert ext.data_source_id == ing.data_source_id

        if has_bm25 is None:
            from sqlalchemy import text

            from aimlab.sag.core.adapters import Capability, Filter, VectorQuery
            from aimlab.sag.core.storage.oceanbase_lexical import _supports_fulltext

            async with engine.resources.relational.engine().connect() as conn:
                has_bm25 = _supports_fulltext(str(await conn.scalar(text("SELECT OB_VERSION()"))))
            vector = engine.resources.vector
            assert (Capability.LEXICAL_SEARCH in vector.capabilities) == has_bm25
            if has_bm25:
                hits = await vector.query(
                    "source_chunks",
                    VectorQuery(
                        text="Acme",
                        text_fields=("heading^2", "content"),
                        filters=Filter.eq("data_source_id", ing.data_source_id),
                    ),
                )
                assert hits and all(hit.score > 0 for hit in hits)
        strategies = ["vector", "atomic", "full_expand"]
        for strategy in strategies:
            # Bare pgvector and older OceanBase deployments lack lexical recall.
            fallback = "vector" if strategy == "full_expand" and not has_bm25 else None
            res = await engine.search(
                SearchRequest(
                    query="Who founded Acme?",
                    scope=SearchScope(data_source_ids=(ing.data_source_id,)),
                    options=SearchOptions(
                        strategy=strategy,
                        fallback_strategy=fallback,
                        top_k=5,
                        return_type="chunk",
                    ),
                )
            )
            assert res.stats["strategy"]["resolved"] == (fallback or strategy)
            assert len(res.chunks) > 0, f"{backend_id}/{strategy} 应有召回"
