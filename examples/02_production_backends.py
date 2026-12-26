"""生产后端 —— 数据库可切换 + 初始化。

同一条 ingest → extract → search 管线,靠环境变量 ``SAG_BACKEND`` 选后端;切换只改配置,
业务代码不变。三种可选:

    mysql_es    MySQL(关系)+ Elasticsearch(向量/全文)   python -m pip install ".[mysql,es]"
    postgres    单个 PostgreSQL(关系 + pgvector 向量)      python -m pip install ".[postgres]"
    oceanbase   单个 OceanBase(SQL + 向量,V4.3.3+)         python -m pip install ".[mysql]"

准备:
    # 在仓库根目录安装上方对应的 extra，并准备好相应的数据库服务。
    export OPENAI_API_KEY=sk-... LLM_MODEL=... EMBEDDING_MODEL=...   # 见 01_quickstart
    export EMBEDDING_SCHEMA_DIMENSIONS=1024   # 必须与所选模型输出维度一致
    SAG_BACKEND=postgres python examples/02_production_backends.py

初始化:生产后端需显式 ``init_schema()`` 建表一次(SQLite 会在 start() 自动完成)。
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EmbeddingConfig,
    LLMConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    PgVectorConfig,
    PostgresConnectionConfig,
    RelationalConfig,
)
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope

SAMPLE = str(Path(__file__).parent / "sample_article.md")
BACKEND = os.environ.get("SAG_BACKEND", "mysql_es")


def _llm() -> LLMConfig:
    return LLMConfig(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL"),
        model=os.environ.get("LLM_MODEL", "qwen3.6-flash"),
    )


def _embedding() -> EmbeddingConfig:
    request = os.getenv("EMBEDDING_REQUEST_DIMENSIONS", "").strip()
    return EmbeddingConfig(
        model=os.environ.get("EMBEDDING_MODEL", "bge-large-en-v1.5"),
        base_url=os.getenv("EMBEDDING_BASE_URL"),
        api_key=os.getenv("EMBEDDING_API_KEY"),
        schema_dimensions=int(os.environ["EMBEDDING_SCHEMA_DIMENSIONS"]),
        request_dimensions=None if request.lower() in {"", "none", "null"} else int(request),
    )


def build_config(backend: str) -> EngineConfig:
    """按后端名构建配置 —— 切换数据库只改这里,管线代码不变。"""
    llm, embedding = _llm(), _embedding()

    if backend == "mysql_es":  # MySQL 关系 + Elasticsearch 向量
        return EngineConfig(
            storage_mode="normal",
            relational=RelationalConfig(
                provider="mysql",
                host="localhost",
                port=3306,
                user="sag2",
                password="sag2",
                database="sag2",
            ),
            vector=ElasticsearchVectorConfig(hosts=["http://localhost:9200"]),
            llm=llm,
            embedding=embedding,
        )
    if backend == "postgres":  # 单个 PostgreSQL:关系 + pgvector 向量
        connection = PostgresConnectionConfig(
            host=os.getenv("PG_HOST", "localhost"),
            port=int(os.getenv("PG_PORT", "5432")),
            user=os.getenv("PG_USER", "sag2"),
            password=os.getenv("PG_PASSWORD", "sag2"),
            database=os.getenv("PG_NAME", "sag2"),
        )
        return EngineConfig(
            storage_mode="normal",
            relational=RelationalConfig.model_validate(connection.model_dump()),
            vector=PgVectorConfig(connection=connection),
            llm=llm,
            embedding=embedding,
        )
    if backend == "oceanbase":  # 单个 OceanBase:SQL + 向量(V4.3.3+)
        return EngineConfig(
            storage_mode="normal",
            relational=RelationalConfig(
                provider="oceanbase",
                host="localhost",
                port=2881,
                user="root",
                password="",
                database="sag2",
            ),
            vector=OceanBaseVectorConfig(
                connection=OceanBaseConnectionConfig(
                    host="localhost",
                    port=2881,
                    user="root",
                    password="",
                    database="sag2",
                )
            ),
            llm=llm,
            embedding=embedding,
        )
    raise SystemExit(f"未知 SAG_BACKEND={backend};可选 mysql_es / postgres / oceanbase")


async def main() -> None:
    config = build_config(BACKEND)
    print(
        f"backend={BACKEND}  relational={config.relational.provider}  vector={config.vector.provider}"
    )

    engine = DataEngine(config)
    await engine.init_schema()  # 首次显式初始化，可在 start() 之前调用
    async with engine:
        ingest = await engine.ingest(SAMPLE)
        print(f"✓ ingested {ingest.chunk_count} chunks  (source={ingest.data_source_id})")
        extract = await engine.extract(ingest)
        print(f"✓ extracted {extract.event_count} events / entities")
        result = await engine.search(
            SearchRequest(
                query="Who founded Acme?",
                scope=SearchScope(data_source_ids=(extract.data_source_id,)),
                # 单库 pgvector 和 OceanBase 缺少 BM25，显式回退到向量检索。
                options=SearchOptions(
                    strategy="full_expand", fallback_strategy="vector", top_k=5, return_type="chunk"
                ),
            )
        )
        print(f"✓ search returned {len(result.chunks)} chunks")


if __name__ == "__main__":
    asyncio.run(main())
