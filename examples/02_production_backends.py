"""Run the sample pipeline against a disposable server database.

Set SAG_BACKEND to mysql_es, postgres or oceanbase. Install the corresponding
extra (mysql,es / postgres / mysql) and review the connections in build_config.
Set the model credentials from the quick start and EMBEDDING_SCHEMA_DIMENSIONS
to the actual vector width. This example initializes tables and writes data.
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
    llm, embedding = _llm(), _embedding()

    if backend == "mysql_es":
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
    if backend == "postgres":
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
    if backend == "oceanbase":  # OceanBase 4.3.3 or later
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
    raise SystemExit(f"Unknown SAG_BACKEND={backend}. Choose mysql_es, postgres or oceanbase.")


async def main() -> None:
    config = build_config(BACKEND)
    print(
        f"backend={BACKEND}  relational={config.relational.provider}  vector={config.vector.provider}"
    )

    engine = DataEngine(config)
    await engine.init_schema()
    async with engine:
        ingest = await engine.ingest(SAMPLE)
        print(f"✓ ingested {ingest.chunk_count} chunks  (source={ingest.data_source_id})")
        extract = await engine.extract(ingest)
        print(f"✓ extracted {extract.event_count} events / entities")
        result = await engine.search(
            SearchRequest(
                query="Who founded Acme?",
                scope=SearchScope(data_source_ids=(extract.data_source_id,)),
                # Use vector search when the backend lacks BM25.
                options=SearchOptions(
                    strategy="full_expand", fallback_strategy="vector", top_k=5, return_type="chunk"
                ),
            )
        )
        print(f"✓ search returned {len(result.chunks)} chunks")


if __name__ == "__main__":
    asyncio.run(main())
