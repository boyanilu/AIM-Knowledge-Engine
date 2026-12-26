"""从环境变量加载配置 —— ``EngineConfig.from_env()``。

把所有配置放进环境变量(或 ``.env`` 文件),用标准/扁平命名,无框架前缀。最小集::

    export OPENAI_API_KEY=sk-...
    export LLM_MODEL=qwen3.6-flash
    export EMBEDDING_MODEL=bge-large-en-v1.5

切生产后端只需再加(示例:MySQL + ES)::

    export RELATIONAL_PROVIDER=mysql DB_HOST=localhost DB_USER=sag2 DB_PASSWORD=sag2 DB_NAME=sag2
    export VECTOR_PROVIDER=es ES_HOSTS=http://localhost:9200

完整变量见仓库根 ``.env.example``。运行::

    python examples/03_from_env.py          # 读进程环境
    # 或从 .env 文件:EngineConfig.from_env(env_file=".env")
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope

SAMPLE = str(Path(__file__).parent / "sample_article.md")


async def main() -> None:
    config = EngineConfig.from_env()  # 或 from_env(env_file=".env")
    print(f"relational={config.relational.provider}  vector={config.vector.provider}")

    async with DataEngine(config) as engine:
        ingest = await engine.ingest(SAMPLE)
        print(f"✓ ingested {ingest.chunk_count} chunks")
        result = await engine.search(
            SearchRequest(
                query="What does Acme build?",
                scope=SearchScope(data_source_ids=(ingest.data_source_id,)),
                options=SearchOptions(strategy="vector", top_k=5, return_type="chunk"),
            )
        )
        print(f"✓ search returned {len(result.chunks)} chunks")


if __name__ == "__main__":
    asyncio.run(main())
