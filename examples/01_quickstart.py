"""Quickstart —— 零基础设施(SQLite + LanceDB,无需任何服务)。

运行前只需设置 LLM/Embedding 的标准环境变量:

    export OPENAI_API_KEY=sk-...
    # storage_mode is injected directly below; no legacy local/saas value is accepted.
    export OPENAI_BASE_URL=https://your-gateway/v1     # 可选(默认 OpenAI 官方)
    export LLM_MODEL=qwen3.6-flash
    export EMBEDDING_MODEL=bge-large-en-v1.5

然后:

    python -m pip install .
    python examples/01_quickstart.py

数据沿用原有默认位置 ``./.zleap/``：``sag.db`` + ``lancedb/``。
``storage_mode`` 只选择 schema，不自动改写存储路径；首次运行自动建表。
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.pipeline import (
    ExtractionOptions,
    SearchOptions,
    SearchRequest,
    SearchScope,
)

SAMPLE = str(Path(__file__).parent / "sample_article.md")


async def main() -> None:
    config = EngineConfig(
        storage_mode="normal",
        # 密钥/端点用标准命名从环境读取;embedding 未单独配则自动回退 LLM 的 key/url
        llm=LLMConfig(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.getenv("OPENAI_BASE_URL"),
            model=os.environ.get("LLM_MODEL", "qwen3.6-flash"),
        ),
        embedding=EmbeddingConfig(
            model=os.environ.get("EMBEDDING_MODEL", "bge-large-en-v1.5"),
        ),
        # 默认 vector.provider="lancedb"、关系库 SQLite、data_dir="./.zleap"(均可省略)
        # data_dir 是最终存储目录，不要把 storage_mode 再拼进路径。
    )

    async with DataEngine(config) as engine:  # start() 自动建本地库表
        ingest = await engine.ingest(SAMPLE)
        print(f"✓ ingested {ingest.chunk_count} chunks  (source={ingest.data_source_id})")

        extract = await engine.extract(
            ingest,
            ExtractionOptions(max_retries=5),
        )
        print(f"✓ extracted {extract.event_count} events / entities")

        result = await engine.search(
            SearchRequest(
                query="Who led Acme's seed round?",
                scope=SearchScope(
                    data_source_ids=(extract.data_source_id,),
                    source_ids=(extract.source_id,),
                ),
                options=SearchOptions(strategy="full_expand", top_k=5, return_type="event"),
            )
        )
        print(f"✓ search returned {len(result.events)} events")
        for i, event in enumerate(result.events[:3], 1):
            text = event.content
            print(f"  {i}. {text[:100]}")


if __name__ == "__main__":
    asyncio.run(main())
