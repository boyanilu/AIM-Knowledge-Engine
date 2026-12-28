"""Load EngineConfig from the process environment and search a sample article.

Set SAG_STORAGE_MODE=normal, OPENAI_API_KEY, LLM_MODEL and EMBEDDING_MODEL.
See api.md for endpoint and storage options.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope

SAMPLE = str(Path(__file__).parent / "sample_article.md")


async def main() -> None:
    config = EngineConfig.from_env()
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
