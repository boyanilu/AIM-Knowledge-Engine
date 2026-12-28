"""Index a sample article, extract events and search with SQLite and LanceDB.

Set OPENAI_API_KEY, LLM_MODEL and EMBEDDING_MODEL for a shared endpoint.
For a custom service set OPENAI_BASE_URL. Run from the worktree root with
`uv run --no-sync python examples/01_quickstart.py`. Data goes to ./.zleap/.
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
        llm=LLMConfig(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.getenv("OPENAI_BASE_URL"),
            model=os.environ.get("LLM_MODEL", "qwen3.6-flash"),
        ),
        embedding=EmbeddingConfig(
            model=os.environ.get("EMBEDDING_MODEL", "bge-large-en-v1.5"),
        ),
    )

    async with DataEngine(config) as engine:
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
