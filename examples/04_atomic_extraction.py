"""One-schema atomic event extraction with typed options."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.pipeline import ExtractionLimits, ExtractionOptions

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
    options = ExtractionOptions(
        custom_prompt=(
            "Write each event as one independent subject-verb-object fact. "
            "Do not merge unrelated relationships."
        ),
        limits=ExtractionLimits(
            max_events_per_chunk=50,
            min_entities_per_event=2,
            max_entities_per_event=2,
        ),
        max_retries=5,
        enable_parent_summary=True,
    )

    async with DataEngine(config) as engine:
        chunks = await engine.ingest(SAMPLE)
        events = await engine.extract(chunks, options)
        print(f"Committed {events.event_count} events atomically")


if __name__ == "__main__":
    asyncio.run(main())
