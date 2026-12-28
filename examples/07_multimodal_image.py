"""Index Markdown images, extract events and search the resulting chunks.

In this engine worktree's .env, set the variables in api.md and VLM_MODEL.
The example reads mineru.jpg, fetches HTTPBin images, calls the configured
models and writes to the selected stores. Use disposable storage.

    uv run --no-sync python examples/07_multimodal_image.py
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.pipeline import (
    ChunkOptions,
    ExtractionOptions,
    SearchOptions,
    SearchRequest,
    SearchScope,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
IMAGE = Path(__file__).with_name("mineru.jpg")
MARKDOWN = Path(__file__).with_name("http_https.md")
QUERY = "Which modules and processing steps does the MinerU-Diffusion diagram show?"


def _preview(value: str, limit: int = 500) -> str:
    text = " ".join(value.split())
    return text if len(text) <= limit else f"{text[:limit]}..."


async def main() -> None:
    for path, label in (
        (IMAGE, "image"),
        (MARKDOWN, "Markdown source"),
        (ENV_FILE, "environment file"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    config = EngineConfig.from_env(env_file=str(ENV_FILE))
    if config.vlm is None:
        raise RuntimeError("VLM_MODEL is required for Markdown image processing")
    logging.basicConfig(
        level=config.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    for logger_name in ("elastic_transport.transport", "httpx", "httpcore"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    async with DataEngine(config) as engine:
        print("[1/3] ingest: parse -> VLM enrichment -> chunk -> index")
        chunk_ref = await engine.ingest(
            MARKDOWN,
            chunk_options=ChunkOptions(
                strategy="standard",
                min_content_length=1,
            ),
        )
        if not chunk_ref.chunk_ids:
            raise RuntimeError("ingest did not persist any chunks")
        print(
            f"  chunks={chunk_ref.chunk_count}, "
            f"relation={chunk_ref.relation_status}, vector={chunk_ref.vector_status}"
        )
        print(f"  data_source_id={chunk_ref.data_source_id}")
        print(f"  source_id={chunk_ref.source_id}")

        print("[2/3] extract: persisted chunks -> events/entities")
        event_ref = await engine.extract(
            chunk_ref,
            ExtractionOptions(
                custom_prompt=(
                    "Extract the model architecture, module relationships and processing steps "
                    "explicitly shown in the diagram."
                ),
                max_retries=3,
            ),
        )
        events = await engine.load_events(event_ref)
        if not events:
            raise RuntimeError("event extraction returned no persisted events")
        print(
            f"  events={event_ref.event_count}, entities={event_ref.entity_count}, "
            f"relation={event_ref.relation_status}, vector={event_ref.vector_status}"
        )
        for index, event in enumerate(events[:3], start=1):
            print(f"  event {index}: {_preview(event.content)}")

        print("[3/3] search: vector retrieval from the persisted source")
        result = await engine.search(
            SearchRequest(
                query=QUERY,
                scope=SearchScope(
                    data_source_ids=(chunk_ref.data_source_id,),
                    source_ids=(chunk_ref.source_id,),
                ),
                options=SearchOptions(
                    strategy="vector",
                    top_k=10,
                    return_type="chunk",
                ),
            )
        )

    image_hits = [hit for hit in result.chunks if "[IMAGE]" in hit.content]
    if not image_hits:
        returned_types = [hit.metadata.get("chunk_type") for hit in result.chunks]
        raise RuntimeError(
            "search did not return a chunk containing an IMAGE section; "
            f"returned chunk types: {returned_types}"
        )

    print(f"  query={QUERY}")
    print(f"  hits={len(result.chunks)}, image_hits={len(image_hits)}")
    for rank, hit in enumerate(image_hits, start=1):
        references = hit.metadata.get("references", [])
        assembly_result = "mixed TEXT+IMAGE" if len(references) > 1 else "standalone IMAGE"
        print(f"  [image hit {rank}/{len(image_hits)}] score={hit.score}")
        print(f"    assembly_result={assembly_result}, references={references}")
        print(f"    content={_preview(hit.content, limit=1_500)}")
    print("Complete multimodal pipeline verified.")


if __name__ == "__main__":
    asyncio.run(main())
