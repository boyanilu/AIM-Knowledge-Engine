"""Host-facing model helpers that do not import AI backends on storage-only paths."""

from __future__ import annotations

import asyncio
from typing import Any


def embedding_formatter_version() -> str:
    """Identify the actual tokenizer and budget rule used by truncate_for_embedding."""
    from aimlab.sag.core.ai.embedding import embedding_formatter_version as formatter

    return formatter()


def truncate_for_embedding(text: str, max_tokens: int) -> str:
    """Apply the engine's input budget to text sent by a custom embedding adapter."""
    from aimlab.sag.core.ai.embedding import truncate_for_embedding as truncate

    return truncate(text, max_tokens)


def build_response_format(
    mode: str, response_schema: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Render the same response format used by the engine's structured LLM calls."""
    from aimlab.sag.core.ai.structured import build_response_format as render

    return render(mode, response_schema)


async def probe_jev(*, endpoint: str, model: str, api_key: str, timeout: float) -> None:
    """Validate a scoring endpoint once with synthetic evidence, without opening storage."""
    from aimlab.sag.core.ai.jev import JevClient

    client = JevClient(
        endpoint=endpoint, model=model, api_key=api_key, timeout=timeout, max_retries=0
    )
    try:
        await asyncio.wait_for(
            client.score(
                "In this synthetic example, where is Cedar's headquarters?",
                [
                    {
                        "id": "0",
                        "text": "In this synthetic example, Cedar is headquartered in Harbor City.",
                    },
                    {"id": "1", "text": "A triangle is a shape with three sides."},
                ],
            ),
            timeout=timeout,
        )
    finally:
        await client.aclose()
