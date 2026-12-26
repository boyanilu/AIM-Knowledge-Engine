"""Request-local input validation before durable operation admission."""

from __future__ import annotations

import asyncio
import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aimlab.sag.modules.load.images._inputs import ValidatedImageInputs
    from aimlab.sag.operations import ProcessSourceRequest
    from aimlab.sag.pipeline import ImageEnricher


async def prepare_input(
    request: ProcessSourceRequest, *, image_enricher: ImageEnricher | None
) -> tuple[str, ValidatedImageInputs | None]:
    """Validate external input identities and retain bounded image bytes for parsing."""
    from pathlib import Path

    from aimlab.sag.exceptions import OperationConflictError
    from aimlab.sag.modules.load.images import BuiltinImageEnricher
    from aimlab.sag.modules.load.images._inputs import ValidatedImageInputs
    from aimlab.sag.modules.load.images.fetcher import ImageLoadError
    from aimlab.sag.pipeline import ArticleSource, DocumentSource, ParseStage, TextSource

    source = request.source
    content: str | None = None
    if isinstance(source, TextSource):
        content, _ = ParseStage._bound_content(source.text, request.parse_options)
    elif isinstance(source, ArticleSource | DocumentSource):
        content, _ = ParseStage._bound_content(source.content or "", request.parse_options)
    file = source.original_file if isinstance(source, DocumentSource) else None

    def read_digest() -> str:
        assert file is not None
        digest = hashlib.sha256()
        with Path(file.path).open("rb") as stream:
            while block := stream.read(65536):
                digest.update(block)
        return digest.hexdigest()

    actual = ""
    if file is not None:
        assert isinstance(source, DocumentSource)
        try:
            actual = await asyncio.to_thread(read_digest)
        except OSError:
            raise OperationConflictError(
                "operation input file is unavailable",
                details={"reason": "resume_input_unavailable"},
            ) from None
        if actual != source.original_sha256:
            raise OperationConflictError(
                "operation original file identity changed",
                details={"reason": "resume_input_changed"},
            )
    if content is None or image_enricher is None:
        return actual, None
    assert isinstance(source, TextSource | ArticleSource | DocumentSource)
    assert isinstance(image_enricher, BuiltinImageEnricher)
    descriptor = source.descriptor
    assert descriptor is not None
    parsed = ParseStage()._parse_document(
        content,
        descriptor,
        ParseStage._resolve_format(request.parse_options.format_hint or source.format_hint, ""),
        request.parse_options,
        parse_images=True,
    )
    images = ValidatedImageInputs(
        image_enricher._fetcher.max_bytes * image_enricher._options.max_concurrency
    )
    for block in parsed.blocks:
        if block.block_type != "image":
            continue
        src = str(block.metadata.get("image_src") or "")
        if src in images:
            continue
        try:
            loaded = await image_enricher._fetcher.fetch(
                src, source_path=Path(file.path) if file is not None else None
            )
        except ImageLoadError as exc:
            images.remember(src, exc)
        else:
            images.remember(src, loaded)
    if not images:
        return actual, None
    from aimlab.sag._source_reuse import fingerprint

    return fingerprint(
        {
            "original": actual,
            "images": images.fingerprint_rows(),
        }
    ), images
