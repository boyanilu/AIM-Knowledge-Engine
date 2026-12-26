"""Validated image identities with a bounded, request-local byte cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from aimlab.sag.modules.load.images.fetcher import ImageFetcher, ImageLoadError
from aimlab.sag.modules.load.images.types import LoadedImage
from aimlab.sag.pipeline.errors import StageInputError


@dataclass(frozen=True, slots=True)
class _ImageIdentity:
    sha256: str
    size: int
    mime_type: str

    @classmethod
    def of(cls, image: LoadedImage) -> _ImageIdentity:
        return cls(image.sha256, len(image.data), image.mime_type)


@dataclass(frozen=True, slots=True)
class _ImageFailure:
    code: str
    message: str
    cause_summary: str | None


class ValidatedImageInputs:
    """Keep identities for all images without retaining all original bytes."""

    def __init__(self, max_cached_bytes: int) -> None:
        self._identities: dict[str, _ImageIdentity | _ImageFailure] = {}
        self._cache: OrderedDict[str, LoadedImage] = OrderedDict()
        self._cached_bytes = 0
        self._max_cached_bytes = max_cached_bytes

    def __contains__(self, src: str) -> bool:
        return src in self._identities

    def __bool__(self) -> bool:
        return bool(self._identities)

    def remember(self, src: str, value: LoadedImage | ImageLoadError) -> None:
        if isinstance(value, ImageLoadError):
            # Tracebacks can own the fetcher's entire response buffer. Keep only
            # safe scalar metadata and construct a new exception on each load.
            self._identities[src] = _ImageFailure(value.code, value.message, value.cause_summary)
            return
        self._identities[src] = _ImageIdentity.of(value)
        self._cache[src] = value
        self._cached_bytes += len(value.data)
        while self._cached_bytes > self._max_cached_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._cached_bytes -= len(evicted.data)

    def fingerprint_rows(self) -> list[list[str | int]]:
        return [
            [src, value.code]
            if isinstance(value, _ImageFailure)
            else [src, value.sha256, value.size, value.mime_type]
            for src, value in sorted(self._identities.items())
        ]

    async def load(self, src: str, fetcher: ImageFetcher, source_path: Path | None) -> LoadedImage:
        expected = self._identities.get(src)
        if expected is None:
            raise StageInputError(
                "validated image input is missing", stage="parse", code="input_changed"
            )
        if isinstance(expected, _ImageFailure):
            raise ImageLoadError(
                expected.message,
                stage="parse",
                code=expected.code,
                cause_summary=expected.cause_summary,
            )
        loaded = self._cache.get(src)
        if loaded is None:
            # Re-read evicted images only within the enricher's existing concurrency
            # limit, and validate before any VLM call. Never bind unverified bytes.
            try:
                loaded = await fetcher.fetch(src, source_path=source_path)
            except ImageLoadError as exc:
                # Unavailability does not prove a changed identity. Exact replay
                # can revalidate the originals after transport/storage recovers.
                raise StageInputError(
                    "validated image input is unavailable",
                    stage="parse",
                    code="input_changed",
                    retryable=True,
                ) from exc
        if _ImageIdentity.of(loaded) != expected:
            raise StageInputError(
                "validated image input changed", stage="parse", code="input_changed"
            )
        return loaded

    def clear_bytes(self) -> None:
        self._cache.clear()
        self._cached_bytes = 0
