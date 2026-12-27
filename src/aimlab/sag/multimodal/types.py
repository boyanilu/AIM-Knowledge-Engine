"""Storage contract shared by the LanceDB and PostgreSQL image indexes."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias
from urllib.parse import quote

from aimlab.sag.exceptions import InvalidInputError, StorageError, StorageSchemaMismatchError

IMAGE_TABLE_NAME = "document_images"
IMAGE_BATCH_SIZE = 128
IMAGE_DELETE_BATCH_SIZE = 256
IMAGE_FIELDS = (
    "id",
    "source_id",
    "document_id",
    "assets_dir",
    "image_path",
    "image_url",
    "caption",
    "heading",
    "input_fingerprint",
)
Row: TypeAlias = dict[str, Any]
AssetKey: TypeAlias = tuple[str, str]
Publication: TypeAlias = tuple[str, str, str | None]


# Preserve AIM's existing input and read-back error handling while exposing
# structured SAG codes to standalone callers.
class ImageIndexInputError(InvalidInputError, ValueError):
    """An invalid image, asset key or index operation."""


class ImageIndexStorageError(StorageError, RuntimeError):
    """The stored image set could not be read or verified."""


class ImageIndexSchemaMismatch(StorageSchemaMismatchError, ValueError):
    """The image table cannot be interpreted using the current storage contract."""


class ImageIndexDimensionMismatch(ImageIndexSchemaMismatch):
    """The stored vectors and the requested embedding have different dimensions."""

    def __init__(self, message: str, actual: int | None = None, expected: int | None = None):
        self.actual = actual
        self.expected = expected
        super().__init__(message)


def publication_query(publication_id: str | None) -> str:
    """Match the query string on existing image URLs, including pre-publication rows."""
    return f"publication={quote(publication_id, safe='')}" if publication_id else ""


def valid_image_vector(vector: object, dimensions: int | None) -> bool:
    if not isinstance(vector, (list, tuple)) or (
        dimensions is not None and len(vector) != dimensions
    ):
        return False
    try:
        return all(not isinstance(x, bool) and math.isfinite(x) for x in vector) and any(vector)
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(frozen=True, slots=True)
class ImageScope:
    """All filters intersect before ranking. Empty allowlists match nothing.

    A publication is a (source, document, revision) tuple. A null revision refers
    only to legacy URLs without a publication query string.
    """

    source_ids: tuple[str, ...] | None = None
    publications_by_source: dict[str, tuple[str, ...]] | None = None
    document_ids: tuple[str, ...] | None = None
    row_ids: tuple[str, ...] | None = None
    assets: tuple[AssetKey, ...] | None = None
    publication: Publication | None = None


class ImageStore(Protocol):
    """Blocking operations on one vector generation. Call off the event loop."""

    def dimensions(self, *, strict: bool = False) -> int | None: ...

    def rows(
        self,
        scope: ImageScope,
        *,
        columns: tuple[str, ...] | None = None,
        limit: int | None = None,
    ) -> Iterator[Row]: ...

    def nearest(self, scope: ImageScope, vector: list[float], limit: int) -> list[Row]: ...

    def merge(
        self,
        scope: ImageScope,
        dimensions: int,
        rows: list[Row],
        *,
        replace: bool,
        keep_urls: tuple[str, ...],
    ) -> None: ...

    def delete(
        self,
        scope: ImageScope,
        *,
        obsolete: dict[AssetKey, str] | None = None,
        keep: tuple[AssetKey, ...] | None = None,
    ) -> None: ...
