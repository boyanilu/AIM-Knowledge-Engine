"""Exact, bounded image identities shared by the server image stores.

A complete encoded URL or path can exceed an ES term or a SQL index column.
Keep the originals for export. Filter on a digest of each *tuple*, so source and
publication or directory and file never become independent allowlists.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator

from .types import IMAGE_FIELDS, AssetKey, ImageIndexInputError, ImageScope, Row, publication_query

KEY_FIELDS = (
    "source_key",
    "document_key",
    "row_key",
    "publication_key",
    "asset_key",
    "fingerprint_key",
    "url_key",
)


def check_generation(name: str | None) -> None:
    if name is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise ImageIndexInputError("Invalid image generation name")


def projection(columns: tuple[str, ...] | None) -> tuple[str, ...]:
    fields = (*IMAGE_FIELDS, "vector")
    if columns is None:
        return fields
    if not columns or not set(columns).issubset(fields):
        raise ImageIndexInputError("Unknown image index projection")
    return columns


def digest(*values: str | None) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def identity_key(row: Row) -> str:
    """Use the publication query and asset pair, independent of the serving URL prefix."""
    source, doc = row.get("source_id"), row.get("document_id")
    directory, path, url = row.get("assets_dir"), row.get("image_path"), row.get("image_url")
    if not isinstance(url, str) or not url or not all((source, doc, directory, path)):
        raise ImageIndexInputError("图片资产标识无效")
    return digest(source, doc, directory, path, url.partition("?")[2])


def document(row: Row) -> Row:
    identity = identity_key(row)
    source, doc = row["source_id"], row["document_id"]
    directory, path, url = row["assets_dir"], row["image_path"], row["image_url"]
    return {
        **{name: row.get(name) for name in IMAGE_FIELDS},
        "vector": row["vector"],
        "identity_key": identity,
        "source_key": digest(source),
        "document_key": digest(doc),
        "row_key": digest(row.get("id")),
        "publication_key": digest(source, url.partition("?")[2]),
        "asset_key": digest(directory, path),
        "fingerprint_key": digest(directory, path, row.get("input_fingerprint")),
        "url_key": digest(url),
    }


def filters(
    scope: ImageScope,
    *,
    obsolete: dict[AssetKey, str] | None = None,
    keep: tuple[AssetKey, ...] | None = None,
    keep_urls: tuple[str, ...] = (),
) -> Iterator[tuple[str, list[str], bool]]:
    """Yield conjunctive terms. An empty positive list must match no rows."""
    for field, values in (
        ("source_key", scope.source_ids),
        ("document_key", scope.document_ids),
        ("row_key", scope.row_ids),
    ):
        if values is not None:
            yield field, [digest(value) for value in values if value], False
    if scope.publication is not None:
        source, doc, revision = scope.publication
        yield "publication_key", [digest(source, publication_query(revision))], False
        yield "document_key", [digest(doc)], False
    if scope.publications_by_source is not None:
        yield (
            "publication_key",
            [
                digest(source, publication_query(revision))
                for source, revisions in scope.publications_by_source.items()
                for revision in revisions
                if source and revision
            ],
            False,
        )
    if scope.assets is not None:
        yield "asset_key", [digest(*key) for key in scope.assets], False
    if obsolete is not None:
        yield "fingerprint_key", [digest(*key, value) for key, value in obsolete.items()], False
    if keep:
        yield "asset_key", [digest(*key) for key in keep], True
    if keep_urls:
        yield "url_key", [digest(url) for url in keep_urls], True
