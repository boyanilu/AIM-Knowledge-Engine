"""Stable image input identities for local indexes and portable vector archives."""

from __future__ import annotations

import hashlib
import json
import mimetypes
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aimlab.sag.multimodal.embedding import DashScopeEmbeddingAdapter


IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
}


def legacy_image_mimes() -> dict[str, str]:
    """Reproduce the original OS-derived media types, including unregistered extensions."""
    legacy = {}
    try:
        for suffix in IMAGE_MIME_TYPES:
            fallback = "image/webp" if suffix == ".webp" else "image/jpeg"
            legacy[suffix] = mimetypes.guess_type(f"image{suffix}")[0] or fallback
    except OSError:
        # An unreadable Windows registry cannot establish any v1 matches.
        return {}
    return legacy


# Snapshot before other consumers can change the process-wide mimetypes table.
LEGACY_IMAGE_MIMES = legacy_image_mimes()


def image_mime(file_path: str) -> str:
    """Give indexed formats stable wire types even when Windows overrides the default."""
    suffix = Path(file_path).suffix.lower()
    return IMAGE_MIME_TYPES.get(suffix) or mimetypes.types_map.get(suffix) or "image/jpeg"


def image_hint(heading: str | None, caption: str | None) -> str:
    """Render the same text for embedding, index reuse and exact image recall."""
    return " ".join(part for part in (heading, caption) if part).strip()


def local_fingerprint(prepared: dict | str, digest: str, file_path: str) -> str:
    """Use a v1 key only when the old implicit media type matches the current data URI."""
    mime = image_mime(file_path)
    legacy = LEGACY_IMAGE_MIMES.get(Path(file_path).suffix.lower())
    inputs = (
        ["image.v1", prepared, digest] if legacy == mime else ["image.v2", prepared, digest, mime]
    )
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def input_fingerprint(text: str, digest: str, adapter: Any, file_path: str) -> str:
    """Include the provider's truncation and credential-free model identity when available."""
    prepared = asdict(adapter.prepare_input(text)) if hasattr(adapter, "prepare_input") else text
    return local_fingerprint(prepared, digest, file_path)


def portable_image_fingerprint(image_sha256: str, mime: str, wire_text: str | None) -> bytes:
    """Hash the actual input, including the absence of a text field."""
    data = json.dumps(
        ["image.input.v1", image_sha256, mime, wire_text],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(data.encode("utf-8")).digest()


def image_fingerprints(
    data: bytes, file_path: str, hint: str, adapter: Any, *, portable: bool = False
) -> tuple[str, bytes | None]:
    """Compute both identities from one read and one prepared text input."""
    digest = hashlib.sha256(data).hexdigest()
    if not portable:
        return input_fingerprint(hint, digest, adapter, file_path), None
    prepared = adapter.prepare_input(hint)
    return (
        local_fingerprint(asdict(prepared), digest, file_path),
        portable_image_fingerprint(
            digest, image_mime(file_path), prepared.wire_text if hint else None
        ),
    )


def fingerprint_matcher(digest: str, adapter: Any) -> Callable[[dict[str, Any]], bool]:
    """Match an upload against stored fingerprints without loading candidate files or vectors."""
    cache: dict[tuple[str, str], str] = {}

    def matches(row: dict[str, Any]) -> bool:
        if not row.get("input_fingerprint") or not row.get("image_path"):
            return False
        hint = image_hint(row.get("heading"), row.get("caption"))
        path = row["image_path"]
        key = hint, Path(path).suffix.lower()
        if key not in cache:
            cache[key] = input_fingerprint(hint, digest, adapter, path)
        return cache[key] == row["input_fingerprint"]

    return matches


def _image_model(model: str) -> str:
    # Gateways may route version labels by their exact wire spelling.
    base, separator, version = model.strip().rsplit("/", 1)[-1].partition(":")
    return base.strip().casefold() + separator + version


def build_image_vector_profile(adapter: DashScopeEmbeddingAdapter) -> dict:
    """Describe portable output semantics without storing the deployment or credentials."""
    config = adapter.config
    model = _image_model(config.model)
    return {
        "version": 2 if ":" in model else 1,
        "model": model,
        "schema_dimensions": config.schema_dimensions,
        "request_dimensions": config.request_dimensions,
        "dtype": "float32",
        "recipe_id": "image.multimodal.v1",
        "formatter_version": adapter.reuse_identity().formatter_version,
        "input_hash_algorithm": "sha256",
    }


def valid_profile(profile: object, dimensions: int) -> bool:
    """Validate the archive's declared schema before checking it for reuse."""
    if not isinstance(profile, dict) or set(profile) != {
        "version",
        "model",
        "schema_dimensions",
        "request_dimensions",
        "dtype",
        "recipe_id",
        "formatter_version",
        "input_hash_algorithm",
    }:
        return False
    request = profile["request_dimensions"]
    return (
        type(profile["version"]) is int
        and profile["version"] in (1, 2)
        and type(profile["schema_dimensions"]) is int
        and profile["schema_dimensions"] == dimensions
        and (request is None or (type(request) is int and 0 < request <= 65536))
        and profile["dtype"] == "float32"
        and profile["input_hash_algorithm"] == "sha256"
        and all(
            isinstance(profile[key], str) and profile[key].strip()
            for key in ("model", "recipe_id", "formatter_version")
        )
        and profile["model"] == _image_model(profile["model"])
    )


def profile_mismatch(source: dict, target: dict) -> str | None:
    """Return the compatibility reason used by existing archive previews."""
    if source["model"] != target["model"]:
        if source["model"].partition(":")[0] == target["model"].partition(":")[0]:
            return "model_version_mismatch"
        return "model_mismatch"
    if source["version"] == 1 and ":" in source["model"]:
        # A v1 exporter lowercased the suffix. Its original spelling is unknowable.
        return "model_version_mismatch"
    if source["schema_dimensions"] != target["schema_dimensions"]:
        return "schema_dimension_mismatch"
    if source["request_dimensions"] != target["request_dimensions"]:
        return "request_dimension_mismatch"
    return None if source == target else "recipe_mismatch"
