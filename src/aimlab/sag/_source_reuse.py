"""Pure semantic matching and vector validation; independent of all storage."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict
from typing import Any
from urllib.parse import urlsplit

from aimlab.sag._reuse_artifacts import ChunkExtractionArtifact
from aimlab.sag.core.adapters.models import ModelReuseIdentity, PreparedEmbeddingInput
from aimlab.sag.exceptions import ValidationError

_MARKDOWN_IMAGE = re.compile(r"(!\[[^\]]*\]\()([^\s)]+)(\))")
_HTML_IMAGE = re.compile(r"(<img\b[^>]*?\bsrc=[\"'])([^\"']+)([\"'])", re.IGNORECASE)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def valid_vector(value: Any, dimensions: int | None) -> tuple[float, ...] | None:
    if (
        not isinstance(value, (list, tuple))
        or not value
        or (dimensions is not None and len(value) != dimensions)
    ):
        return None
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
        for item in value
    ):
        return None
    return tuple(float(item) for item in value)


def vector_key(embedding: Any, text: str, storage_mode: str) -> str | None:
    prepare = getattr(embedding, "prepare_input", None)
    if prepare is None:
        return None
    prepared = prepare(text)
    if not isinstance(prepared, PreparedEmbeddingInput):
        return None
    identity = prepared.model_identity
    if not isinstance(identity, ModelReuseIdentity):
        return None
    return fingerprint(
        {
            "version": 1,
            "wire_text": prepared.wire_text,
            "identity": asdict(identity),
            "storage_mode": storage_mode,
        }
    )


def _verified_image_messages(messages: Any, identities: Any) -> Any | None:
    """Normalize only actual image references with trusted content identities."""
    images = {item.delivery_url: item for item in identities}

    def image_key(url: str) -> str:
        image = images.get(url)
        parsed = urlsplit(url)
        if (
            image is None
            or parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            raise ValidationError("unverified image input")
        return (
            "sag-image-sha256:"
            + image.content_sha256
            + ":"
            + str(image.size_bytes)
            + ":"
            + image.media_type
        )

    def visit(value: Any) -> Any:
        if isinstance(value, str):
            # Processor messages contain a JSON document as their user text;
            # decode that layer so escaped HTML attributes are checked as input.
            if value.lstrip().startswith(("{", "[")):
                try:
                    nested = json.loads(value)
                except ValueError:
                    nested = None
                if isinstance(nested, (dict, list)):
                    normalized = visit(nested)
                    if normalized != nested:
                        return json.dumps(normalized, ensure_ascii=False)
                    return value
            # Unsupported image syntaxes remain safe misses, including reference
            # links, Markdown titles, and HTML src attributes without quotes.
            if len(_MARKDOWN_IMAGE.findall(value)) != value.count("![") or len(
                _HTML_IMAGE.findall(value)
            ) != len(re.findall(r"<img\b", value, flags=re.IGNORECASE)):
                raise ValidationError("unsupported image input syntax")
            value = _MARKDOWN_IMAGE.sub(lambda m: m[1] + image_key(m[2]) + m[3], value)
            value = _HTML_IMAGE.sub(lambda m: m[1] + image_key(m[2]) + m[3], value)
            return value
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            if value.get("type") == "image_url":
                ref = value.get("image_url")
                if isinstance(ref, dict) and isinstance(ref.get("url"), str):
                    return {**value, "image_url": {**ref, "url": image_key(ref["url"])}}
                raise ValidationError("unverified image input")
            return {key: visit(item) for key, item in value.items()}
        return value

    try:
        return visit(messages)
    except (ValidationError, ValueError):
        return None


def extraction_fingerprint(
    prepared: Any,
    *,
    identity: Any,
    entity_contract: str,
    semantic_options: Any,
    image_identities=(),
) -> str | None:
    if not isinstance(identity, ModelReuseIdentity):
        return None
    messages = _verified_image_messages(json.loads(prepared.messages_json), image_identities)
    if messages is None:
        return None
    return fingerprint(
        {
            "version": 1,
            "messages": messages,
            "schema": json.loads(prepared.schema_json),
            "provider_schema": (
                json.loads(prepared.provider_schema_json)
                if prepared.provider_schema_json is not None
                else None
            ),
            "identity": asdict(identity),
            "entity_contract": entity_contract,
            "processing_contract": semantic_options,
        }
    )


def match_extraction(
    fingerprint_without_time: str | None, candidates: list[ChunkExtractionArtifact], used: set[int]
) -> tuple[int, ChunkExtractionArtifact] | None:
    if fingerprint_without_time is None:
        return None
    for index, artifact in enumerate(candidates):
        if index not in used and artifact.non_time_fingerprint == fingerprint_without_time:
            used.add(index)
            return index, artifact
    return None
