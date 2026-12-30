"""Shared public projection of a chunk's stored worksheet provenance."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def table_location(metadata: object) -> dict[str, Any]:
    if not isinstance(metadata, Mapping) or metadata.get("chunk_type") not in (None, "TABLE"):
        return {}
    return {
        key: metadata[key]
        for key in ("record_group_id", "table_index", "cell_range", "sheet_name")
        if metadata.get(key) is not None
    }
