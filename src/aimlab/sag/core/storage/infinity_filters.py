"""Project the SAG filter tree to Infinity's HTTP expression language.

Infinity accepts an expression string without bound parameters. Only declared column
names, integer literals and digests cross that boundary. The original values stay in
the stored payload. Missing keys are distinct from the empty string.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from aimlab.sag.core.adapters.models import Filter, VectorRecord, _GenerationPairs
from aimlab.sag.exceptions import InvalidInputError

from .remote_backend import filter_fields, vector_fields

_NUMERIC = {"int", "bool", "date"}
_BOUNDS = {"lt": "<", "lte": "<=", "gt": ">", "gte": ">="}
_TRUE = "(f_id <> '')"
_FALSE = "(f_id = '')"


def _digest(value: Any) -> str:
    return hashlib.sha256(str(value).encode()).hexdigest()


def _pair(source: Any, generation: Any) -> str:
    return _digest(json.dumps([source, generation], separators=(",", ":")))


def _number(kind: str, value: Any) -> int:
    if kind == "date":
        try:
            dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            delta = dt - datetime(1970, 1, 1, tzinfo=UTC)
            return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
        except (TypeError, ValueError, OverflowError):
            raise InvalidInputError("Expected an ISO date for Infinity") from None
    if isinstance(value, int) and -(1 << 63) <= value < 1 << 63:
        return int(value)
    raise InvalidInputError("Expected an integer for Infinity")


def filter_columns(collection: str) -> dict[str, str]:
    fields = filter_fields(collection)
    columns: dict[str, str] = {}
    for field, kind in fields.items():
        columns["f_" + field] = "bigint" if kind in _NUMERIC else "varchar"
        if kind in _NUMERIC:
            columns["has_" + field] = "bigint"
    if "generation_id" in fields and "source_id" in fields:
        columns["active_pair"] = "varchar"
    return columns


def project(collection: str, record: VectorRecord) -> dict[str, Any]:
    fields = filter_fields(collection)
    row: dict[str, Any] = {}
    for field, kind in fields.items():
        value = record.id if field == "id" else record.payload.get(field)
        if kind in _NUMERIC:
            row["has_" + field] = int(value is not None)
            row["f_" + field] = 0 if value is None else _number(kind, value)
        elif kind == "array":
            if value is not None and not isinstance(value, (list, tuple)):
                raise InvalidInputError("Expected an array for Infinity")
            row["f_" + field] = " ".join(_digest(v) for v in value or () if v is not None)
        else:
            row["f_" + field] = "" if value is None else _digest(value)
    if "generation_id" in fields and "source_id" in fields:
        row["active_pair"] = _pair(
            record.payload.get("source_id"), record.payload.get("generation_id")
        )
    return row


def _in(column: str, values: list[str]) -> str:
    if not values:
        return _FALSE
    return f"({column} in ({','.join(values)}))"


def where(collection: str, filters: Filter) -> str:
    fields = filter_fields(collection)
    vectors = vector_fields(collection)

    def compile_node(node: Filter) -> str:
        op = node.operator
        if op == "or" and isinstance(node.children, _GenerationPairs):
            if "source_id" not in fields or "generation_id" not in fields:
                raise InvalidInputError("Invalid generation filter")
            return _in("active_pair", [f"'{_pair(*pair)}'" for pair in node.children.values()])
        if op in ("and", "or"):
            if not node.children:
                return _TRUE if op == "and" else _FALSE
            return "(" + f" {op} ".join(compile_node(child) for child in node.children) + ")"
        if op == "not" and len(node.children) == 1:
            return f"(not {compile_node(node.children[0])})"
        field = node.field
        if field in vectors and op == "exists":
            return f"(has_{field} = 1)"
        if not field or field not in fields:
            raise InvalidInputError("Invalid Infinity filter field")
        kind, column = fields[field], "f_" + field
        exists = f"(has_{field} = 1)" if kind in _NUMERIC else f"({column} <> '')"
        if op == "exists":
            return exists
        if op == "eq" and node.value is None:
            return f"(not {exists})"
        if op == "range" and kind in _NUMERIC:
            if not node.value or not node.value.keys() <= _BOUNDS.keys():
                raise InvalidInputError("Invalid Infinity range")
            tests = [f"{column} {_BOUNDS[k]} {_number(kind, v)}" for k, v in node.value.items()]
            return "(" + " and ".join([exists, *tests]) + ")"
        if op not in ("eq", "in"):
            raise InvalidInputError("Unsupported Infinity filter")
        values = [node.value] if op == "eq" else list(node.value)
        if not values:
            return _FALSE
        if any(v is None for v in values):
            raise InvalidInputError("Use exists to test for a missing Infinity field")
        if kind in _NUMERIC:
            expr = _in(column, [str(_number(kind, v)) for v in values])
            return f"({exists} and {expr})"
        if kind == "array":
            # Each list item is exactly 64 hex digits. Spaces prevent cross-item matches.
            return "(" + " or ".join(f"{column} like '%{_digest(v)}%'" for v in values) + ")"
        return _in(column, [f"'{_digest(v)}'" for v in values])

    return compile_node(filters)
