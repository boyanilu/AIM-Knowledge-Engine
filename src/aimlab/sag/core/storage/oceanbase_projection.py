"""Lossless float32 reads through OceanBase's MySQL text protocol."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

from aimlab.sag.exceptions import StorageSchemaMismatchError

# Keep a 2,560-dimensional float32 vector with its row. Reading a separate
# LOB for every candidate dominates a filtered exact scan on OceanBase 4.3.
VECTOR_TABLE_OPTIONS = "LOB_INROW_THRESHOLD=16384"


def needs_split(version: str) -> bool:
    """Early vector releases lack the ARRAY_MAP cast to DOUBLE."""
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?(?:[-+_ ]|$)", version)
    return not match or tuple(map(int, match.groups("0"))) < (4, 3, 5, 1)


def _constant(value: str, width: int) -> str:
    # REPEAT produces a LOB at large widths, rejected as a vector operand.
    return "'[" + ",".join([value] * width) + "]'"


def select_columns(
    columns: Sequence[str], vector_fields: Sequence[str], split_width: int | None = None
) -> str:
    """Project vectors without changing the stored values or the distance expression."""
    expressions = []
    for field in columns:
        col = f"`{field}`"
        if field not in vector_fields:
            expressions.append(col)
        elif split_width is None:
            expressions.append(f"ARRAY_MAP(x -> CAST(x AS DOUBLE), {col}) AS {col}")
        else:
            # VECTOR text has only six significant decimal digits. Split a float32
            # into two short significands before the server formats either one.
            # With B = 2**12, t = round32(v * (1 - 1/B)), d = v - t.
            # Then v = B*d + (t - (B-1)*d). Scaling down also works near FLT_MAX.
            t = f"({col} * {_constant('0.999755859375', split_width)})"
            d = f"({col} - {t})"
            expressions.append(f"{d} AS {col}")
            expressions.append(f"({t} - {d} * {_constant('4095', split_width)}) AS `__low_{field}`")
    return ", ".join(expressions)


def _part(value: float) -> float:
    # The parts use at most 13 significant bits. Rounding to 15 recovers
    # the exact binary value from its six-digit decimal representation.
    fraction, exponent = math.frexp(value)
    return math.ldexp(round(fraction * 32768), exponent - 15)


def decode_vector(row: dict[str, Any], field: str) -> None:
    low = f"__low_{field}"
    value = row.get(field)
    if low not in row:
        if isinstance(value, str | bytes):
            row[field] = json.loads(value)
        return
    remainder = row.pop(low)
    if value is None and remainder is None:
        return
    if value is None or remainder is None:
        raise StorageSchemaMismatchError("Incomplete OceanBase vector projection")
    row[field] = [
        _part(d) * 4096 + _part(r)
        for d, r in zip(json.loads(value), json.loads(remainder), strict=True)
    ]
