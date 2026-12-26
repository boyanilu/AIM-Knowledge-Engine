"""Database-authoritative UTC clock for cross-process durable state."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select

from aimlab.sag.exceptions import DatabaseError


async def database_utcnow(session: Any) -> datetime:
    """Return the current database time as naive UTC for SAG timestamp columns."""

    # PostgreSQL CURRENT_TIMESTAMP is fixed at transaction start. A transaction
    # may wait on a fence or span a vector write, so leases need the live clock.
    clock = (
        func.clock_timestamp()
        if session.get_bind().dialect.name == "postgresql"
        else func.current_timestamp()
    )
    value = await session.scalar(select(clock))
    if not isinstance(value, datetime):
        raise DatabaseError("database did not return a datetime for its UTC clock")
    if value.tzinfo is not None and value.utcoffset() is not None:
        return value.astimezone(UTC).replace(tzinfo=None)
    return value


__all__ = ["database_utcnow"]
