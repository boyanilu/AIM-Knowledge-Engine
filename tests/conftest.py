"""Shared assertions for durable operations."""

from datetime import UTC

import pytest


@pytest.fixture
def committed_receipt():
    """Check the initial receipt and capture the exact state required on replay."""

    async def read(engine, receipt):
        stored = await engine.get_operation_status(receipt.operation_id)
        assert stored is not None
        if stored.updated_at != receipt.updated_at:
            # SAG 0.15.0 builds the receipt before commit. When the assigned
            # timestamp equals the existing value, SQLAlchemy can emit
            # updated_time=CURRENT_TIMESTAMP and SQLite may tick at flush.
            from aimlab.sag.db.clock import database_utcnow

            async with engine._session_factory() as session:
                assert session.get_bind().dialect.name == "sqlite"
                now = (await database_utcnow(session)).replace(tzinfo=UTC)
            assert receipt.updated_at.microsecond == stored.updated_at.microsecond == 0
            assert receipt.created_at <= receipt.updated_at < stored.updated_at <= now
            receipt = receipt.model_copy(update={"updated_at": stored.updated_at})
        assert stored == receipt
        return stored

    return read
