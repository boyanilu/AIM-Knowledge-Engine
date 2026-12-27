from __future__ import annotations

import pytest

from aimlab.sag.exceptions import InvalidInputError
from aimlab.sag.utils.retry import retry_async


@pytest.mark.asyncio
async def test_zero_retries_still_executes_once() -> None:
    calls = 0

    async def operation() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    assert await retry_async(operation, max_retries=0) == "ok"
    assert calls == 1


@pytest.mark.asyncio
async def test_retry_count_means_additional_attempts() -> None:
    calls = 0

    async def operation() -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("temporary")

    with pytest.raises(RuntimeError, match="temporary"):
        await retry_async(
            operation,
            max_retries=2,
            base_delay=0,
            retryable_exceptions=(RuntimeError,),
        )

    assert calls == 3


@pytest.mark.asyncio
async def test_negative_retry_count_is_rejected_before_execution() -> None:
    calls = 0

    async def operation() -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(InvalidInputError, match="不能小于 0"):
        await retry_async(operation, max_retries=-1)

    assert calls == 0
