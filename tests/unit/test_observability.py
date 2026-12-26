"""Durable operation observation must be bounded and non-owning."""

from __future__ import annotations

from aimlab.sag.observability import (
    EngineEvent,
    OperationEvent,
    SearchEvent,
    notify_engine_observer,
)


def _event() -> OperationEvent:
    return OperationEvent(
        kind="completed",
        operation_type="process_source",
        checkpoint="ready",
        status="succeeded",
        duration_seconds=0.25,
        attempts=1,
    )


async def test_engine_observer_failure_never_changes_business_result() -> None:
    def broken(_event: EngineEvent) -> None:
        raise RuntimeError("telemetry backend unavailable")

    await notify_engine_observer(broken, _event())


async def test_async_engine_observer_is_awaited_for_both_event_families() -> None:
    observed: list[EngineEvent] = []

    async def observe(event: EngineEvent) -> None:
        observed.append(event)

    operation_event = _event()
    search_event = SearchEvent(
        outcome="cursor_expired",
        strategy="vector",
        return_type="chunk",
        paged=True,
        resumed=True,
        duration_seconds=0.1,
        result_count=0,
    )
    await notify_engine_observer(observe, operation_event)
    await notify_engine_observer(observe, search_event)

    assert observed == [operation_event, search_event]


def test_custom_search_strategy_is_collapsed_before_observation() -> None:
    from aimlab.sag.observability import SearchStrategyMetric

    assert SearchStrategyMetric.from_strategy("tenant-defined-strategy") == "custom"
