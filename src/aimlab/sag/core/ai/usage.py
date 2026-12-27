"""Request-local usage reporting for durable extraction, without shared client state."""

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter

from aimlab.sag.core.ai.models import LLMResponse

UsageReporter = Callable[[dict[str, int] | None], Awaitable[None]]
_reporter: ContextVar[UsageReporter | None] = ContextVar("sag_usage_reporter", default=None)


@asynccontextmanager
async def report_llm_usage(reporter: UsageReporter | None) -> AsyncIterator[None]:
    token = _reporter.set(reporter)
    try:
        yield
    finally:
        _reporter.reset(token)


async def record_llm_usage(response: LLMResponse | None) -> None:
    reporter = _reporter.get()
    if reporter is not None:
        usage = response.usage if response is not None else None
        # Providers currently normalize missing usage to zero. Treat that as
        # unknown, rather than certifying an incomplete bill as zero consumption.
        await reporter(usage.model_dump() if usage is not None and usage.total_tokens > 0 else None)


@dataclass
class EmbeddingTiming:
    """Union of active adapter call intervals, so concurrent calls are not double counted."""

    seconds: float = 0.0
    active: int = 0
    started_at: float = 0.0

    def begin(self) -> None:
        if self.active == 0:
            self.started_at = perf_counter()
        self.active += 1

    def end(self) -> None:
        self.active -= 1
        if self.active == 0:
            self.seconds += perf_counter() - self.started_at


_embedding_timing: ContextVar[EmbeddingTiming | None] = ContextVar(
    "sag_embedding_timing", default=None
)


@contextmanager
def capture_embedding_timing() -> Iterator[EmbeddingTiming]:
    timing = EmbeddingTiming()
    token = _embedding_timing.set(timing)
    try:
        yield timing
    finally:
        _embedding_timing.reset(token)


@contextmanager
def measure_embedding_call() -> Iterator[None]:
    timing = _embedding_timing.get()
    if timing is not None:
        timing.begin()
    try:
        yield
    finally:
        if timing is not None:
            timing.end()
