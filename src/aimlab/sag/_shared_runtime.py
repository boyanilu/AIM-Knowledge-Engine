"""Opt-in resource sharing for applications with multiple source handles."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from aimlab.sag.core import resources
from aimlab.sag.core.adapters import AdapterRegistry
from aimlab.sag.exceptions import ConfigError, StateError
from aimlab.sag.runtime import RuntimeGovernor

if TYPE_CHECKING:
    from aimlab.sag.config import EngineConfig
    from aimlab.sag.engine import DataEngine
    from aimlab.sag.guard.ports import ContentGuard
    from aimlab.sag.observability import EngineObserver


def _guard_instance(config: EngineConfig) -> ContentGuard | None:
    if config.guard is None or isinstance(config.guard.provider, str):
        return None
    return config.guard.provider


def _copy_config(config: EngineConfig) -> EngineConfig:
    # A directly supplied guard is a live plugin and can own locks. Only copy its settings.
    guard = _guard_instance(config)
    if guard is None:
        return config.model_copy(deep=True)
    return deepcopy(config, {id(guard): guard})


class EngineRuntime:
    """Own one configuration's pools, models, adapter factories and concurrency budget.

    Bind a handle per source and close it after its last operation. Handles retain independent
    search, extraction, operation and observer state. The last handle closes the shared clients.
    A runtime can be reused until aclose() stops new admissions and drains all existing handles.
    """

    def __init__(self, config: EngineConfig, *, adapters: AdapterRegistry | None = None) -> None:
        self._config = _copy_config(config)
        self._adapters = adapters.copy() if adapters is not None else AdapterRegistry()
        self._governor = RuntimeGovernor(self._config.runtime_limits)
        self._lock = asyncio.Lock()
        self._idle = asyncio.Event()
        self._idle.set()
        self._views: dict[str, resources.ResourceContainer] = {}
        self._cleanup = AsyncExitStack()
        self._leases = 0
        self._closed = False
        self._schema_ready = False

    def matches(self, config: EngineConfig) -> bool:
        """Allow prompt overrides only when the physical analyzer stays unchanged."""
        if self._closed or _guard_instance(self._config) is not _guard_instance(config):
            return False
        if (
            self._config.vector is not None
            and self._config.vector.provider in resources.LANGUAGE_AWARE_INDEXES
            and getattr(self._config.vector, "index_language", None) is None
        ):
            return self._config == config
        return self._config == config.model_copy(update={"language": self._config.language})

    def bind(
        self,
        data_source_id: str | None = None,
        *,
        language: Literal["zh", "en"] | None = None,
        health_check: bool = True,
        observer: EngineObserver | None = None,
    ) -> DataEngine:
        """Create an unstarted handle. Use async with, or pair start() with aclose()."""
        from aimlab.sag.engine import DataEngine

        if self._closed:
            raise StateError("EngineRuntime is closed")
        if language is not None and language not in ("zh", "en"):
            raise ConfigError("Unsupported prompt language")
        config = _copy_config(self._config)
        if language is not None:
            config.language = language
        if not self.matches(config):
            raise ConfigError("This vector backend requires a separate runtime for each language")
        return DataEngine(
            config, data_source_id, health_check=health_check, observer=observer, _runtime=self
        )

    async def _acquire(self, config: EngineConfig) -> resources.ResourceContainer:
        async with self._lock:
            if self._closed:
                raise StateError("EngineRuntime is closed")
            if not self.matches(config):
                raise ConfigError("Bound engine configuration changed")
            language = config.language
            if not self._views:
                container = resources.build_container(
                    config, governor=self._governor, adapters=self._adapters
                )
                self._views[language] = container
                self._cleanup.push_async_callback(container.aclose)
            elif language not in self._views:
                from aimlab.sag.core.prompt.manager import PromptManager

                base = next(iter(self._views.values()))
                prompts = PromptManager(language=language)
                # Rerank templates depend on language, but share the same admission budget.
                rerank = resources._build_rerank(config, prompts, self._governor, self._adapters)
                if rerank is not None:
                    self._cleanup.push_async_callback(rerank.close)
                self._views[language] = replace(base, prompts=prompts, rerank=rerank)
            self._idle.clear()
            self._leases += 1
            return self._views[language]

    async def _initialize_schema(self, engine: DataEngine, *, explicit_init: bool) -> None:
        async with self._lock:
            if not self._schema_ready or explicit_init:
                self._schema_ready = False
                await engine._initialize_storage_schema(explicit_init=explicit_init)
                self._schema_ready = True

    async def _release(self) -> None:
        async with self._lock:
            self._leases -= 1
            if self._leases:
                return
            self._views.clear()
            self._schema_ready = False
            try:
                await self._cleanup.aclose()
            finally:
                self._idle.set()

    async def aclose(self) -> None:
        """Prevent new handles from starting and wait for started handles to close."""
        self._closed = True
        await self._idle.wait()
