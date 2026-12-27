"""Inspect the default built-in search plans without opening models or databases."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from aimlab.sag.core.adapters import Capability, VectorStore, registry
from aimlab.sag.exceptions import InvalidInputError


def search_capabilities(
    vector: VectorStore | str, *, jev: bool, rerank: bool
) -> frozenset[Capability]:
    """Combine the current vector capabilities with services provided by DataEngine."""
    if isinstance(vector, str):
        provider = "es" if vector == "elasticsearch" else vector
        declared = registry.capabilities("vector", provider)
    else:
        declared = vector.capabilities
    capabilities = {Capability.GRAPH_RELATION_LOOKUP, Capability.LLM_STRUCTURED_OUTPUT, *declared}
    if jev:
        capabilities.add(Capability.JEV)
    if rerank:
        capabilities.add(Capability.RERANK)
    return frozenset(capabilities)


@lru_cache(maxsize=32)
def _missing_capabilities(
    available: frozenset[Capability], storage_mode: Literal["normal", "lite"]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    from aimlab.sag.modules.search.catalog import builtin_executor_requirements
    from aimlab.sag.modules.search.planning import SearchPlanResolver
    from aimlab.sag.modules.search.registry import SearchProfileRegistry
    from aimlab.sag.pipeline import SearchOptions

    profiles = SearchProfileRegistry.with_builtins()
    resolver = SearchPlanResolver(profiles)
    result: list[tuple[str, tuple[str, ...]]] = []
    for name in profiles.names():
        plan = resolver.resolve(SearchOptions(strategy=name, return_type="chunk"))
        if storage_mode == "lite" and plan.resolved_strategy == "vector":
            result.append((name, ("search_strategy_unavailable_in_storage_mode",)))
            continue
        required = plan.required_capabilities | builtin_executor_requirements(
            plan, lexical_available=Capability.LEXICAL_SEARCH in available
        )
        result.append((name, tuple(sorted(cap.value for cap in required - available))))
    return tuple(result)


def available_strategies(
    vector: VectorStore | str,
    *,
    jev: bool = False,
    rerank: bool = False,
    storage_mode: Literal["normal", "lite"] = "normal",
) -> dict[str, tuple[str, ...]]:
    """Map built-in strategy names to missing capabilities for a default chunk search.

    An empty tuple means the plan is available. The provider name gives an offline
    preview. For backends with deployment-specific capabilities, pass the running
    engine's `resources.vector` instead. Service flags describe configuration, not
    network health. Custom profiles and per-request overrides are checked at search time.
    """
    if storage_mode not in ("normal", "lite"):
        raise InvalidInputError(f"Unknown storage mode: {storage_mode!r}")
    available = search_capabilities(vector, jev=jev, rerank=rerank)
    return dict(_missing_capabilities(available, storage_mode))
