"""搜索能力门禁测试：能力集合如实反映配置/后端，Plan 阶段拦截缺失能力。

对应方案 search-capability-precheck.md：
- rerank 未配置 → 不声明 RERANK → rerank 策略 Plan 阶段结构化报错（可 fallback）；
- 无词法后端上 LLM 实体抽取的动态 BM25 降级路径进入保守预检查；
- `_derive_search_capabilities` 推导正确。
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest

from aimlab.sag import available_strategies
from aimlab.sag.config import EmbeddingConfig, EngineConfig, LLMConfig, RerankConfig
from aimlab.sag.core.adapters import Capability, registry
from aimlab.sag.engine import _derive_search_capabilities
from aimlab.sag.modules.search.catalog import _production_capabilities, builtin_executor_specs
from aimlab.sag.modules.search.orchestrator import SearchOrchestrator
from aimlab.sag.modules.search.planning import SearchPlanResolver
from aimlab.sag.modules.search.registry import (
    SearchExecutorRegistry,
    SearchProfileRegistry,
)
from aimlab.sag.pipeline import (
    EntityRecallOptions,
    MissingSearchCapabilityError,
    QueryProcessingOptions,
    RecallOptions,
    SearchOptions,
    SearchRequest,
    SearchResult,
    SearchScope,
    StageInputError,
)

LANCEDB_LIKE = frozenset(
    {Capability.VECTOR_KNN, Capability.FILTERED_KNN, Capability.LEXICAL_SEARCH}
)
PGVECTOR_LIKE = frozenset({Capability.VECTOR_KNN, Capability.FILTERED_KNN})
# 引擎恒声明的两项（_derive_search_capabilities 中的 GRAPH_RELATION_LOOKUP /
# LLM_STRUCTURED_OUTPUT）；测试的 available 集合应模拟真实推导结果。
ALWAYS = frozenset({Capability.GRAPH_RELATION_LOOKUP, Capability.LLM_STRUCTURED_OUTPUT})


class CountingExecutor:
    """空实现 executor，记录是否被触碰——能力门必须在执行前拦截。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    async def execute(self, request: Any, plan: Any) -> SearchResult:
        self.calls += 1
        return SearchResult(query=request.query, original_query=request.query)


def _build_executors(
    available_capabilities: frozenset[Capability],
) -> tuple[SearchExecutorRegistry, dict[str, CountingExecutor]]:
    """用真实 builtin specs（保留 production 的动态能力 resolver），executor 换成计数实现。"""

    class _Searcher:
        repositories = object()
        _vector_searcher = object()

    searcher = _Searcher()
    specs = builtin_executor_specs(
        session_factory=object(),
        repositories=searcher.repositories,
        vector_searcher=searcher._vector_searcher,
        embedding=object(),
        llm=object(),
        rerank=object(),
        prompts=object(),
        available_capabilities=available_capabilities,
    )
    executors = SearchExecutorRegistry()
    tracking: dict[str, CountingExecutor] = {}
    for spec in specs:
        executor = CountingExecutor(spec.name)
        tracking[spec.name] = executor
        executors.register(
            dataclasses.replace(spec, executor=executor),
            replace=True,
        )
    return executors, tracking


def _orchestrator(
    available: frozenset[Capability],
    available_capabilities: frozenset[Capability],
) -> tuple[SearchOrchestrator, dict[str, CountingExecutor]]:
    executors, tracking = _build_executors(available_capabilities)
    orchestrator = SearchOrchestrator(
        profiles=SearchProfileRegistry.with_builtins(),
        executors=executors,
        available_capabilities=available,
    )
    return orchestrator, tracking


def _request(**options: Any) -> SearchRequest:
    return SearchRequest(
        query="q",
        scope=SearchScope(data_source_ids=("ds",)),
        options=SearchOptions(**options),
    )


async def test_missing_rerank_rejected_at_plan_stage() -> None:
    orchestrator, tracking = _orchestrator(
        available=LANCEDB_LIKE | ALWAYS, available_capabilities=LANCEDB_LIKE
    )
    with pytest.raises(MissingSearchCapabilityError) as exc_info:
        await orchestrator.search(_request(strategy="pruned_expand_rerank", return_type="chunk"))
    assert exc_info.value.code == "missing_search_capability:rerank"
    assert "RERANK_MODEL" in exc_info.value.message
    assert tracking["production"].calls == 0


@pytest.mark.parametrize("provider", ["lancedb", "es", "pgvector", "oceanbase"])
@pytest.mark.parametrize("mode", ["normal", "lite"])
async def test_available_strategies_matches_real_builtin_gate(provider, mode) -> None:
    vector = registry.create_vector_store(provider)
    available = vector.capabilities | ALWAYS
    executors, _ = _build_executors(available)
    profiles = SearchProfileRegistry.with_builtins()
    orchestrator = SearchOrchestrator(
        profiles=profiles,
        executors=executors,
        available_capabilities=available,
        storage_mode=mode,
    )
    report = available_strategies(vector, storage_mode=mode)
    assert report == available_strategies(provider, storage_mode=mode)
    assert set(report) == set(profiles.names())
    for name, missing in report.items():
        request = _request(strategy=name, return_type="chunk")
        if not missing:
            assert (await orchestrator.search(request)).stats["strategy"]["resolved"] == name
        elif name == "vector" and mode == "lite":
            with pytest.raises(StageInputError) as unsupported:
                await orchestrator.search(request)
            assert missing == (unsupported.value.code,)
        else:
            with pytest.raises(MissingSearchCapabilityError) as absent:
                await orchestrator.search(request)
            assert absent.value.code == f"missing_search_capability:{','.join(missing)}"


def test_available_strategies_tracks_runtime_capabilities_and_model_configuration():
    vector = SimpleNamespace(capabilities=PGVECTOR_LIKE)
    assert available_strategies(vector)["full_expand"] == ("lexical_search",)
    vector.capabilities = LANCEDB_LIKE
    report = available_strategies(vector)
    assert not report["full_expand"]
    assert report["pruned_expand_jev"] == ("jev",)
    assert report["pruned_expand_rerank"] == ("rerank",)
    report.clear()
    assert not any(available_strategies(vector, jev=True, rerank=True).values())
    assert available_strategies(vector)["pruned_expand_jev"] == ("jev",)


async def test_configured_rerank_passes_gate() -> None:
    available = LANCEDB_LIKE | ALWAYS | {Capability.RERANK}
    orchestrator, tracking = _orchestrator(available=available, available_capabilities=LANCEDB_LIKE)
    result = await orchestrator.search(
        _request(strategy="pruned_expand_rerank", return_type="chunk")
    )
    assert tracking["production"].calls == 1
    assert result.stats["strategy"]["resolved"] == "pruned_expand_rerank"


async def test_missing_jev_rejected_at_plan_stage() -> None:
    # JEV 能力只在 config.jev 配置时声明;未配置时 pruned_expand_jev 在计划期
    # 结构化报错,executor 不被触碰。
    orchestrator, tracking = _orchestrator(
        available=LANCEDB_LIKE | ALWAYS, available_capabilities=LANCEDB_LIKE
    )
    with pytest.raises(MissingSearchCapabilityError) as exc_info:
        await orchestrator.search(_request(strategy="pruned_expand_jev", return_type="chunk"))
    assert exc_info.value.code == "missing_search_capability:jev"
    assert tracking["production"].calls == 0


async def test_configured_jev_passes_gate() -> None:
    available = LANCEDB_LIKE | ALWAYS | {Capability.JEV}
    orchestrator, tracking = _orchestrator(available=available, available_capabilities=LANCEDB_LIKE)
    result = await orchestrator.search(_request(strategy="pruned_expand_jev", return_type="chunk"))
    assert tracking["production"].calls == 1
    assert result.stats["strategy"]["resolved"] == "pruned_expand_jev"


async def test_missing_rerank_falls_back_to_capable_strategy() -> None:
    orchestrator, _ = _orchestrator(
        available=LANCEDB_LIKE | ALWAYS, available_capabilities=LANCEDB_LIKE
    )
    result = await orchestrator.search(
        _request(
            strategy="pruned_expand_rerank",
            fallback_strategy="vector",
            return_type="chunk",
        )
    )
    strategy = result.stats["strategy"]
    assert strategy["resolved"] == "vector"
    assert strategy["fallback_reason"] == "missing_search_capability:rerank"


async def test_fallback_target_missing_capability_raises() -> None:
    # fallback 到 vector 但能力集合缺 FILTERED_KNN：降级目标也过不了预检查 → 结构化报错。
    orchestrator, _ = _orchestrator(
        available=frozenset({Capability.VECTOR_KNN}), available_capabilities=LANCEDB_LIKE
    )
    with pytest.raises(MissingSearchCapabilityError):
        await orchestrator.search(
            _request(
                strategy="pruned_expand_rerank",
                fallback_strategy="vector",
                return_type="chunk",
            )
        )


async def test_lexical_fallback_risk_rejected_on_lexicalless_backend() -> None:
    # pgvector 形态：entity_extraction="llm" + 实体召回开 → 动态 BM25 降级路径无保障。
    orchestrator, tracking = _orchestrator(
        available=PGVECTOR_LIKE | ALWAYS,
        available_capabilities=PGVECTOR_LIKE,
    )
    with pytest.raises(MissingSearchCapabilityError) as exc_info:
        await orchestrator.search(
            _request(
                strategy="pruned_expand_llm",
                return_type="chunk",
                query=QueryProcessingOptions(entity_extraction="llm"),
                recall=RecallOptions(entity=EntityRecallOptions(top_k=10)),
            )
        )
    assert exc_info.value.code == "missing_search_capability:lexical_search"
    assert tracking["production"].calls == 0


async def test_lexical_fallback_risk_falls_back_on_lexicalless_backend() -> None:
    # pruned_expand_llm 默认开实体召回（entity.top_k=15）+ entity_extraction="llm"，
    # 在无词法后端上因降级风险被拒；fallback 到 vector（不带请求级 override，
    # vector profile 不允许 llm 抽取选项）。
    orchestrator, _ = _orchestrator(
        available=PGVECTOR_LIKE | ALWAYS,
        available_capabilities=PGVECTOR_LIKE,
    )
    result = await orchestrator.search(
        _request(
            strategy="pruned_expand_llm",
            fallback_strategy="vector",
            return_type="chunk",
        )
    )
    assert result.stats["strategy"]["resolved"] == "vector"
    assert "lexical_search" in str(result.stats["strategy"]["fallback_reason"])


async def test_lexical_backend_keeps_llm_entity_recall_unchanged() -> None:
    # LanceDB 形态：词法可用 → 同样 plan 不追加依赖，正常执行（不封死 pgvector 上
    # 本可运行的路径的镜像验证：词法在场时放行）。
    available = LANCEDB_LIKE | ALWAYS
    orchestrator, tracking = _orchestrator(available=available, available_capabilities=LANCEDB_LIKE)
    result = await orchestrator.search(
        _request(
            strategy="pruned_expand_llm",
            return_type="chunk",
            query=QueryProcessingOptions(entity_extraction="llm"),
            recall=RecallOptions(entity=EntityRecallOptions(top_k=10)),
        )
    )
    assert tracking["production"].calls == 1
    assert result.stats["strategy"]["resolved"] == "pruned_expand_llm"


def test_production_capability_resolver_lexical_gate() -> None:
    """直接测 _production_capabilities 的保守声明方向。"""
    resolver = SearchPlanResolver(SearchProfileRegistry.with_builtins())

    def _caps(
        entity_extraction: str,
        *,
        lexical_available: bool,
        recall: RecallOptions | None = None,
    ) -> frozenset[Capability]:
        plan = resolver.resolve(
            SearchOptions(
                strategy="pruned_expand_llm",
                query=QueryProcessingOptions(entity_extraction=entity_extraction),
                recall=recall
                if recall is not None
                else RecallOptions(entity=EntityRecallOptions(top_k=10)),
            )
        )
        return _production_capabilities(plan, lexical_available=lexical_available)

    # 词法可用：llm/rewrite 抽取不追加 LEXICAL_SEARCH（disabled 静态走 BM25 除外——
    # 那是原有逻辑）。
    assert Capability.LEXICAL_SEARCH not in _caps("llm", lexical_available=True)
    assert Capability.LEXICAL_SEARCH not in _caps("rewrite", lexical_available=True)
    assert Capability.LEXICAL_SEARCH in _caps("disabled", lexical_available=True)

    # 词法不可用：llm/rewrite 因动态降级风险被保守声明；disabled 本就静态需要。
    assert Capability.LEXICAL_SEARCH in _caps("llm", lexical_available=False)
    assert Capability.LEXICAL_SEARCH in _caps("rewrite", lexical_available=False)

    # 实体召回关闭（enabled=False）时，llm 抽取不再有词法依赖——LLM 抽到实体走向量，
    # 无实体召回也不触发 BM25。
    no_recall = RecallOptions(entity=EntityRecallOptions(enabled=False))
    assert Capability.LEXICAL_SEARCH not in _caps("llm", lexical_available=False, recall=no_recall)


def test_derive_search_capabilities_matrix() -> None:
    class _FakeVector:
        capabilities = LANCEDB_LIKE

    class _FakeResources:
        vector = _FakeVector()

    def _config(rerank: RerankConfig | None) -> EngineConfig:
        return EngineConfig(
            storage_mode="normal",
            llm=LLMConfig(api_key="k", model="m"),
            embedding=EmbeddingConfig(model="e"),
            rerank=(
                rerank.model_copy(update={"base_url": "https://rerank.test"})
                if rerank is not None
                else None
            ),
        )

    derived = _derive_search_capabilities(_config(None), _FakeResources())
    assert Capability.RERANK not in derived
    assert Capability.LEXICAL_SEARCH in derived
    assert Capability.GRAPH_RELATION_LOOKUP in derived
    assert Capability.LLM_STRUCTURED_OUTPUT in derived

    derived = _derive_search_capabilities(_config(RerankConfig(model="r")), _FakeResources())
    assert Capability.RERANK in derived
