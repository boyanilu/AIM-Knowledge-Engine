from __future__ import annotations

import hashlib
import json

import pytest

from aimlab.sag.core.adapters import Capability
from aimlab.sag.exceptions import StateError, ValidationError
from aimlab.sag.modules.search.catalog import builtin_executor_specs
from aimlab.sag.modules.search.orchestrator import SearchOrchestrator
from aimlab.sag.modules.search.planning import SearchPlanResolver
from aimlab.sag.modules.search.registry import (
    SearchExecutorRegistry,
    SearchExecutorSpec,
    SearchProfileRegistry,
)
from aimlab.sag.pipeline import (
    GraphSearchOptions,
    MissingSearchCapabilityError,
    RankingOptions,
    RecallOptions,
    SearchHit,
    SearchOptions,
    SearchOutputOptions,
    SearchPlanError,
    SearchRequest,
    SearchResult,
    SearchScope,
    SelectionOptions,
)


def _resolver() -> SearchPlanResolver:
    return SearchPlanResolver(SearchProfileRegistry.with_builtins())


def test_builtin_profile_names_replace_old_dispatch_names() -> None:
    registry = SearchProfileRegistry.with_builtins()
    assert registry.names() == (
        "atomic",
        "full_expand",
        "pruned_expand_jev",
        "pruned_expand_llm",
        "pruned_expand_rerank",
        "pruned_expand_rff",
        "vector",
    )
    for old_name in ("multi", "multi1", "hopllm", "multi_es"):
        with pytest.raises(Exception, match="未知搜索策略"):
            registry.get(old_name)


def test_production_profiles_match_host_baselines() -> None:
    resolver = _resolver()

    precise = resolver.resolve(SearchOptions(strategy="pruned_expand_llm"))
    assert precise.graph.enabled is True
    assert precise.graph.max_hops == 1
    assert precise.ranking.method == "llm"
    assert precise.selection.enabled is False

    rerank_precise = resolver.resolve(SearchOptions(strategy="pruned_expand_rerank"))
    assert rerank_precise.graph.enabled is True
    assert rerank_precise.graph.max_hops == 1
    assert rerank_precise.ranking.method == "rerank"
    assert rerank_precise.selection.enabled is False

    fast = resolver.resolve(SearchOptions(strategy="pruned_expand_rff"))
    assert fast.graph.enabled is True
    assert fast.graph.max_hops == 1
    assert fast.ranking.method == "rrf"
    assert fast.selection.enabled is False

    jev = resolver.resolve(SearchOptions(strategy="pruned_expand_jev"))
    assert jev.ranking.method == "jev"
    # JEV 超时默认报错,不能把未完成精排的粗排结果当作成功返回。
    assert jev.ranking.on_timeout == "error"
    # 必须显式给出上限:None 会让 _jev_rank 里的 wait_for 无限等待。
    assert jev.ranking.timeout_seconds == 30.0


def test_atomic_and_full_expand_profile_defaults_are_explicit() -> None:
    atomic = _resolver().resolve(SearchOptions(strategy="atomic"))
    benchmark = _resolver().resolve(SearchOptions(strategy="full_expand"))

    assert atomic.query.rewrite is False
    assert benchmark.query.rewrite is False
    assert atomic.selection.include_selection_rationale is False
    assert benchmark.selection.include_selection_rationale is False
    assert benchmark.ranking.llm_include_thought_process is False
    assert benchmark.ranking.llm_prompt_name == "select_useful_relations_local"


def test_plan_fingerprint_canonicalizes_capability_order() -> None:
    plan = _resolver().resolve(SearchOptions(strategy="pruned_expand_llm"))
    document = plan.model_dump(mode="json")
    document["required_capabilities"] = sorted(
        capability.value for capability in plan.required_capabilities
    )
    expected = hashlib.sha256(
        json.dumps(
            document,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    assert plan.fingerprint == expected


def test_profile_defaults_can_be_overridden_with_typed_options() -> None:
    plan = _resolver().resolve(
        SearchOptions(
            strategy="pruned_expand_llm",
            graph=GraphSearchOptions(enabled=False),
            ranking=RankingOptions(score_threshold=0.6),
        )
    )
    assert plan.graph.enabled is False
    assert plan.graph.max_hops == 0
    assert plan.ranking.method == "llm"
    assert plan.ranking.score_threshold == 0.6


def test_graph_computation_and_graph_output_are_independent() -> None:
    precise = _resolver().resolve(
        SearchOptions(
            strategy="pruned_expand_llm",
            output=SearchOutputOptions(return_graph=False),
        )
    )
    assert precise.graph.enabled is True
    assert precise.output.return_graph is False

    fast = _resolver().resolve(
        SearchOptions(
            strategy="pruned_expand_rff",
            graph=GraphSearchOptions(enabled=False),
            output=SearchOutputOptions(return_graph=True),
        )
    )
    assert fast.graph.enabled is False
    assert fast.output.return_graph is True


def test_return_paths_requires_graph_output() -> None:
    with pytest.raises(ValidationError):
        SearchOptions(
            strategy="pruned_expand_llm",
            graph=GraphSearchOptions(enabled=True, max_hops=1),
            output=SearchOutputOptions(return_paths=True),
        )

    options = SearchOptions(
        strategy="pruned_expand_llm",
        graph=GraphSearchOptions(enabled=True, max_hops=1),
        output=SearchOutputOptions(return_graph=True, return_paths=True),
    )
    assert options.output.return_paths is True


def test_profile_default_can_enable_paths_with_graph_output() -> None:
    profiles = SearchProfileRegistry.with_builtins()
    profiles.register(
        profiles.get("pruned_expand_llm").model_copy(
            update={
                "name": "host_paths",
                "output": SearchOutputOptions(return_graph=True, return_paths=True),
            }
        )
    )

    plan = SearchPlanResolver(profiles).resolve(SearchOptions(strategy="host_paths"))
    assert plan.output.return_graph is True
    assert plan.output.return_paths is True


def test_unset_request_fields_preserve_host_profile_defaults() -> None:
    profiles = SearchProfileRegistry.with_builtins()
    profiles.register(
        profiles.get("pruned_expand_llm").model_copy(
            update={
                "name": "host_defaults",
                "output": SearchOutputOptions(return_graph=True),
            }
        )
    )
    resolver = SearchPlanResolver(profiles)

    inherited = resolver.resolve(SearchOptions(strategy="host_defaults"))
    overridden = resolver.resolve(
        SearchOptions(
            strategy="host_defaults",
            output=SearchOutputOptions(return_graph=False),
        )
    )

    assert inherited.output.return_graph is True
    assert overridden.output.return_graph is False


def test_fast_profile_rejects_selection_llm() -> None:
    with pytest.raises(SearchPlanError, match="selection.enabled"):
        _resolver().resolve(
            SearchOptions(
                strategy="pruned_expand_rff",
                selection=SelectionOptions(enabled=True),
            )
        )


def test_selection_requires_llm_ranking_and_a_supported_output() -> None:
    with pytest.raises(SearchPlanError, match="selection.enabled"):
        _resolver().resolve(
            SearchOptions(
                strategy="pruned_expand_llm",
                ranking=RankingOptions(method="vector"),
                selection=SelectionOptions(enabled=True, custom_prompt="Choose one."),
            )
        )
    with pytest.raises(SearchPlanError, match="selection.include_selection_rationale"):
        _resolver().resolve(
            SearchOptions(
                strategy="pruned_expand_llm",
                selection=SelectionOptions(enabled=True, include_selection_rationale=True),
            )
        )


def test_precise_profile_allows_explicit_selection_llm() -> None:
    plan = _resolver().resolve(
        SearchOptions(
            strategy="pruned_expand_llm",
            selection=SelectionOptions(
                enabled=True,
                custom_prompt="只返回直接回答问题的事项。",
            ),
        )
    )
    assert plan.selection.enabled is True
    assert Capability.LLM_STRUCTURED_OUTPUT in plan.required_capabilities


async def test_capability_fallback_is_explicit_and_recorded() -> None:
    class EmptyExecutor:
        async def execute(self, request, plan):
            return SearchResult(query=request.query, original_query=request.query)

    local_vector = frozenset({Capability.VECTOR_KNN, Capability.FILTERED_KNN})
    executors = SearchExecutorRegistry()
    executors.register(
        SearchExecutorSpec(name="production", executor=EmptyExecutor(), supports_paths=True)
    )
    executors.register(
        SearchExecutorSpec(
            name="vector",
            executor=EmptyExecutor(),
            supported_return_types=frozenset({"chunk"}),
            supported_ranking_methods=frozenset({"vector"}),
            supports_graph=False,
            supports_graph_output=False,
            supports_paths=False,
        )
    )
    orchestrator = SearchOrchestrator(
        profiles=SearchProfileRegistry.with_builtins(),
        executors=executors,
        available_capabilities=local_vector,
    )
    request = SearchRequest(
        query="q",
        scope=SearchScope(data_source_ids=("ds",)),
        options=SearchOptions(
            strategy="pruned_expand_llm",
            fallback_strategy="vector",
            return_type="chunk",
        ),
    )
    result = await orchestrator.search(request)
    strategy = result.stats["strategy"]
    assert strategy["requested"] == "pruned_expand_llm"
    assert strategy["resolved"] == "vector"
    assert strategy["fallback_reason"]

    with pytest.raises(MissingSearchCapabilityError):
        await orchestrator.search(
            request.model_copy(
                update={
                    "options": SearchOptions(
                        strategy="pruned_expand_llm",
                        return_type="chunk",
                    )
                }
            )
        )


def test_search_options_remove_untyped_parameter_bag_and_old_top_level_graph_fields() -> None:
    with pytest.raises(ValidationError, match="strategy_options"):
        SearchOptions(strategy="full_expand", strategy_options={})  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="max_hops"):
        SearchOptions(strategy="full_expand", max_hops=2)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="return_graph"):
        SearchOptions(strategy="full_expand", return_graph=True)  # type: ignore[call-arg]


def test_profile_registry_is_instance_local() -> None:
    first = SearchProfileRegistry.with_builtins()
    second = SearchProfileRegistry.with_builtins()
    first.register(first.get("vector").model_copy(update={"name": "host_production"}))
    assert "host_production" in first.names()
    assert "host_production" not in second.names()


def test_executor_catalog_is_validated_and_frozen_after_composition() -> None:
    class EmptyExecutor:
        async def execute(self, request, plan):
            return SearchResult(query=request.query, original_query=request.query)

    profiles = SearchProfileRegistry.with_builtins()
    executors = SearchExecutorRegistry()
    for name in {str(profile.executor) for profile in profiles.values()}:
        # 与 builtin catalog 对齐：production / atomic 都声明 supports_paths，避免 policy 漂移。
        executors.register(
            SearchExecutorSpec(
                name=name,
                executor=EmptyExecutor(),
                **({"supports_paths": True} if name in {"production", "atomic"} else {}),
            )
        )

    executors.validate_profiles(profiles)
    profiles.freeze()
    executors.freeze()

    with pytest.raises(StateError, match="已冻结"):
        executors.register(SearchExecutorSpec(name="late", executor=EmptyExecutor()))
    with pytest.raises(StateError, match="已冻结"):
        profiles.register(profiles.get("vector").model_copy(update={"name": "late"}))


def test_executor_catalog_rejects_profile_with_missing_algorithm() -> None:
    profiles = SearchProfileRegistry.with_builtins()
    with pytest.raises(SearchPlanError) as raised:
        SearchExecutorRegistry().validate_profiles(profiles)
    assert raised.value.code == "search_executor_catalog_incomplete"


def test_production_registration_does_not_require_llm_or_rerank_instances() -> None:
    specs = builtin_executor_specs(
        session_factory=object(),
        repositories=object(),
        embedding=object(),
    )
    by_name = {spec.name: spec for spec in specs}
    # atomic 与 production 共享 base.py 骨架，注册条件同为 repositories + embedding。
    assert set(by_name) == {"atomic", "production"}
    assert by_name["production"].supports_paths is True
    assert by_name["atomic"].supports_paths is True


async def test_host_executor_can_be_registered_without_host_imports() -> None:
    profiles = SearchProfileRegistry.with_builtins()
    profiles.register(
        profiles.get("vector").model_copy(
            update={"name": "host_production", "executor": "host_production"}
        )
    )

    class HostExecutor:
        def __init__(self) -> None:
            self.plan = None

        async def execute(self, request, plan):
            self.plan = plan
            return SearchResult(
                query=request.query,
                original_query=request.query,
                chunks=(SearchHit(id="host-result", content="portable"),),
            )

    host = HostExecutor()
    executors = SearchExecutorRegistry()
    executors.register(SearchExecutorSpec(name="host_production", executor=host))
    orchestrator = SearchOrchestrator(profiles=profiles, executors=executors)

    result = await orchestrator.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(strategy="host_production", return_type="chunk"),
        )
    )

    assert [hit.id for hit in result.chunks] == ["host-result"]
    assert host.plan.resolved_strategy == "host_production"
    assert result.stats["strategy"]["executor"] == "host_production"
    assert result.stats["strategy"]["executor_version"] == "1"


async def test_orchestrator_uses_explicit_fallback_when_executor_is_missing() -> None:
    class VectorExecutor:
        async def execute(self, request, plan):
            return SearchResult(
                query=request.query,
                original_query=request.query,
                chunks=(SearchHit(id="fallback-result", content="portable"),),
            )

    executors = SearchExecutorRegistry()
    executors.register(SearchExecutorSpec(name="vector", executor=VectorExecutor()))
    orchestrator = SearchOrchestrator(
        profiles=SearchProfileRegistry.with_builtins(),
        executors=executors,
        available_capabilities=frozenset(Capability),
    )

    result = await orchestrator.search(
        SearchRequest(
            query="q",
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(
                strategy="pruned_expand_llm",
                fallback_strategy="vector",
                return_type="chunk",
            ),
        )
    )

    assert [hit.id for hit in result.chunks] == ["fallback-result"]
    assert result.stats["strategy"]["requested"] == "pruned_expand_llm"
    assert result.stats["strategy"]["resolved"] == "vector"
    assert result.stats["strategy"]["fallback_reason"] == "search_executor_not_registered"


async def test_lite_downgrades_entity_vector_recall_to_bm25() -> None:
    captured: list[object] = []

    class CapturingExecutor:
        async def execute(self, request, plan):
            captured.append(plan)
            return SearchResult(query=request.query, original_query=request.query)

    executors = SearchExecutorRegistry()
    executors.register(
        SearchExecutorSpec(
            name="production",
            executor=CapturingExecutor(),
            supports_paths=True,
        )
    )
    request = SearchRequest(
        query="q",
        scope=SearchScope(data_source_ids=("ds",)),
        options=SearchOptions(strategy="pruned_expand_llm"),
    )

    normal = SearchOrchestrator(
        profiles=SearchProfileRegistry.with_builtins(),
        executors=executors,
    )
    await normal.search(request)
    baseline = captured.pop()
    assert baseline.query.entity_extraction == "llm"
    assert baseline.recall.entity.top_k == 15

    lite = SearchOrchestrator(
        profiles=SearchProfileRegistry.with_builtins(),
        executors=executors,
        storage_mode="lite",
    )
    result = await lite.search(request)
    plan = captured.pop()
    assert plan.query.entity_extraction == "disabled"
    assert plan.recall.entity.top_k == 15
    assert plan.recall.entity.enabled is True
    assert result.stats["strategy"]["resolved"] == "pruned_expand_llm"
    assert (
        result.stats["strategy"]["fallback_reason"]
        == "entity_vector_recall_unavailable_in_storage_mode"
    )


def test_candidate_pool_size_validation() -> None:
    assert RecallOptions().candidate_pool_size is None
    assert RecallOptions(candidate_pool_size=0).candidate_pool_size == 0
    assert RecallOptions(candidate_pool_size=500).candidate_pool_size == 500
    with pytest.raises(ValidationError):
        RecallOptions(candidate_pool_size=150)
    with pytest.raises(ValidationError):
        RecallOptions(candidate_pool_size=3000)


def test_production_profiles_default_candidate_pool_size_500() -> None:
    resolver = _resolver()
    precise = resolver.resolve(SearchOptions(strategy="pruned_expand_rerank"))
    llm_precise = resolver.resolve(SearchOptions(strategy="pruned_expand_llm"))
    fast = resolver.resolve(SearchOptions(strategy="pruned_expand_rff"))
    assert precise.recall.candidate_pool_size == 500
    assert llm_precise.recall.candidate_pool_size == 500
    assert fast.recall.candidate_pool_size == 500
    # full_expand 整合到 production 后显式关池（candidate_pool_size=0）以对齐
    # SAG multi 的全量可达集；atomic 同样显式关池以保住原本的全量可达集语义。
    full_expand = resolver.resolve(SearchOptions(strategy="full_expand"))
    assert full_expand.recall.candidate_pool_size == 0
    assert resolver.resolve(SearchOptions(strategy="atomic")).recall.candidate_pool_size == 0
    vector = resolver.resolve(SearchOptions(strategy="vector", return_type="chunk"))
    assert vector.recall.candidate_pool_size is None


def test_candidate_pool_disabled_by_explicit_zero_overrides_profile_default() -> None:
    plan = _resolver().resolve(
        SearchOptions(
            strategy="pruned_expand_rerank",
            recall=RecallOptions(candidate_pool_size=0),
        )
    )
    assert plan.recall.candidate_pool_size == 0


def test_candidate_limit_exceeding_pool_size_is_rejected() -> None:
    with pytest.raises(SearchPlanError, match="candidate_limit"):
        _resolver().resolve(
            SearchOptions(
                strategy="pruned_expand_rerank",
                ranking=RankingOptions(candidate_limit=600),
            )
        )


def test_candidate_pool_rejected_when_policy_disallows() -> None:
    with pytest.raises(SearchPlanError, match="candidate_pool"):
        _resolver().resolve(
            SearchOptions(
                strategy="vector",
                return_type="chunk",
                recall=RecallOptions(candidate_pool_size=500),
            )
        )


def test_structured_output_mode_is_validated() -> None:
    # 合法内置模式通过
    for mode in ("json_schema", "json_object", "prompt_only"):
        options = SearchOptions(strategy="pruned_expand_llm", structured_output_mode=mode)
        assert options.structured_output_mode == mode
    # 默认 None（沿用引擎级默认）
    assert SearchOptions(strategy="pruned_expand_llm").structured_output_mode is None
    # 未知模式抛 ValidationError 并提示可选值
    with pytest.raises(ValidationError):
        SearchOptions(strategy="pruned_expand_llm", structured_output_mode="yaml")


def test_structured_output_mode_is_case_insensitive() -> None:
    # 与引擎级配置（LLMConfig/Settings 转小写）对齐：请求级大小写不敏感并归一化。
    options = SearchOptions(strategy="pruned_expand_llm", structured_output_mode="JSON_OBJECT")
    assert options.structured_output_mode == "json_object"
    options = SearchOptions(strategy="pruned_expand_llm", structured_output_mode=" Prompt_Only ")
    assert options.structured_output_mode == "prompt_only"


def test_plan_carries_search_structured_output_mode() -> None:
    plan = _resolver().resolve(
        SearchOptions(strategy="pruned_expand_llm", structured_output_mode="prompt_only")
    )
    assert plan.structured_output_mode == "prompt_only"
    default = _resolver().resolve(SearchOptions(strategy="pruned_expand_llm"))
    assert default.structured_output_mode is None
