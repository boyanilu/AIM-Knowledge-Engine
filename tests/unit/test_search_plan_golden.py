"""迁移常驻护栏：四个既有策略的 plan 必须逐字节不变。

约束 2（见 ``ATOMIC_TO_PRODUCTION_MIGRATION.md``）要求 atomic 并入
``modules/search/base.py`` 后，``full_expand`` / ``pruned_expand_llm`` /
``pruned_expand_rerank`` / ``pruned_expand_rff`` 的 plan 与 ``fingerprint``
保持不变。fingerprint 是 ``model_dump(mode="json")`` 的 SHA256，因此往
``SearchOptions`` 加任何字段都会让这里立刻变红——这正是本文件存在的意义。

真要改动 plan 语义时，先确认那是有意的公共契约变更，再更新下面的常量。
"""

from __future__ import annotations

import hashlib
import json

import pytest

from aimlab.sag.modules.search.planning import SearchPlanResolver
from aimlab.sag.modules.search.registry import SearchProfileRegistry
from aimlab.sag.pipeline import SearchOptions

GOLDEN_PLANS: dict[str, dict] = json.loads(
    """
    {
        "full_expand": {
            "dump": {
                "executor": "production",
                "fallback_reason": null,
                "graph": {
                    "enabled": true,
                    "entities_per_hop": 15,
                    "event_threshold": 0.4,
                    "events_per_hop": 50,
                    "max_hops": 1,
                    "relation_threshold": 0.45,
                    "seed_event_limit": 15
                },
                "output": {
                    "include_chunk": false,
                    "include_event": false,
                    "include_stage_stats": false,
                    "include_ranked_candidates": false,
                    "max_paths_per_event": 20,
                    "return_graph": false,
                    "return_paths": false
                },
                "plan_version": "1.0",
                "query": {
                    "entity_extraction": "llm",
                    "max_rewrites": 0,
                    "normalization": false,
                    "rewrite": false
                },
                "ranking": {
                    "candidate_limit": 100,
                    "llm_include_content": true,
                    "llm_include_thought_process": false,
                    "llm_max_content_chars": 2000,
                    "llm_prompt_name": "select_useful_relations_local",
                    "llm_select_top_n": 5,
                    "method": "llm",
                    "on_timeout": "fallback_to_score",
                    "rerank_threshold": null,
                    "rerank_top_n": 100,
                    "rrf_k": null,
                    "score_threshold": null,
                    "timeout_seconds": 60.0
                },
                "recall": {
                    "candidate_pool_size": 0,
                    "entity": {
                        "enabled": true,
                        "max_events_per_entity": 10,
                        "top_k": 15,
                        "vector_threshold": 0.9
                    },
                    "event": {
                        "lexical_top_k": null,
                        "vector_threshold": 0.3,
                        "vector_top_k": 20
                    },
                    "merge": "union"
                },
                "requested_strategy": "full_expand",
                "required_capabilities": [
                    "filtered_knn",
                    "graph_relation_lookup",
                    "llm_structured_output",
                    "vector_knn"
                ],
                "resolved_strategy": "full_expand",
                "return_type": "event",
                "selection": {
                    "custom_prompt": null,
                    "enabled": false,
                    "include_selection_rationale": false,
                    "max_candidates": 100,
                    "max_rationale_chars": 300
                },
                "structured_output_mode": null,
                "top_k": 10
            },
            "fingerprint": "21ed3e0fa161ba798a18784a95f144acdbff456564c3cf4acd0099cf74a0ac63"
        },
        "pruned_expand_llm": {
            "dump": {
                "executor": "production",
                "fallback_reason": null,
                "graph": {
                    "enabled": true,
                    "entities_per_hop": 10,
                    "event_threshold": 0.4,
                    "events_per_hop": 50,
                    "max_hops": 1,
                    "relation_threshold": 0.45,
                    "seed_event_limit": 15
                },
                "output": {
                    "include_chunk": false,
                    "include_event": false,
                    "include_stage_stats": false,
                    "include_ranked_candidates": false,
                    "max_paths_per_event": 20,
                    "return_graph": false,
                    "return_paths": false
                },
                "plan_version": "1.0",
                "query": {
                    "entity_extraction": "llm",
                    "max_rewrites": 0,
                    "normalization": false,
                    "rewrite": false
                },
                "ranking": {
                    "candidate_limit": 100,
                    "llm_include_content": true,
                    "llm_include_thought_process": null,
                    "llm_max_content_chars": 2000,
                    "llm_prompt_name": "select_useful_relations_local",
                    "llm_select_top_n": null,
                    "method": "llm",
                    "on_timeout": "fallback_to_score",
                    "rerank_threshold": null,
                    "rerank_top_n": 50,
                    "rrf_k": null,
                    "score_threshold": null,
                    "timeout_seconds": 60.0
                },
                "recall": {
                    "candidate_pool_size": 500,
                    "entity": {
                        "enabled": true,
                        "max_events_per_entity": 10,
                        "top_k": 15,
                        "vector_threshold": 0.9
                    },
                    "event": {
                        "lexical_top_k": null,
                        "vector_threshold": 0.3,
                        "vector_top_k": 20
                    },
                    "merge": "union"
                },
                "requested_strategy": "pruned_expand_llm",
                "required_capabilities": [
                    "filtered_knn",
                    "graph_relation_lookup",
                    "llm_structured_output",
                    "vector_knn"
                ],
                "resolved_strategy": "pruned_expand_llm",
                "return_type": "event",
                "selection": {
                    "custom_prompt": null,
                    "enabled": false,
                    "include_selection_rationale": false,
                    "max_candidates": 50,
                    "max_rationale_chars": 300
                },
                "structured_output_mode": null,
                "top_k": 10
            },
            "fingerprint": "59a86f93f08071111176a8407d18904c30921d2920d88e5b41a4125bbbd9d915"
        },
        "pruned_expand_rerank": {
            "dump": {
                "executor": "production",
                "fallback_reason": null,
                "graph": {
                    "enabled": true,
                    "entities_per_hop": 10,
                    "event_threshold": 0.4,
                    "events_per_hop": 50,
                    "max_hops": 1,
                    "relation_threshold": 0.45,
                    "seed_event_limit": 15
                },
                "output": {
                    "include_chunk": false,
                    "include_event": false,
                    "include_stage_stats": false,
                    "include_ranked_candidates": false,
                    "max_paths_per_event": 20,
                    "return_graph": false,
                    "return_paths": false
                },
                "plan_version": "1.0",
                "query": {
                    "entity_extraction": "llm",
                    "max_rewrites": 0,
                    "normalization": false,
                    "rewrite": false
                },
                "ranking": {
                    "candidate_limit": 100,
                    "llm_include_content": null,
                    "llm_include_thought_process": null,
                    "llm_max_content_chars": null,
                    "llm_prompt_name": null,
                    "llm_select_top_n": null,
                    "method": "rerank",
                    "on_timeout": "fallback_to_score",
                    "rerank_threshold": 0.5,
                    "rerank_top_n": 50,
                    "rrf_k": null,
                    "score_threshold": null,
                    "timeout_seconds": 3.0
                },
                "recall": {
                    "candidate_pool_size": 500,
                    "entity": {
                        "enabled": true,
                        "max_events_per_entity": 10,
                        "top_k": 15,
                        "vector_threshold": 0.9
                    },
                    "event": {
                        "lexical_top_k": null,
                        "vector_threshold": 0.3,
                        "vector_top_k": 20
                    },
                    "merge": "union"
                },
                "requested_strategy": "pruned_expand_rerank",
                "required_capabilities": [
                    "filtered_knn",
                    "graph_relation_lookup",
                    "llm_structured_output",
                    "rerank",
                    "vector_knn"
                ],
                "resolved_strategy": "pruned_expand_rerank",
                "return_type": "event",
                "selection": {
                    "custom_prompt": null,
                    "enabled": false,
                    "include_selection_rationale": false,
                    "max_candidates": 50,
                    "max_rationale_chars": 300
                },
                "structured_output_mode": null,
                "top_k": 10
            },
            "fingerprint": "a52654b6152ba318e270c405c21f6aa1a3371bdaabd678f8de2e64502c8ac480"
        },
        "pruned_expand_rff": {
            "dump": {
                "executor": "production",
                "fallback_reason": null,
                "graph": {
                    "enabled": true,
                    "entities_per_hop": 10,
                    "event_threshold": 0.65,
                    "events_per_hop": 50,
                    "max_hops": 1,
                    "relation_threshold": 0.45,
                    "seed_event_limit": 15
                },
                "output": {
                    "include_chunk": false,
                    "include_event": false,
                    "include_stage_stats": false,
                    "include_ranked_candidates": false,
                    "max_paths_per_event": 20,
                    "return_graph": false,
                    "return_paths": false
                },
                "plan_version": "1.0",
                "query": {
                    "entity_extraction": "disabled",
                    "max_rewrites": 0,
                    "normalization": false,
                    "rewrite": false
                },
                "ranking": {
                    "candidate_limit": 20,
                    "llm_include_content": null,
                    "llm_include_thought_process": null,
                    "llm_max_content_chars": null,
                    "llm_prompt_name": null,
                    "llm_select_top_n": null,
                    "method": "rrf",
                    "on_timeout": "error",
                    "rerank_threshold": null,
                    "rerank_top_n": null,
                    "rrf_k": 60,
                    "score_threshold": null,
                    "timeout_seconds": null
                },
                "recall": {
                    "candidate_pool_size": 500,
                    "entity": {
                        "enabled": true,
                        "max_events_per_entity": 20,
                        "top_k": 10,
                        "vector_threshold": 0.5
                    },
                    "event": {
                        "lexical_top_k": null,
                        "vector_threshold": 0.4,
                        "vector_top_k": 20
                    },
                    "merge": "rrf"
                },
                "requested_strategy": "pruned_expand_rff",
                "required_capabilities": [
                    "filtered_knn",
                    "graph_relation_lookup",
                    "lexical_search",
                    "vector_knn"
                ],
                "resolved_strategy": "pruned_expand_rff",
                "return_type": "event",
                "selection": {
                    "custom_prompt": null,
                    "enabled": false,
                    "include_selection_rationale": false,
                    "max_candidates": 20,
                    "max_rationale_chars": 300
                },
                "structured_output_mode": null,
                "top_k": 10
            },
            "fingerprint": "955fb078e1506d18eea5f01bd2c5a7dc0ed02459bca6e100c01f692c8a2ca49c"
        }
    }
"""
)


def _canonical(plan) -> dict:
    document = plan.model_dump(mode="json")
    document["required_capabilities"] = sorted(
        capability.value for capability in plan.required_capabilities
    )
    return document


@pytest.mark.parametrize("strategy", sorted(GOLDEN_PLANS))
def test_existing_strategy_plans_are_frozen(strategy: str) -> None:
    plan = SearchPlanResolver(SearchProfileRegistry.with_builtins()).resolve(
        SearchOptions(strategy=strategy)
    )
    golden = GOLDEN_PLANS[strategy]
    assert _canonical(plan) == golden["dump"]
    assert plan.fingerprint == golden["fingerprint"]


@pytest.mark.parametrize("strategy", sorted(GOLDEN_PLANS))
def test_golden_fingerprint_matches_its_own_dump(strategy: str) -> None:
    """固化的 dump 与 fingerprint 必须自洽，避免只更新其中一半。"""

    golden = GOLDEN_PLANS[strategy]
    expected = hashlib.sha256(
        json.dumps(
            golden["dump"],
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    assert golden["fingerprint"] == expected
