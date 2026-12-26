from __future__ import annotations

import pytest

from aimlab.sag.core.prompt.manager import PromptManager
from aimlab.sag.exceptions import PromptError

PRODUCTION_TEMPLATES = {
    "rewrite_and_extract_entities": {
        "query",
        "current_timestamp",
        "max_entities",
    },
    "extract_named_entities": {"query", "max_entities"},
    "llm_rank_events": {"query", "events_list", "max_results"},
    "llm_rank_events_cot": {"query", "events_list", "max_results"},
    "select_useful_relations_local": {"question", "relations", "top_k"},
    "llm_rank_events_cot_atomic": {"question", "relations", "top_k"},
}

PRODUCTION_TEMPLATE_VERSIONS = {
    "rewrite_and_extract_entities": "1.0",
    "extract_named_entities": "2.0",
    "llm_rank_events": "1.0",
    "llm_rank_events_cot": "1.0",
    "select_useful_relations_local": "1.0",
    "llm_rank_events_cot_atomic": "1.0",
}


@pytest.mark.parametrize(
    ("language", "expected_text"),
    [("zh", "用户问题"), ("en", "Question")],
)
def test_production_prompts_load_from_package_resources(
    language: str,
    expected_text: str,
) -> None:
    manager = PromptManager(language=language)

    for name, variables in PRODUCTION_TEMPLATES.items():
        assert manager.has(name)
        config = manager.get_template_config(name)
        assert config["version"] == PRODUCTION_TEMPLATE_VERSIONS[name]
        assert set(config["variables"]) == variables

    rendered = manager.render(
        "rewrite_and_extract_entities",
        query="Who funded Acme?",
        current_timestamp="2026-07-28 00:00:00 UTC",
        max_entities=5,
    )
    assert expected_text in rendered
    assert "Who funded Acme?" in rendered
    assert "5" in rendered


def test_production_prompt_variables_are_required_and_all_templates_render() -> None:
    manager = PromptManager(language="zh")

    with pytest.raises(PromptError, match="max_entities"):
        manager.render("extract_named_entities", query="Acme")

    rendered = {
        "extract_named_entities": manager.render(
            "extract_named_entities", query="Acme", max_entities=3
        ),
        "llm_rank_events": manager.render(
            "llm_rank_events",
            query="Acme",
            events_list="[0] event",
            max_results=1,
        ),
        "llm_rank_events_cot": manager.render(
            "llm_rank_events_cot",
            query="Acme",
            events_list="[0] event",
            max_results=1,
        ),
        "select_useful_relations_local": manager.render(
            "select_useful_relations_local",
            question="Acme",
            relations="[0] relation",
            top_k=1,
        ),
    }
    assert all(value.strip() for value in rendered.values())
