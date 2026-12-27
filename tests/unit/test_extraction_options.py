from __future__ import annotations

import pytest

from aimlab.sag.exceptions import ValidationError
from aimlab.sag.pipeline import (
    ExtractionExecutionOptions,
    ExtractionLimits,
    ExtractionOptions,
    RelatedEventContextOptions,
)


def test_extraction_options_defaults_are_typed_and_round_trip() -> None:
    options = ExtractionOptions()

    assert options.strategy == "sag_extract"
    assert options.max_retries == 5
    assert options.limits == ExtractionLimits()
    assert options.execution == ExtractionExecutionOptions()
    assert options.execution.progress_interval == 10
    assert "progress_interval" not in options.execution.model_dump()
    assert options.related_events == RelatedEventContextOptions()
    assert options.related_events.enabled is False
    assert ExtractionOptions.model_validate_json(options.model_dump_json()) == options


def test_related_event_context_can_be_enabled_explicitly() -> None:
    options = ExtractionOptions(
        related_events=RelatedEventContextOptions(enabled=True),
    )

    assert options.related_events.enabled is True


def test_extraction_options_normalize_text_and_guidance() -> None:
    options = ExtractionOptions(
        custom_prompt="  task  ",
        background="   ",
        guidance_rules=(" first ", "second", "first"),
    )

    assert options.custom_prompt == "task"
    assert options.background is None
    assert options.guidance_rules == ("first", "second")


def test_extraction_options_reject_invalid_nested_values() -> None:
    with pytest.raises(ValidationError):
        ExtractionExecutionOptions(progress_interval=0)
    with pytest.raises(ValidationError):
        ExtractionLimits(min_entities_per_event=3, max_entities_per_event=2)
    with pytest.raises(ValidationError):
        ExtractionOptions(timezone="not/a-zone")
    with pytest.raises(ValidationError):
        ExtractionOptions(guidance_rules=("valid", " "))
    with pytest.raises(ValidationError):
        ExtractionOptions(source_type="chat", enable_article_summary=True)
    with pytest.raises(ValidationError):
        ExtractionOptions(strategy_options={})  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ExtractionOptions(check_content_grounding=True)  # type: ignore[call-arg]
    assert ExtractionOptions(max_retries=10).max_retries == 10
    with pytest.raises(ValidationError):
        ExtractionOptions(max_retries=11)


def test_extraction_options_are_deeply_immutable() -> None:
    options = ExtractionOptions(guidance_rules=("one",))

    with pytest.raises(ValidationError):
        options.max_retries = 1  # type: ignore[misc]
    with pytest.raises(ValidationError):
        options.limits.max_events_per_chunk = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        options.guidance_rules[0] = "changed"  # type: ignore[index]


def test_event_contract_policy_is_explicit_and_validated():
    assert ExtractionOptions().on_contract_violation == "raise"
    options = ExtractionOptions(on_contract_violation="drop_event")
    assert ExtractionOptions.model_validate_json(options.model_dump_json()) == options
    with pytest.raises(ValidationError):
        ExtractionOptions(on_contract_violation="ignore")
