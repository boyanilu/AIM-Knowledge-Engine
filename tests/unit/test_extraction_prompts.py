from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from aimlab.sag.exceptions import PromptError
from aimlab.sag.modules.extract.prompts import (
    ExtractionPromptComposer,
    ExtractionPromptRegistry,
    ExtractionPromptRole,
    build_repair_message,
    prompt_role_for_source_type,
    select_mode_blocks,
)
from aimlab.sag.modules.extract.schema import (
    ExtractionValidationError,
    ExtractionValidationIssue,
    validate_extraction_response,
)

PROMPTS_DIR = Path(__file__).parents[2] / "src" / "aimlab" / "sag" / "prompts"


@pytest.mark.parametrize("language", ["zh", "en"])
def test_all_extract_prompt_roles_are_complete(language: str) -> None:
    registry = ExtractionPromptRegistry(PROMPTS_DIR, language)
    registry.validate_all()
    for role in ExtractionPromptRole:
        definition = registry.load(role)
        assert definition.template
        # minimal 文档/聊天/录音提示词去掉 few-shot；父事项仍保留示例
        if role is ExtractionPromptRole.PARENT:
            assert definition.example_input
            assert definition.example_output


def test_extract_registry_does_not_cross_language_fallback(tmp_path: Path) -> None:
    (tmp_path / "extract_document.yaml").write_text(
        "extract_document:\n  version: '1'\n  template: zh\n", encoding="utf-8"
    )
    with pytest.raises(PromptError, match="缺失"):
        ExtractionPromptRegistry(tmp_path, "en").load(ExtractionPromptRole.DOCUMENT)


def test_prompt_role_selection_keeps_recording_separate() -> None:
    assert prompt_role_for_source_type("ARTICLE") is ExtractionPromptRole.DOCUMENT
    assert prompt_role_for_source_type("chat") is ExtractionPromptRole.CHAT
    assert prompt_role_for_source_type("RECORDING") is ExtractionPromptRole.RECORDING


def test_custom_prompt_is_not_interpreted_as_format_string() -> None:
    composer = ExtractionPromptComposer(ExtractionPromptRegistry(PROMPTS_DIR, "zh"))
    prompt = composer.compose(
        ExtractionPromptRole.DOCUMENT,
        custom_prompt="保留原始对象 {literal_json}",
        background="背景中也有 {braces}",
        guidance_rules=("第一条", "第二条"),
        timezone="Asia/Shanghai",
        current_time="2026-07-23 10:00",
        max_events=20,
        min_entities=1,
        max_entities=20,
    )

    assert "{literal_json}" in prompt.system_prompt
    assert "{braces}" in prompt.system_prompt
    assert "1. 第一条" in prompt.system_prompt
    assert "20" in prompt.system_prompt
    assert prompt.example_input == ""
    assert prompt.example_output == ""


def test_repair_message_contains_bounded_structured_issue() -> None:
    message = build_repair_message(
        (
            ExtractionValidationIssue(
                code="entity_count_out_of_range",
                path="$.data.items[0].entities",
                message="有效实体数量必须位于 1..20",
                expected="1..20",
                actual=0,
            ),
        ),
        language="zh",
    )

    assert "$.data.items[0].entities" in message
    assert "expected=" in message
    assert "actual=0" in message


@pytest.mark.parametrize("language", ["zh", "en"])
def test_extract_prompts_are_rich_single_version(language: str) -> None:
    """提示词只保留一份 rich 版（version 3.1-sag.1），含 references/summary 等字段说明。

    rich 与 minimal 的差异在 schema 层（code 选择），不在提示词层。
    """
    registry = ExtractionPromptRegistry(PROMPTS_DIR, language)
    for role in ExtractionPromptRole:
        definition = registry.load(role)
        assert definition.version == "3.1-sag.1"
        assert definition.template
        if role is not ExtractionPromptRole.PARENT:
            # rich 提示词带引用与字段说明
            assert "references" in definition.template.lower()


@pytest.mark.parametrize("language", ["zh", "en"])
def test_composer_injects_mode_aware_output_contract(language: str) -> None:
    """composer 按 mode 动态注入输出合同：minimal 无 references/reason，rich 恢复它们。"""
    registry = ExtractionPromptRegistry(PROMPTS_DIR, language)
    composer = ExtractionPromptComposer(registry)
    kwargs = {
        "custom_prompt": None,
        "background": None,
        "guidance_rules": (),
        "timezone": "Asia/Shanghai",
        "current_time": "2026-08-06 12:00",
        "max_events": 20,
        "min_entities": 1,
        "max_entities": 20,
    }
    minimal = composer.compose(ExtractionPromptRole.DOCUMENT, **kwargs, mode="minimal")
    rich = composer.compose(ExtractionPromptRole.DOCUMENT, **kwargs, mode="rich")
    assert minimal.fingerprint != rich.fingerprint
    assert rich.example_input and rich.example_output  # rich 提示词自带 few-shot


@pytest.mark.parametrize("mode", ["rich", "minimal"])
@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("role", list(ExtractionPromptRole))
def test_builtin_few_shot_examples_satisfy_active_contract(
    language: str, role: ExtractionPromptRole, mode: str
) -> None:
    """composer 实际下发的 gold 示例必须能通过对应 mode 的校验器。

    示例是 few-shot 的 gold 输出，模型可能照抄其形状。这里断言的是 composer 的输出而非
    YAML 原文：minimal 的封闭 schema 禁止 reason/summary/references，composer 必须先投影，
    这样 few-shot 就不会与同一提示词里的合同文本互相矛盾。
    """
    registry = ExtractionPromptRegistry(PROMPTS_DIR, language)
    composed = ExtractionPromptComposer(registry).compose(
        role,
        custom_prompt=None,
        background=None,
        guidance_rules=(),
        timezone="Asia/Shanghai",
        current_time="2026-08-06 12:00",
        max_events=20,
        min_entities=1,
        max_entities=20,
        mode=mode,
    )
    assert composed.example_input and composed.example_output
    example_input = json.loads(composed.example_input)
    example_output = json.loads(composed.example_output)

    entity_types = {
        entry["type"] for entry in example_input["data"].get("meta", {}).get("entity_types", [])
    }
    try:
        validate_extraction_response(
            example_output,
            input_item_count=len(example_input["data"]["items"]),
            max_events=20,
            min_entities=1,
            max_entities=20,
            valid_entity_types=entity_types,
            mode=mode,
            parent=role is ExtractionPromptRole.PARENT,
        )
    except ExtractionValidationError as exc:  # pragma: no cover - 失败时给出可读诊断
        issues = "; ".join(f"{issue.code}@{issue.path}" for issue in exc.issues)
        pytest.fail(f"{language}/{role.value} 内置示例违反 {mode} 合同: {issues}")


# minimal 模板里不允许出现的「输出 rich 独有字段」指令。示例投影只管 few-shot，模板正文比
# 合同文本长得多，模型会跟着正文走，所以两边必须同时投影。只匹配 ASCII 字段名：真正的输出
# 指令一律直接点名字段（"summary 用一句话…"、"Construct title, summary"），而中文「摘要」和
# 英文 "work summary" 说的是输入材料体裁，不是要输出的字段。
#
# `references` 只取复数：单数 reference 在英文正文里指时间基准和校验（"reference date"、
# "reference validation"），不是字段。`summary` 单独出现时同样歧义（"summary material"、
# "## Summary principles" 说的是输入体裁和动作），所以只在它与另一个输出字段同行、或带反引号
# 时才判为字段引用——真实的输出指令都是这个形状（"Construct title, summary, and content"）。
_FIELD_NEIGHBORS = ("title", "content", "entities", "is_valid")
_UNAMBIGUOUS_FIELD_RE = re.compile(r"(?<![\w-])(?:references|reason)(?![\w-])", re.IGNORECASE)
_SUMMARY_RE = re.compile(r"(?<![\w-])summary(?![\w-])", re.IGNORECASE)


def _requests_rich_only_field(line: str) -> bool:
    if _UNAMBIGUOUS_FIELD_RE.search(line):
        return True
    if not _SUMMARY_RE.search(line):
        return False
    return "`summary`" in line or any(neighbor in line for neighbor in _FIELD_NEIGHBORS)


@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("role", list(ExtractionPromptRole))
def test_minimal_template_body_does_not_request_rich_only_fields(
    language: str, role: ExtractionPromptRole
) -> None:
    """minimal 模板正文不得再要求模型输出 summary/references/reason。

    回归点：投影一开始只做了 few-shot 示例，模板正文仍在命令模型产出这些字段，于是
    minimal 提示词自相矛盾——模型照正文输出 summary，封闭 schema 以 extra_forbidden 拒收，
    最终重试耗尽。断言 composer 实际下发的正文，而非 YAML 原文。
    """
    registry = ExtractionPromptRegistry(PROMPTS_DIR, language)
    rich = select_mode_blocks(registry.load(role).template, "rich")
    minimal = select_mode_blocks(registry.load(role).template, "minimal")

    assert "[[" not in minimal and "[[" not in rich  # 标记必须被消费干净
    assert minimal != rich  # 每个角色都应有实际投影，否则 gate 漏标

    offenders = [line.strip() for line in minimal.splitlines() if _requests_rich_only_field(line)]
    assert not offenders, f"{language}/{role.value} 的 minimal 正文仍要求 rich 字段: {offenders}"
