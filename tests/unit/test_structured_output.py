"""结构化输出模式注册表 + chat_with_schema 各模式 kwargs 单测。"""

from __future__ import annotations

import logging

import pytest

from aimlab.sag.core.ai.base import BaseLLMClient
from aimlab.sag.core.ai.models import (
    LLMMessage,
    LLMProvider,
    LLMResponse,
    LLMRole,
    ModelConfig,
)
from aimlab.sag.core.ai.structured import (
    StructuredOutputFormatter,
    available_modes,
    build_response_format,
    get_formatter,
    register_formatter,
)
from aimlab.sag.exceptions import ConfigError

SCHEMA = {
    "type": "object",
    "properties": {"result": {"type": "string"}},
    "required": ["result"],
}


def _model_config(mode: str = "json_schema") -> ModelConfig:
    return ModelConfig(
        provider=LLMProvider.OPENAI,
        model="test-model",
        api_key="sk-test",
        base_url=None,
        temperature=0.0,
        max_tokens=128,
        top_p=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        timeout=10,
        max_retries=0,
        structured_output_mode=mode,
    )


class CapturingClient(BaseLLMClient):
    """只实现 chat，捕获传给底层的 kwargs 并返回合法 JSON 响应。"""

    def __init__(self, config: ModelConfig, response_content: str = '{"result": "ok"}') -> None:
        super().__init__(config)
        self.captured_kwargs: dict | None = None
        self.chat_calls = 0
        self._response_content = response_content

    async def chat(self, messages, temperature=None, max_tokens=None, **kwargs):
        self.captured_kwargs = kwargs
        self.chat_calls += 1
        return LLMResponse(content=self._response_content, model="test-model")

    async def chat_stream(
        self, messages, temperature=None, max_tokens=None, include_reasoning=False, **kwargs
    ):
        # 测试不覆盖流式；满足抽象方法即可。
        if False:  # pragma: no cover
            yield None


def _msgs(*contents: str) -> list[LLMMessage]:
    return [LLMMessage(role=LLMRole.USER, content=c) for c in contents]


# ── 注册表 ──────────────────────────────────────────────────────
def test_builtin_modes_registered() -> None:
    assert {"json_schema", "json_object", "prompt_only"} <= set(available_modes())


def test_build_response_format_mapping() -> None:
    assert build_response_format("json_schema", SCHEMA) == {
        "type": "json_schema",
        "json_schema": {"name": "structured_output", "schema": SCHEMA},
    }
    # json_schema 无 schema 时不注入（保持现状语义）
    assert build_response_format("json_schema", None) is None
    # json_object 不需要 schema 也注入
    assert build_response_format("json_object", SCHEMA) == {"type": "json_object"}
    assert build_response_format("json_object", None) == {"type": "json_object"}
    # prompt_only 永不注入
    assert build_response_format("prompt_only", SCHEMA) is None


def test_unknown_mode_raises_and_lists_available() -> None:
    with pytest.raises(ConfigError, match="json_schema"):
        get_formatter("nope")


def test_get_formatter_is_case_insensitive() -> None:
    # 内置模式任意大小写均可解析（注册表键统一小写）。
    assert get_formatter("json_schema").mode == "json_schema"
    assert get_formatter("JSON_OBJECT").mode == "json_object"
    assert get_formatter("Json_Schema").mode == "json_schema"
    assert get_formatter(" PROMPT_ONLY ").mode == "prompt_only"


# 注册扩展的测试会污染全局注册表；跑完把非内置模式清掉。
@pytest.fixture
def _cleanup_extra_modes():
    import aimlab.sag.core.ai.structured as s

    yield
    for name in list(s._FORMATTERS):
        if name not in s.BUILTIN_MODES:
            s._FORMATTERS.pop(name)


def test_register_formatter_both_decorator_forms(_cleanup_extra_modes) -> None:
    @register_formatter
    class MyModeA(StructuredOutputFormatter):
        mode = "my_mode_a"

        def build(self, response_schema):
            return {"type": "my_mode_a"}

    @register_formatter(mode="my_mode_b")
    class MyModeB(StructuredOutputFormatter):
        def build(self, response_schema):
            return {"type": "my_mode_b"}

    assert "my_mode_a" in available_modes()
    assert "my_mode_b" in available_modes()
    assert build_response_format("my_mode_a", SCHEMA) == {"type": "my_mode_a"}
    assert build_response_format("my_mode_b", SCHEMA) == {"type": "my_mode_b"}


def test_registered_uppercase_mode_is_lookup_case_insensitive(_cleanup_extra_modes) -> None:
    # 宿主注册带大写字母的自定义模式：注册表键归一化为小写，任意大小写均可解析。
    @register_formatter
    class MyModeC(StructuredOutputFormatter):
        mode = "MyMode"

        def build(self, response_schema):
            return {"type": "MyMode"}

    assert "mymode" in available_modes()
    assert get_formatter("MyMode").build(SCHEMA) == {"type": "MyMode"}
    assert get_formatter("MYMODE").build(SCHEMA) == {"type": "MyMode"}
    assert get_formatter(" mymode ").build(SCHEMA) == {"type": "MyMode"}


def test_llm_config_accepts_uppercase_custom_mode(_cleanup_extra_modes) -> None:
    from aimlab.sag.config import LLMConfig

    @register_formatter
    class MyModeD(StructuredOutputFormatter):
        mode = "MyModeD"

        def build(self, response_schema):
            return {"type": "MyModeD"}

    # 修复前：validator 转小写后查不到大写自定义模式 → ValidationError。
    cfg = LLMConfig(api_key="k", model="m", structured_output_mode="MyModeD")
    assert cfg.structured_output_mode == "mymoded"


def test_search_options_validates_and_normalizes_structured_output_mode() -> None:
    from aimlab.sag.exceptions import ValidationError
    from aimlab.sag.pipeline import SearchOptions

    # 归一化：大写内置模式被接受并转小写。
    options = SearchOptions(strategy="atomic", structured_output_mode="JSON_OBJECT")
    assert options.structured_output_mode == "json_object"
    # 非法值在配置期 fail fast。
    with pytest.raises(ValidationError) as caught:
        SearchOptions(strategy="atomic", structured_output_mode="yaml")
    assert caught.value.details["errors"][0]["loc"] == ["structured_output_mode"]


def test_duplicate_registration_rejected_and_replace_allowed(_cleanup_extra_modes) -> None:
    @register_formatter
    class Dup(StructuredOutputFormatter):
        mode = "dup_mode"

        def build(self, response_schema):
            return {"type": "dup_mode"}

    with pytest.raises(ConfigError, match="已注册"):

        @register_formatter
        class Dup2(StructuredOutputFormatter):
            mode = "dup_mode"

            def build(self, response_schema):
                return {"type": "dup_mode_2"}

    @register_formatter(replace=True)
    class Dup3(StructuredOutputFormatter):
        mode = "dup_mode"

        def build(self, response_schema):
            return {"type": "dup_mode_3"}

    assert build_response_format("dup_mode", SCHEMA) == {"type": "dup_mode_3"}


# ── chat_with_schema 各模式构造的 kwargs ────────────────────────
async def test_json_schema_mode_injects_response_format() -> None:
    client = CapturingClient(_model_config("json_schema"))
    await client.chat_with_schema(_msgs('输出 JSON: {"result": "ok"}'), response_schema=SCHEMA)
    assert client.captured_kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "structured_output", "schema": SCHEMA},
    }


async def test_json_object_mode_injects_json_object() -> None:
    client = CapturingClient(_model_config("json_object"))
    await client.chat_with_schema(_msgs('输出 JSON: {"result": "ok"}'), response_schema=SCHEMA)
    assert client.captured_kwargs["response_format"] == {"type": "json_object"}


async def test_prompt_only_mode_sends_no_response_format() -> None:
    client = CapturingClient(_model_config("prompt_only"))
    await client.chat_with_schema(_msgs('输出 JSON: {"result": "ok"}'), response_schema=SCHEMA)
    assert "response_format" not in client.captured_kwargs
    assert client.captured_kwargs is not None  # 仍发起了 chat


async def test_prompt_only_still_parses_and_validates_locally() -> None:
    # prompt_only 下本地校验照常：响应不符合 schema 仍抛 LLMError
    from aimlab.sag.exceptions import LLMError

    client = CapturingClient(_model_config("prompt_only"), response_content="not json at all")
    # 本地校验照常：响应被解析成字符串，不符合 object 类型 → LLMError
    with pytest.raises(LLMError, match="Schema"):
        await client.chat_with_schema(_msgs("hello"), response_schema=SCHEMA)


async def test_none_mode_uses_config_default() -> None:
    client = CapturingClient(_model_config("json_object"))
    await client.chat_with_schema(
        _msgs('输出 JSON: {"result": "ok"}'),
        response_schema=SCHEMA,
        structured_output_mode=None,
    )
    assert client.captured_kwargs["response_format"] == {"type": "json_object"}


async def test_explicit_mode_overrides_config_default() -> None:
    client = CapturingClient(_model_config("json_schema"))
    await client.chat_with_schema(
        _msgs('输出 JSON: {"result": "ok"}'),
        response_schema=SCHEMA,
        structured_output_mode="prompt_only",
    )
    assert "response_format" not in client.captured_kwargs


async def test_json_object_warns_when_prompt_lacks_json(caplog) -> None:
    client = CapturingClient(_model_config("json_object"))
    with caplog.at_level(logging.WARNING, logger="aimlab.sag.core.ai.structured"):
        await client.chat_with_schema(_msgs("hello world"), response_schema=SCHEMA)
    assert any("json_object" in r.message for r in caplog.records)


async def test_unknown_mode_raises_without_calling_chat() -> None:
    client = CapturingClient(_model_config("json_schema"))
    with pytest.raises(ConfigError, match="未知结构化输出模式"):
        await client.chat_with_schema(
            _msgs('输出 JSON: {"result": "ok"}'),
            response_schema=SCHEMA,
            structured_output_mode="bogus",
        )
    assert client.chat_calls == 0


async def test_chat_with_schema_once_forwards_mode() -> None:
    client = CapturingClient(_model_config("json_schema"))
    await client.chat_with_schema_once(
        _msgs('输出 JSON: {"result": "ok"}'),
        response_schema=SCHEMA,
        structured_output_mode="json_object",
    )
    assert client.captured_kwargs["response_format"] == {"type": "json_object"}
