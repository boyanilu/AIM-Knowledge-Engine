from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from aimlab.sag.exceptions import LLMError, LLMStructuredOutputError
from aimlab.sag.modules.extract.config import ExtractConfig, ExtractionWritePlan
from aimlab.sag.modules.extract.processor import (
    EventProcessor,
    ExtractionRetryExhausted,
    entity_type_contract_fingerprint,
)
from aimlab.sag.pipeline import RelatedEventContextOptions

PROMPTS_DIR = Path(__file__).parents[2] / "src" / "aimlab" / "sag" / "prompts"


def _valid_payload(*, entities: list[dict] | None = None) -> dict:
    return {
        "type": "response",
        "data": {
            "items": [
                {
                    "title": "Acme 融资",
                    "content": "Acme 完成融资。",
                    "entities": (
                        entities
                        if entities is not None
                        else [
                            {
                                "type": "organization",
                                "name": "Acme",
                                "description": "融资方",
                            }
                        ]
                    ),
                }
            ],
        },
    }


def _config(**overrides) -> ExtractConfig:
    values = {
        "storage_mode": "normal",
        "write_plan": ExtractionWritePlan.from_storage_mode("normal"),
        "data_source_id": "ds",
        "source_type": "ARTICLE",
        "source_id": "source",
        "source_version": "sv",
        "chunk_ids": ("chunk",),
        "related_events": RelatedEventContextOptions(enabled=False),
        # 测试基线用 minimal 契约；rich 测试显式传 contract="rich"
        "contract": "minimal",
    }
    values.update(overrides)
    return ExtractConfig(**values)


def _processor(llm, **config_overrides) -> EventProcessor:
    prompt_manager = SimpleNamespace(prompts_dir=PROMPTS_DIR, language="zh")
    processor = EventProcessor(
        llm_client=llm,
        embedding=object(),
        prompt_manager=prompt_manager,
        config=_config(**config_overrides),
        session_factory=object(),
        repositories=object(),
    )
    return processor


async def test_processor_retries_only_content_validation_with_reason() -> None:
    class LLM:
        def __init__(self) -> None:
            self.calls: list[list] = []
            self.schemas: list[dict] = []

        async def chat_with_schema_once(self, messages, response_schema=None):
            self.calls.append(messages)
            self.schemas.append(response_schema)
            if len(self.calls) == 1:
                return _valid_payload(entities=[])
            return _valid_payload()

    llm = LLM()
    processor = _processor(llm, max_retries=5)
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )

    result = await processor.process(
        [SimpleNamespace(content="Acme 完成融资。")],
        {"document_title": "Acme"},
        "ARTICLE",
    )

    assert result["data"]["items"][0]["title"] == "Acme 融资"
    assert processor.stats.generation_attempts == 2
    assert processor.stats.validation_retry_count == 1
    assert len(llm.calls) == 2
    assert "$.data.items[0].entities" in llm.calls[1][-1].content
    assert "1..20" in llm.calls[0][0].content
    assert "valid_reference_ids" not in llm.calls[0][-1].content
    assert "references" not in llm.schemas[0]["$defs"]["ExtractedEvent"]["properties"]


async def test_processor_default_five_retries_means_six_attempts() -> None:
    class LLM:
        calls = 0

        async def chat_with_schema_once(self, messages, response_schema=None):
            del messages, response_schema
            self.calls += 1
            return _valid_payload(entities=[])

    llm = LLM()
    processor = _processor(llm)
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )

    with pytest.raises(ExtractionRetryExhausted) as caught:
        await processor.process(
            [SimpleNamespace(content="Acme 完成融资。")],
            {"document_title": "Acme"},
            "ARTICLE",
        )

    assert llm.calls == 6
    assert caught.value.attempts == 6
    assert processor.stats.validation_retry_count == 5


async def test_processor_does_not_turn_transport_exhaustion_into_content_retry() -> None:
    class LLM:
        calls = 0

        async def chat_with_schema_once(self, messages, response_schema=None):
            del messages, response_schema
            self.calls += 1
            raise LLMError("provider connection failed")

    llm = LLM()
    processor = _processor(llm)
    await processor.initialize([])

    with pytest.raises(LLMError, match="connection"):
        await processor.process(
            [SimpleNamespace(content="text")],
            {"document_title": "title"},
            "ARTICLE",
        )
    assert llm.calls == 1


def test_source_specific_input_formatting() -> None:
    chat = SimpleNamespace(
        content="我会提交",
        sender_name="李明",
        sender_role="OWNER",
        timestamp=SimpleNamespace(isoformat=lambda: "2026-07-23T10:00:00"),
    )
    recording = SimpleNamespace(
        content="发布新版本",
        sender_name="Speaker A",
        extra_data={"start_ms": 10, "end_ms": 20},
    )

    assert "李明[OWNER]" in EventProcessor._format_item(chat, "CHAT", parent=False)
    assert "[10-20ms]" in EventProcessor._format_item(recording, "RECORDING", parent=False)


def test_entity_type_fingerprint_is_stable_and_tracks_contract_changes() -> None:
    organization = SimpleNamespace(
        type="organization",
        name="Organization",
        description="A company",
        value_format=None,
        value_constraints=None,
    )
    person = SimpleNamespace(
        type="person",
        name="Person",
        description="A person",
        value_format=None,
        value_constraints=None,
    )
    changed = SimpleNamespace(
        type="organization",
        name="Organization",
        description="A registered company",
        value_format=None,
        value_constraints=None,
    )

    assert entity_type_contract_fingerprint([organization, person]) == (
        entity_type_contract_fingerprint([person, organization])
    )
    assert entity_type_contract_fingerprint([organization]) != (
        entity_type_contract_fingerprint([changed])
    )


def _normal_payload(*, with_reason: bool = True) -> dict:
    item = {
        "title": "Acme 融资",
        "summary": "Acme 完成新一轮融资。",
        "content": "Acme 完成融资。",
        "references": [1],
        "entities": [
            {
                "type": "organization",
                "name": "Acme",
                "description": "融资方",
            }
        ],
        "is_valid": True,
        "children": [],
    }
    if with_reason:
        item["reason"] = "输入片段描述了同一融资事件，合并为一个事项。"
    return {
        "type": "response",
        "data": {"items": [item]},
    }


async def test_processor_rich_contract_accepts_reason_and_references() -> None:
    class LLM:
        def __init__(self) -> None:
            self.schema = None

        async def chat_with_schema_once(self, messages, response_schema=None, **kwargs):
            del messages
            self.schema = response_schema
            return _normal_payload()

    llm = LLM()
    processor = _processor(llm, contract="rich")
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )

    result = await processor.process(
        [SimpleNamespace(content="Acme 完成融资。")],
        {"document_title": "Acme"},
        "ARTICLE",
    )

    assert llm.schema is not None
    assert "reason" in llm.schema["$defs"]["FullExtractedEvent"]["required"]
    references_schema = llm.schema["$defs"]["FullExtractedEvent"]["properties"]["references"]
    assert references_schema["items"]["maximum"] == 1
    assert processor.stats.generation_attempts == 1
    assert processor.stats.validation_retry_count == 0
    item = result["data"]["items"][0]
    assert item["reason"].startswith("输入片段")
    assert item["references"] == [1]


@pytest.mark.parametrize("contract", ["minimal", "rich"])
@pytest.mark.parametrize("output_mode", ["json_schema", "json_object", "prompt_only"])
@pytest.mark.parametrize("parent", [False, True])
async def test_extraction_provider_schema_through_builtin_adapters(contract, output_mode, parent):
    import json

    from aimlab.sag.config import RuntimeLimits
    from aimlab.sag.core.adapters.defaults import OpenAILLMAdapter
    from aimlab.sag.core.adapters.limited import LimitedLLMAdapter
    from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
    from aimlab.sag.core.ai.models import LLMResponse
    from aimlab.sag.runtime import RuntimeGovernor

    class Client(BaseLLMClient):
        def __init__(self):
            self.config = SimpleNamespace(structured_output_mode=output_mode)
            self.request = None

        async def chat(self, messages, **kwargs):
            self.request = kwargs
            assert "provider_response_schema" not in kwargs
            assert "validate_response_schema" not in kwargs
            if output_mode == "json_schema":
                schema = kwargs["response_format"]["json_schema"]["schema"]
                for definition in [schema, *schema["$defs"].values()]:
                    assert set(definition["required"]) == set(definition["properties"])
                if contract == "rich":
                    references = schema["$defs"]["FullExtractedEvent"]["properties"]["references"]
                    assert (
                        references["maxItems"] == 0
                        if parent
                        else references["items"]["maximum"] == 1
                    )
            elif output_mode == "json_object":
                assert kwargs["response_format"] == {"type": "json_object"}
            else:
                assert "response_format" not in kwargs
            payload = _normal_payload() if contract == "rich" else _valid_payload()
            event = payload["data"]["items"][0]
            event.pop("children", None)
            event.pop("is_valid", None)
            if contract == "rich":
                event.pop("summary", None)
                event["references"] = [] if parent else [1]
            return LLMResponse(content=json.dumps(payload), model="test")

        async def chat_stream(self, messages, **kwargs):
            yield "", None

    client = Client()
    adapter = OpenAILLMAdapter()
    adapter._client = LLMRetryClient(client, max_retries=0)
    limited = LimitedLLMAdapter(adapter, RuntimeGovernor(RuntimeLimits()))
    processor = _processor(limited, contract=contract, max_retries=0)
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )

    items = [SimpleNamespace(content="Acme 完成融资。")]
    prepared = processor.prepare_input(items, {}, "ARTICLE", parent=parent)
    result = await processor.process(items, {}, "ARTICLE", parent=parent)

    assert client.request is not None
    if output_mode == "json_schema":
        assert (
            json.loads(prepared.provider_schema_json)
            == client.request["response_format"]["json_schema"]["schema"]
        )
    event = result["data"]["items"][0]
    assert event["children"] == []
    assert event["is_valid"] is True
    if contract == "rich":
        assert event["summary"] == ""


def test_extraction_reuse_invalidates_when_only_provider_schema_changes(monkeypatch):
    from aimlab.sag._source_reuse import extraction_fingerprint
    from aimlab.sag.core.adapters.models import ModelReuseIdentity
    from aimlab.sag.modules.extract import processor as processor_module

    processor = _processor(SimpleNamespace(supports_provider_response_schema=True))
    identity = ModelReuseIdentity("test", "http://local", "model", "{}", "v1")

    def prepared():
        return processor.prepare_input(
            [SimpleNamespace(content="Acme 完成融资。")],
            {},
            "ARTICLE",
            reference_time="2026-10-08 00:00",
        )

    def key(value):
        return extraction_fingerprint(
            value, identity=identity, entity_contract="test", semantic_options={}
        )

    strict_input = prepared()
    original = processor_module.extraction_response_schema

    def changed_provider_schema(*args, **kwargs):
        schema = original(*args, **kwargs)
        if kwargs.get("for_provider"):
            schema["$defs"]["ExtractedEvent"]["required"].remove("children")
        return schema

    monkeypatch.setattr(processor_module, "extraction_response_schema", changed_provider_schema)
    relaxed_input = prepared()

    assert strict_input.messages_json == relaxed_input.messages_json
    assert strict_input.schema_json == relaxed_input.schema_json
    assert key(strict_input) is not None
    assert key(strict_input) != key(relaxed_input)


@pytest.mark.parametrize(
    "adapter_kind", ["plain", "limited", "default_subclass", "limited_subclass"]
)
async def test_extraction_preserves_custom_adapter_request_contract(adapter_kind):
    from aimlab.sag.config import RuntimeLimits
    from aimlab.sag.core.adapters.defaults import OpenAILLMAdapter
    from aimlab.sag.core.adapters.limited import LimitedLLMAdapter
    from aimlab.sag.runtime import RuntimeGovernor

    class CustomAdapter:
        async def chat_with_schema(self, messages, response_schema, **kwargs):
            assert kwargs == {}
            assert "children" not in response_schema["$defs"]["ExtractedEvent"]["required"]
            return _valid_payload()

    adapter = CustomAdapter()
    governor = RuntimeGovernor(RuntimeLimits())
    if adapter_kind == "default_subclass":

        class LegacyDefault(OpenAILLMAdapter):
            chat_with_schema_once = CustomAdapter.chat_with_schema

        llm = LegacyDefault()
    elif adapter_kind == "limited_subclass":

        class LegacyLimited(LimitedLLMAdapter):
            chat_with_schema_once = CustomAdapter.chat_with_schema

        llm = LegacyLimited(OpenAILLMAdapter(), governor)
    elif adapter_kind == "limited":
        llm = LimitedLLMAdapter(adapter, governor)
    else:
        llm = adapter
    processor = _processor(llm, max_retries=0)
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )
    result = await processor.process([SimpleNamespace(content="Acme 完成融资。")], {}, "ARTICLE")
    assert result["data"]["items"][0]["children"] == []


async def test_processor_repairs_reference_outside_current_input_range() -> None:
    class LLM:
        def __init__(self) -> None:
            self.calls: list[list] = []

        async def chat_with_schema_once(self, messages, response_schema=None, **kwargs):
            del response_schema
            self.calls.append(messages)
            payload = _normal_payload()
            payload["data"]["items"][0]["references"] = [7] if len(self.calls) == 1 else [1]
            return payload

    llm = LLM()
    processor = _processor(llm, contract="rich", max_retries=1)
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )

    result = await processor.process(
        [SimpleNamespace(content="Acme 完成融资。")],
        {"document_title": "Acme"},
        "ARTICLE",
    )

    assert result["data"]["items"][0]["references"] == [1]
    assert "本次调用只允许 1..1" in llm.calls[0][0].content
    assert "不得使用段落号" in llm.calls[0][0].content
    assert "有效事项必须至少引用一个输入片段" in llm.calls[1][-1].content


async def test_processor_validation_issue_counts_aggregate_across_retries() -> None:
    """record_issues() 与 extractor.py 的 merge 路径有覆盖测试。

    processor 每次重试都累计 issue.code 出现次数；这里触发两轮 entity_count_out_of_range
    再成功，确保 validation_issue_counts 正确合计。
    """

    class LLM:
        def __init__(self) -> None:
            self.calls: list = []

        async def chat_with_schema_once(self, messages, response_schema=None):
            del response_schema
            self.calls.append(messages)
            if len(self.calls) <= 2:
                return _valid_payload(entities=[])
            return _valid_payload()

    llm = LLM()
    processor = _processor(llm, max_retries=3)
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )

    result = await processor.process(
        [SimpleNamespace(content="Acme 完成融资。")],
        {"document_title": "Acme"},
        "ARTICLE",
    )

    assert result["data"]["items"][0]["title"] == "Acme 融资"
    assert processor.stats.generation_attempts == 3
    assert processor.stats.validation_issue_counts.get("entity_count_out_of_range", 0) == 2


async def test_processor_rich_contract_missing_reason_retries() -> None:
    class LLM:
        def __init__(self) -> None:
            self.calls: list[list] = []

        async def chat_with_schema_once(self, messages, response_schema=None, **kwargs):
            del response_schema
            self.calls.append(messages)
            if len(self.calls) == 1:
                return _normal_payload(with_reason=False)
            return _normal_payload()

    llm = LLM()
    processor = _processor(llm, contract="rich", max_retries=5)
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )

    result = await processor.process(
        [SimpleNamespace(content="Acme 完成融资。")],
        {"document_title": "Acme"},
        "ARTICLE",
    )

    assert result["data"]["items"][0]["reason"]
    assert processor.stats.generation_attempts == 2
    assert processor.stats.validation_retry_count == 1
    assert "reason" in str(llm.calls[-1][-1].content)


async def test_processor_repairs_bounded_provider_schema_issue() -> None:
    class LLM:
        def __init__(self) -> None:
            self.calls: list[list] = []

        async def chat_with_schema_once(self, messages, response_schema=None, **kwargs):
            del response_schema
            self.calls.append(messages)
            if len(self.calls) == 1:
                raise LLMStructuredOutputError(
                    code="schema_maximum",
                    path="$.data.items[0].references[0]",
                    expected=1,
                    actual=7,
                )
            return _normal_payload()

    llm = LLM()
    processor = _processor(llm, contract="rich", max_retries=1)
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )

    result = await processor.process(
        [SimpleNamespace(content="Acme 完成融资。")],
        {"document_title": "Acme"},
        "ARTICLE",
    )

    assert result["data"]["items"][0]["references"] == [1]
    repair = llm.calls[1][-1].content
    assert "schema_maximum" not in repair  # code is operational telemetry, not prompt prose
    assert "$.data.items[0].references[0]" in repair
    assert "expected=1" in repair
    assert "actual=7" in repair


@pytest.mark.parametrize("policy", ["raise", "drop_event"])
@pytest.mark.parametrize(
    ("references", "expected", "issue"),
    [
        ([1, 129], [1], None),
        ([128, 129, 1], [128, 1], None),
        ([129], [], "references_empty"),
        ([1, 129, 1], [], "references_duplicate"),
        ([1, "129"], [], "schema_int_type"),
    ],
)
async def test_rich_reference_repair_through_structured_client(policy, references, expected, issue):
    import json

    from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
    from aimlab.sag.core.ai.models import LLMResponse

    class Client(BaseLLMClient):
        def __init__(self):
            self.config = SimpleNamespace(structured_output_mode="json_schema")
            self.calls = 0
            self.request = None

        async def chat(self, messages, **kwargs):
            self.calls += 1
            self.request = kwargs
            assert "validate_response_schema" not in kwargs
            payload = _normal_payload()
            payload["data"]["items"][0]["references"] = references
            return LLMResponse(content=json.dumps(payload), model="test")

        async def chat_stream(self, messages, **kwargs):
            yield "", None

    client = Client()
    processor = _processor(
        LLMRetryClient(client, max_retries=0),
        contract="rich",
        on_contract_violation=policy,
        max_retries=1,
    )
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )
    call = processor.process(
        [SimpleNamespace(content="Acme 完成融资。") for _ in range(128)], {}, "ARTICLE"
    )
    if issue and policy == "raise":
        with pytest.raises(ExtractionRetryExhausted):
            await call
        assert client.calls == 2
        assert processor.stats.validation_retry_count == 1
    else:
        result = await call
        if issue:
            assert result["data"]["items"] == []
            assert processor.stats.events_dropped == 1
        else:
            assert result["data"]["items"][0]["references"] == expected
            assert processor.stats.events_dropped == 0
        assert client.calls == 1
        assert processor.stats.validation_retry_count == 0
    if issue:
        assert issue in processor.stats.validation_issue_counts
    schema = client.request["response_format"]["json_schema"]["schema"]
    assert (
        schema["$defs"]["FullExtractedEvent"]["properties"]["references"]["items"]["maximum"] == 128
    )


@pytest.mark.parametrize("payload_kind", ["mixed", "all_bad", "empty", "envelope", "parent"])
async def test_drop_event_processor_uses_real_structured_parser(payload_kind):
    import json

    from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
    from aimlab.sag.core.ai.models import LLMResponse

    class Client(BaseLLMClient):
        def __init__(self):
            self.config = SimpleNamespace(structured_output_mode="json_schema")
            self.calls = 0
            self.request = None

        async def chat(self, messages, **kwargs):
            self.calls += 1
            self.request = kwargs
            assert "validate_response_schema" not in kwargs
            good = _valid_payload()["data"]["items"][0]
            bad = {**good, "content": ""}
            payload = {
                "mixed": {"type": "response", "data": {"items": [bad, good]}},
                "all_bad": {"type": "response", "data": {"items": [bad]}},
                "empty": {"type": "response", "data": {"items": []}},
                "envelope": {"type": "response", "data": {"items": "bad"}},
                "parent": {"type": "response", "data": {"items": [bad]}},
            }[payload_kind]
            return LLMResponse(content=json.dumps(payload), model="test")

        async def chat_stream(self, messages, **kwargs):
            yield "", None

    client = Client()
    llm = LLMRetryClient(client, max_retries=0)
    processor = _processor(llm, on_contract_violation="drop_event", max_retries=1)
    await processor.initialize(
        [SimpleNamespace(type="organization", name="Organization", description="Organization")]
    )
    call = processor.process(
        [SimpleNamespace(content="Acme 完成融资。")],
        {},
        "ARTICLE",
        parent=payload_kind == "parent",
    )
    if payload_kind in {"envelope", "parent"}:
        with pytest.raises(ExtractionRetryExhausted):
            await call
        assert client.calls == 2
        assert processor.stats.validation_retry_count == 1
    else:
        result = await call
        assert len(result["data"]["items"]) == int(payload_kind == "mixed")
        assert client.calls == 1
        assert processor.stats.validation_retry_count == 0
        assert processor.stats.events_dropped == int(payload_kind != "empty")
        assert processor.stats.events_seen == {"mixed": 2, "all_bad": 1, "empty": 0}[payload_kind]
        assert processor.stats.events_kept == int(payload_kind == "mixed")
    # Deferring local validation must not weaken generation guidance.
    schema = client.request["response_format"]["json_schema"]["schema"]
    assert schema["$defs"]["ExtractedEvent"]["properties"]["content"]["minLength"] == 1
