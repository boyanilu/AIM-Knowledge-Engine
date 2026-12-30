from __future__ import annotations

import json

import jsonschema
import pytest

from aimlab.sag.exceptions import InvalidInputError, SagError
from aimlab.sag.modules.extract.schema import (
    ExtractionValidationError,
    extraction_response_schema,
    response_to_dict,
    validate_extraction_response,
)


def _payload(items: list[dict] | None = None) -> dict:
    return {
        "type": "response",
        "data": {
            "items": items if items is not None else [],
        },
    }


def _event(**overrides) -> dict:
    event = {
        "title": "Acme 完成融资",
        "content": "Acme 完成新一轮融资，Pebblebed 参与投资。",
        "entities": [{"type": "organization", "name": "Acme", "description": "融资方"}],
        "is_valid": True,
        "children": [],
    }
    event.update(overrides)
    return event


def _validate(payload: dict, **overrides):
    options = {
        "input_item_count": 2,
        "max_events": 20,
        "min_entities": 1,
        "max_entities": 20,
        "valid_entity_types": {"organization"},
        "mode": "minimal",
    }
    options.update(overrides)
    return validate_extraction_response(payload, **options)


def test_direct_extraction_model_validation_uses_sag_error_boundary() -> None:
    from aimlab.sag.modules.extract.schema import ExtractionResponse

    with pytest.raises(SagError) as caught:
        ExtractionResponse(type="response", data={"items": [{"title": "secret-token"}]})

    assert caught.value.code == "sag.validation"
    assert "secret-token" not in json.dumps(caught.value.to_dict(), ensure_ascii=False)


def test_extraction_validation_converts_sag_errors_to_repairable_issues() -> None:
    secret = "sk-live-EXTRACTION-SECRET"

    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_event(provider_token=secret)]))

    error = caught.value
    assert isinstance(error, SagError)
    assert error.issues[0].message == "Input validation failed"
    assert secret not in json.dumps(error.to_dict(), ensure_ascii=False)


def test_canonical_schema_round_trip_and_forbids_extra_fields() -> None:
    response = _validate(_payload([_event()]))
    assert response_to_dict(response)["data"]["items"][0]["title"] == "Acme 完成融资"
    assert extraction_response_schema("minimal")["additionalProperties"] is False

    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_event(relation="funded_by")]))
    assert caught.value.issues[0].code == "schema_extra_forbidden"


def test_rich_contract_bounds_references_to_current_input() -> None:
    """references 的运行时边界同时进入 provider schema 和语义校验。"""
    rich = {"mode": "rich", "valid_entity_types": {"organization"}}

    ok = _validate(
        _payload(
            [_event(summary="Acme 完成融资", reason="片段 1 给出融资事实", references=[1, 2])]
        ),
        **rich,
    )
    assert response_to_dict(ok)["data"]["items"][0]["references"] == [1, 2]

    for references, code in (
        ([], "references_empty"),
        ([1, 1], "references_duplicate"),
        ([3], "references_empty"),
    ):
        with pytest.raises(ExtractionValidationError) as caught:
            _validate(
                _payload([_event(summary="摘要", reason="理由", references=references)]),
                **rich,
            )
        assert any(issue.code == code for issue in caught.value.issues), (
            f"{references} 应触发 {code}，实际 {[i.code for i in caught.value.issues]}"
        )


@pytest.mark.parametrize("references", [[1], [3]])
def test_parent_events_must_not_carry_references(references) -> None:
    with pytest.raises(ExtractionValidationError) as caught:
        _validate(
            _payload([_event(summary="摘要", reason="理由", references=references)]),
            mode="rich",
            parent=True,
        )
    assert any(issue.code == "parent_references_not_empty" for issue in caught.value.issues)


@pytest.mark.parametrize("policy", ["raise", "drop_event"])
def test_reference_repair_preserves_order_children_and_original_payload(policy) -> None:
    payload = _payload(
        [
            _rich_event(
                references=[129, 128, 0, 1, -1],
                children=[_rich_event(references=[2, 129, 1])],
            )
        ]
    )
    original = json.dumps(payload)
    response = _validate(
        payload,
        mode="rich",
        input_item_count=128,
        on_contract_violation=policy,
    )
    assert response.data.items[0].references == (128, 1)
    assert response.data.items[0].children[0].references == (2, 1)
    assert json.dumps(payload) == original


@pytest.mark.parametrize(
    ("references", "overrides", "code"),
    [
        ([129, 0, -1], {}, "references_empty"),
        ([1, 129, 1], {}, "references_duplicate"),
        ([1, "129"], {}, "schema_int_type"),
        ([1, True], {}, "schema_int_type"),
        ([1, 129.0], {}, "schema_int_type"),
        ([1, None], {}, "schema_int_type"),
        ("1,129", {}, "schema_tuple_type"),
        ([1, 129], {"reason": ""}, "schema_string_too_short"),
        ([1, 129], {"content": ""}, "schema_string_too_short"),
        ([1, 129], {"entities": []}, "entity_count_out_of_range"),
    ],
)
def test_reference_repair_keeps_other_validation(references, overrides, code) -> None:
    with pytest.raises(ExtractionValidationError) as caught:
        _validate(
            _payload([_rich_event(references=references, **overrides)]),
            mode="rich",
            input_item_count=128,
        )
    assert code in {issue.code for issue in caught.value.issues}


def test_deferred_schema_check_uses_repaired_raw_values() -> None:
    with pytest.raises(ExtractionValidationError) as caught:
        _validate(
            _payload([_rich_event(references=[1, 129], is_valid="true")]),
            mode="rich",
            input_item_count=128,
            response_schema=extraction_response_schema("rich", input_item_count=128),
        )
    assert caught.value.issues[0].code == "schema_type"
    assert caught.value.issues[0].path == "$.data.items[0].is_valid"


def test_provider_schema_is_mode_keyed_and_closed() -> None:
    for mode in ("minimal", "rich"):
        schema = extraction_response_schema(mode)
        assert schema["additionalProperties"] is False
    rich_event = extraction_response_schema("rich")["$defs"]["FullExtractedEvent"]
    assert "references" in rich_event["properties"]
    assert "reason" in rich_event["required"]
    minimal_event = extraction_response_schema("minimal")["$defs"]["ExtractedEvent"]
    assert "references" not in minimal_event["properties"]


def test_provider_schema_carries_current_reference_range() -> None:
    schema = extraction_response_schema("rich", input_item_count=2)
    references = schema["$defs"]["FullExtractedEvent"]["properties"]["references"]

    assert references["minItems"] == 1
    assert "uniqueItems" not in references
    assert references["items"]["minimum"] == 1
    assert references["items"]["maximum"] == 2
    assert "1..2" in references["description"]

    parent_schema = extraction_response_schema("rich", input_item_count=2, parent=True)
    parent_references = parent_schema["$defs"]["FullExtractedEvent"]["properties"]["references"]
    assert parent_references["maxItems"] == 0


@pytest.mark.parametrize("mode", ["minimal", "rich"])
@pytest.mark.parametrize("parent", [False, True])
def test_extraction_provider_schema_requires_fields_preserving_local_defaults(mode, parent) -> None:
    local_schema = extraction_response_schema(mode, input_item_count=2, parent=parent)
    original = json.dumps(local_schema, sort_keys=True)
    provider_schema = extraction_response_schema(
        mode, input_item_count=2, parent=parent, for_provider=True
    )

    for definition in [provider_schema, *provider_schema["$defs"].values()]:
        assert set(definition["required"]) == set(definition["properties"])
    event_name = "FullExtractedEvent" if mode == "rich" else "ExtractedEvent"
    assert "children" not in local_schema["$defs"][event_name]["required"]
    assert json.dumps(local_schema, sort_keys=True) == original
    event = _event()
    if mode == "rich":
        event.update(reason="原文记载融资事实", summary="", references=[] if parent else [2])
        assert (
            provider_schema["$defs"][event_name]["properties"]["references"]
            == (local_schema["$defs"][event_name]["properties"]["references"])
        )
    # 引用到递归事件定义的空 children 仍是合法输出。
    jsonschema.validate(_payload([event]), provider_schema)
    del event["children"]
    del event["is_valid"]
    jsonschema.validate(_payload([event]), local_schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(_payload([event]), provider_schema)


def test_grounding_heuristic_is_gone_and_input_items_is_not_accepted() -> None:
    """Accept events without token overlap and reject the removed input_items argument."""
    unrelated = _rich_event(
        title="OpenAI 发布模型",
        content="OpenAI 正式发布 GPT-5 大语言模型。",
        references=[1],
    )
    response = _validate(_payload([unrelated]), mode="rich")
    assert response.data.items[0].is_valid is True

    with pytest.raises(TypeError, match="input_items"):
        _validate(_payload([_event()]), input_items=("无关文本",))


def test_input_item_count_must_be_at_least_one() -> None:
    """0 会让 rich 模式每个引用都撞上 reference_out_of_range，把重试全部烧光。

    这属于调用方传错元数据，应当立刻以 InvalidInputError 暴露，而不是伪装成模型输出错误。
    """
    with pytest.raises(InvalidInputError, match="input_item_count"):
        _validate(_payload([_event()]), input_item_count=0)


def test_response_metadata_is_not_required_or_validated() -> None:
    payload = _payload([_event()])
    payload["data"]["meta"] = {"reason": None, "confidence": "not-a-number"}
    payload["data"]["confidence"] = 1.0

    data_schema = extraction_response_schema("minimal")["$defs"]["ExtractionResponseData"]
    response = _validate(payload)

    assert set(data_schema["properties"]) == {"items"}
    assert data_schema["required"] == ["items"]
    assert set(response_to_dict(response)["data"]) == {"items"}


def test_semantic_validation_checks_entity_limits() -> None:
    """minimal 契约已移除 references 校验；只校验实体数量。"""
    with pytest.raises(ExtractionValidationError) as caught:
        _validate(
            _payload(
                [
                    _event(
                        entities=[
                            {
                                "type": "unknown",
                                "name": "unknown",
                                "description": "filtered before counting",
                            }
                        ],
                    )
                ]
            )
        )

    codes = {issue.code for issue in caught.value.issues}
    assert codes == {"entity_count_out_of_range"}


@pytest.mark.parametrize("policy", ["raise", "drop_event"])
def test_entity_limits_count_normalized_persistable_associations(policy):
    from aimlab.sag.modules.extract.schema import ExtractionValidationReport

    first = {"type": "organization", "name": " A ", "description": "first"}
    duplicate = {**first, "name": "a", "description": "second"}
    second = {**first, "name": "7"}
    entities = [{**first, "type": "unknown"}, first, duplicate, second]
    options = {"min_entities": 2, "max_entities": 2, "on_contract_violation": policy}
    result = _validate(_payload([_event(entities=entities)]), **options)
    assert [(e.name, e.description) for e in result.data.items[0].entities] == [
        ("A", "first、second"),
        ("7", "first"),
    ]

    payload = _payload([_event(entities=[first, duplicate])])
    if policy == "raise":
        with pytest.raises(ExtractionValidationError) as exc:
            _validate(payload, **options)
        issue = exc.value.issues[0]
    else:
        report = ExtractionValidationReport()
        assert not _validate(payload, report=report, **options).data.items
        issue = report.issues[0]
    assert (issue.code, issue.actual) == ("entity_count_out_of_range", 1)


def test_entities_over_limit_are_truncated_in_original_order() -> None:
    entities = [
        {
            "type": "organization",
            "name": f"Entity {index}",
            "description": f"Entity {index} description",
        }
        for index in range(4)
    ]
    response = _validate(
        _payload(
            [
                _event(
                    entities=entities,
                    children=[_event(title="child", entities=list(reversed(entities)))],
                )
            ]
        ),
        max_entities=2,
    )

    parent = response.data.items[0]
    assert [entity.name for entity in parent.entities] == ["Entity 0", "Entity 1"]
    assert [entity.name for entity in parent.children[0].entities] == ["Entity 3", "Entity 2"]
    assert len(response_to_dict(response)["data"]["items"][0]["entities"]) == 2


def test_recursive_events_count_toward_limit_and_depth() -> None:
    nested = _event(children=[_event(title="child", children=[_event(title="grandchild")])])
    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([nested]), max_events=2, max_depth=1)

    codes = {issue.code for issue in caught.value.issues}
    assert "max_events_exceeded" in codes
    assert "max_depth_exceeded" in codes


def test_empty_noise_response_is_valid() -> None:
    assert _validate(_payload()).data.items == ()


def test_parent_response_requires_one_flat_item_with_no_children() -> None:
    parent = _event(children=[])
    response = _validate(_payload([parent]), parent=True)
    assert len(response.data.items) == 1

    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_event(children=[_event()])]), parent=True)
    assert caught.value.issues[0].code == "parent_children_not_empty"

    with pytest.raises(ExtractionValidationError) as invalid:
        _validate(
            _payload([_event(entities=[], is_valid=False)]),
            parent=True,
        )
    assert invalid.value.issues[0].code == "parent_event_invalid"


def _rich_event(**overrides) -> dict:
    event = {
        "reason": "两段输入描述同一事件，合并为一个事项。",
        "title": "Acme 完成融资",
        "summary": "Acme 完成新一轮融资。",
        "content": "Acme 完成新一轮融资，Pebblebed 参与投资。",
        "references": [1, 2],
        "entities": [{"type": "organization", "name": "Acme", "description": "融资方"}],
        "is_valid": True,
        "children": [],
    }
    event.update(overrides)
    return event


def test_rich_contract_round_trip_with_reason_and_references() -> None:
    payload = _payload([_rich_event()])
    response = _validate(payload, mode="rich")
    item = response_to_dict(response)["data"]["items"][0]
    assert item["reason"].startswith("两段输入")
    assert item["summary"] == "Acme 完成新一轮融资。"
    assert item["references"] == [1, 2]

    # rich schema: reason 是第一个属性字段
    schema = extraction_response_schema(mode="rich")
    event_def = schema["$defs"]["FullExtractedEvent"]
    assert list(event_def["properties"])[0] == "reason"
    assert "reason" in event_def["required"]
    assert "references" in event_def["required"]


def test_rich_contract_requires_reason_and_references() -> None:
    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_rich_event(reason=None)]), mode="rich")
    assert caught.value.issues[0].code.startswith("schema_")

    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_rich_event(references=[])]), mode="rich")
    codes = {issue.code for issue in caught.value.issues}
    assert "references_empty" in codes


def test_rich_contract_rejects_duplicate_and_out_of_range_references() -> None:
    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_rich_event(references=[1, 1])]), mode="rich")
    assert caught.value.issues[0].code == "references_duplicate"

    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_rich_event(references=[3])]), mode="rich", input_item_count=2)
    assert caught.value.issues[0].code == "references_empty"


def test_rich_parent_requires_empty_references_and_reason() -> None:
    response = _validate(
        _payload([_rich_event(references=[])]),
        mode="rich",
        parent=True,
    )
    assert len(response.data.items) == 1

    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_rich_event(references=[1])]), mode="rich", parent=True)
    assert caught.value.issues[0].code == "parent_references_not_empty"


def test_minimal_contract_still_forbids_reason_and_references() -> None:
    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_event(reason="x")]))
    assert caught.value.issues[0].code == "schema_extra_forbidden"

    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_event(references=[1])]))
    assert caught.value.issues[0].code == "schema_extra_forbidden"


@pytest.mark.parametrize("mode", ["minimal", "rich"])
@pytest.mark.parametrize("bad_first", [True, False])
@pytest.mark.parametrize(
    "bad_fields",
    [
        {"content": "  \n "},
        {"title": None},
        {"entities": []},
        {"entities": [{"type": "unknown", "name": "X", "description": "X"}]},
        {"entities": [{"type": "organization", "name": "", "description": "X"}]},
        {"extra": "must-not-leak"},
        {"children": "bad-container"},
    ],
)
def test_drop_event_isolates_schema_and_semantic_failures(mode, bad_first, bad_fields):
    from copy import deepcopy

    from aimlab.sag.modules.extract.schema import ExtractionValidationReport

    fields = {"reason": "reason", "references": [2]} if mode == "rich" else {}
    good = _event(title="survivor", **fields)
    bad = _event(**{**fields, **bad_fields})
    payload = _payload([bad, good] if bad_first else [good, bad])
    before = deepcopy(payload)
    report = ExtractionValidationReport()
    result = _validate(payload, mode=mode, on_contract_violation="drop_event", report=report)
    assert [item.title for item in result.data.items] == ["survivor"]
    assert (report.events_seen, report.events_kept, report.events_dropped) == (2, 1, 1)
    assert report.issues[0].path.startswith(f"$.data.items[{0 if bad_first else 1}]")
    assert "must-not-leak" not in repr(report)
    assert payload == before
    if mode == "rich":
        assert result.data.items[0].references == (2,)


@pytest.mark.parametrize("references", [[], [1, 1], [3], [0], [True], ["1"]])
def test_drop_rich_reference_violation_does_not_reindex_survivor(references):
    result = _validate(
        _payload(
            [
                _rich_event(references=references),
                _rich_event(references=[2]),
            ]
        ),
        mode="rich",
        on_contract_violation="drop_event",
    )
    assert len(result.data.items) == 1
    assert result.data.items[0].references == (2,)


def test_drop_filters_entities_before_truncation_and_honors_zero_minimum():
    entities = [
        {"type": kind, "name": str(index), "description": "D"}
        for index, kind in enumerate(["unknown", "unknown", "organization", "organization"])
    ]
    result = _validate(
        _payload([_event(entities=entities)]), max_entities=1, on_contract_violation="drop_event"
    )
    assert [entity.name for entity in result.data.items[0].entities] == ["2"]
    result = _validate(
        _payload([_event(entities=entities[:2])]),
        min_entities=0,
        on_contract_violation="drop_event",
    )
    assert result.data.items[0].entities == ()


def test_drop_nested_nodes_promotes_children_without_losing_siblings():
    from aimlab.sag.modules.extract.schema import ExtractionValidationReport

    report = ExtractionValidationReport()
    result = _validate(
        _payload(
            [
                _event(
                    title="root",
                    children=[
                        _event(content="", children=[_event(title="promoted")]),
                        _event(title="sibling"),
                    ],
                ),
                _event(content="", children=[_event(title="new-root")]),
            ]
        ),
        on_contract_violation="drop_event",
        report=report,
    )
    assert [item.title for item in result.data.items] == ["root", "new-root"]
    assert [item.title for item in result.data.items[0].children] == ["promoted", "sibling"]
    assert (report.events_seen, report.events_kept, report.events_dropped) == (6, 4, 2)
    assert report.events_promoted == 2
    assert report.issues[0].path == "$.data.items[0].children[0].content"


def test_drop_depth_uses_original_tree_and_model_invalid_parent_promotes():
    result = _validate(
        _payload(
            [
                _event(
                    is_valid=False,
                    children=[_event(title="promoted", children=[_event(title="too-deep")])],
                )
            ]
        ),
        max_depth=1,
        on_contract_violation="drop_event",
    )
    assert result.data.items[0].title == "promoted"
    assert result.data.items[0].children == ()


def test_drop_all_bad_is_distinguishable_from_empty_and_samples_are_bounded():
    from aimlab.sag.modules.extract.schema import ExtractionValidationReport

    for items, seen in [([], 0), ([_event(content="")] * 25, 25), ([None, 123], 2)]:
        report = ExtractionValidationReport()
        result = _validate(_payload(items), on_contract_violation="drop_event", report=report)
        assert result.data.items == ()
        assert report.events_seen == report.events_dropped == seen
        assert report.events_kept == 0
        assert len(report.issues) == min(seen, 20)
        assert sum(report.issue_counts.values()) == seen


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"type": "wrong", "data": {"items": []}},
        {"type": "response", "data": {"items": "bad"}},
        {"type": "response", "data": {}},
        {"type": "response", "data": {"items": []}, "extra": 1},
    ],
)
def test_drop_invalid_envelope_still_raises(payload):
    with pytest.raises(ExtractionValidationError):
        _validate(payload, on_contract_violation="drop_event")


def test_drop_preserves_mode_specific_metadata_and_global_count_contract():
    payload = _payload([_event()])
    payload["data"]["meta"] = {"ignored": True}
    assert len(_validate(payload, on_contract_violation="drop_event").data.items) == 1
    payload = _payload([_rich_event()])
    payload["data"]["meta"] = {}
    with pytest.raises(ExtractionValidationError):
        _validate(payload, mode="rich", on_contract_violation="drop_event")
    with pytest.raises(ExtractionValidationError) as caught:
        _validate(_payload([_event(), _event()]), max_events=1, on_contract_violation="drop_event")
    assert caught.value.issues[0].code == "max_events_exceeded"
    with pytest.raises(ExtractionValidationError):
        _validate(_payload([_event(content="")]), parent=True, on_contract_violation="drop_event")
    with pytest.raises(InvalidInputError):
        _validate(_payload(), on_contract_violation="ignore")
