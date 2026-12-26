"""P1-4 统一错误模型:结构化 SagError 字段、类级默认值、序列化与边界归一化。"""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

import pytest

from aimlab.sag.exceptions import (
    ConfigError,
    ErrorCode,
    LLMRateLimitError,
    LLMTimeoutError,
    SagError,
    SearchError,
    StorageInitializationRequiredError,
    StorageSchemaMismatchError,
    VectorSyncError,
)


def test_sag_error_defaults_are_populated() -> None:
    """零改动构造时,七个字段全部有确定默认值。"""
    err = SagError("boom")
    assert err.message == "boom"
    assert err.code == "sag.error"
    assert err.operation is None
    assert err.stage is None
    assert err.retryable is False
    assert err.provider is None
    assert err.item_id is None
    assert err.details == {}
    assert err.cause is None


def test_class_level_defaults_flow_into_fields() -> None:
    """类属性 _code/_retryable 自动回落,调用点无需改动。"""
    timeout = LLMTimeoutError("OpenAI 调用超时")
    assert timeout.code == ErrorCode.LLM_TIMEOUT
    assert timeout.retryable is True

    rate_limit = LLMRateLimitError("rate limited")
    assert rate_limit.code == ErrorCode.LLM_RATE_LIMIT
    assert rate_limit.retryable is True

    search = SearchError("scope 为空")
    assert search.code == ErrorCode.SEARCH
    assert search.operation == "search"


def test_instance_overrides_class_defaults() -> None:
    """实例级 kwargs 覆盖类级默认值。"""
    err = SagError("x", code="my.code", operation="ingest", stage="parse", retryable=True)
    assert err.code == "my.code"
    assert err.operation == "ingest"
    assert err.stage == "parse"
    assert err.retryable is True


def test_full_fields_and_cause_chain() -> None:
    cause = ValueError("underlying")
    err = SagError(
        "wrapped",
        code="sag.foo",
        provider="openai",
        item_id="chunk-1",
        details={"attempt": 2},
        cause=cause,
    )
    assert err.provider == "openai"
    assert err.item_id == "chunk-1"
    assert err.details == {"attempt": 2}
    assert err.cause is cause
    assert err.__cause__ is cause


def test_to_dict_is_json_safe() -> None:
    err = SagError("x", code="sag.foo", provider="pgvector", cause=ValueError("boom"))
    d = err.to_dict()
    assert d["type"] == "SagError"
    assert d["code"] == "sag.foo"
    assert d["provider"] == "pgvector"
    assert d["retryable"] is False
    assert d["cause"] == {"type": "ValueError", "message": "boom"}
    # cause 摘要不泄漏原始异常对象
    assert not isinstance(d["cause"], BaseException)


def test_str_includes_code_prefix() -> None:
    assert str(SagError("boom", code="sag.foo")) == "[sag.foo] boom"


def test_wrap_is_idempotent_for_sag_error() -> None:
    original = SagError("already structured", code="sag.x")
    assert SagError.wrap(original) is original


def test_wrap_normalizes_bare_exception() -> None:
    wrapped = SagError.wrap(ValueError("raw"), operation="search")
    assert isinstance(wrapped, SagError)
    assert wrapped.code == "sag.unexpected"
    assert wrapped.operation == "search"
    assert wrapped.cause is not None
    assert wrapped.__cause__ is not None


def test_missing_capability_error_is_sag_error() -> None:
    from aimlab.sag.core.adapters.capabilities import MissingCapabilityError

    err = MissingCapabilityError("x", capability="lexical_search", provider="pgvector")
    assert isinstance(err, SagError)
    assert err.code == "sag.adapter.capability"
    assert err.provider == "pgvector"
    assert err.details == {"capability": "lexical_search"}


def test_extraction_validation_error_uses_the_unified_error_hierarchy() -> None:
    from aimlab.sag.modules.extract.schema import (
        ExtractionValidationError,
        ExtractionValidationIssue,
    )

    issue = ExtractionValidationIssue(code="required", path="$.title", message="Field required")
    err = ExtractionValidationError([issue])

    assert isinstance(err, SagError)
    assert err.code == ErrorCode.EXTRACTION_VALIDATION
    assert err.operation == "extract"
    assert err.stage == "extract"
    assert err.details["issues"] == [
        {
            "code": "required",
            "path": "$.title",
            "message": "Field required",
            "expected": None,
            "actual": None,
        }
    ]


def test_all_project_error_classes_derive_from_sag_error() -> None:
    """静态扫描项目定义的错误类，防止以后重新引入平行异常层级。"""

    source_root = Path(__file__).resolve().parents[2] / "src" / "aimlab" / "sag"
    bases_by_name: dict[str, set[str]] = {}
    locations: dict[str, str] = {}

    for path in source_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if not node.name.endswith(("Error", "Exception")):
                continue
            bases = {base.id for base in node.bases if isinstance(base, ast.Name)}
            bases_by_name[node.name] = bases
            locations[node.name] = f"{path.relative_to(source_root)}:{node.lineno}"

    def derives_from_sag_error(name: str, seen: set[str] | None = None) -> bool:
        if name == "SagError":
            return True
        visited = set(seen or ())
        if name in visited:
            return False
        visited.add(name)
        return any(derives_from_sag_error(base, visited) for base in bases_by_name.get(name, set()))

    violations = {
        name: locations[name]
        for name in bases_by_name
        if name != "SagError" and not derives_from_sag_error(name)
    }
    assert violations == {}


def test_public_modules_do_not_explicitly_raise_builtin_errors() -> None:
    """Public SAG code must classify authored failures with SagError subclasses."""

    source_root = Path(__file__).resolve().parents[2] / "src" / "aimlab" / "sag"
    public_paths = [
        path for path in source_root.rglob("*.py") if "toolgood_words" not in path.parts
    ]
    builtin_errors = {
        "AssertionError",
        "Exception",
        "FileNotFoundError",
        "ImportError",
        "IndexError",
        "KeyError",
        "NotImplementedError",
        "RuntimeError",
        "TypeError",
        "ValueError",
    }
    violations: list[str] = []

    for path in public_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        shadowed_names = {
            alias.asname or alias.name
            for node in tree.body
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        shadowed_names.update(node.name for node in tree.body if isinstance(node, ast.ClassDef))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
                continue
            if (
                isinstance(node.exc.func, ast.Name)
                and node.exc.func.id in builtin_errors
                and node.exc.func.id not in shadowed_names
            ):
                violations.append(
                    f"{path.relative_to(source_root)}:{node.lineno}:{node.exc.func.id}"
                )

    assert violations == []


@pytest.mark.parametrize(
    "module_name",
    [
        "aimlab.sag",
        "aimlab.sag.pipeline",
        "aimlab.sag.storage",
        "aimlab.sag.guard",
        "aimlab.sag.core.adapters",
        "aimlab.sag.core.ai",
        "aimlab.sag.models",
        "aimlab.sag.modules.extract",
        "aimlab.sag.modules.load",
        "aimlab.sag.modules.search",
    ],
)
def test_all_exported_pydantic_models_use_sag_validation_boundary(module_name: str) -> None:
    from pydantic import BaseModel

    from aimlab.sag.validation import SagBaseModel, SagBaseSettings

    module = importlib.import_module(module_name)
    violations: list[str] = []
    for name in getattr(module, "__all__", ()):
        exported = getattr(module, name)
        if isinstance(exported, type) and issubclass(exported, BaseModel):
            if not issubclass(exported, SagBaseModel | SagBaseSettings):
                violations.append(name)
    assert violations == []


def test_extraction_schema_models_use_sag_validation_boundary() -> None:
    from pydantic import BaseModel

    from aimlab.sag.modules.extract import schema
    from aimlab.sag.validation import SagBaseModel

    violations = [
        name
        for name, model in vars(schema).items()
        if isinstance(model, type)
        and model.__module__ == schema.__name__
        and issubclass(model, BaseModel)
        and not issubclass(model, SagBaseModel)
    ]
    assert violations == []


def test_validation_errors_are_aggregated_and_redacted() -> None:
    from pydantic import field_validator

    from aimlab.sag.exceptions import ValidationError as SagValidationError
    from aimlab.sag.validation import SagBaseModel

    secret = "sk-live-VALIDATION-SECRET"

    class ValidationFixture(SagBaseModel):
        first: str
        second: str

        @field_validator("first", "second")
        @classmethod
        def reject_secret(cls, value: str) -> str:
            raise SagValidationError(f"invalid secret: {value}")

    with pytest.raises(SagError) as caught:
        ValidationFixture(first=secret, second=secret)

    error = caught.value
    assert error.message == "ValidationFixture validation failed"
    assert [item["loc"] for item in error.details["errors"]] == [["first"], ["second"]]
    assert all(set(item) == {"type", "loc", "msg"} for item in error.details["errors"])
    assert secret not in json.dumps(error.to_dict(), ensure_ascii=False)


def test_settings_source_errors_are_config_errors_and_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aimlab.sag.validation import SagBaseSettings

    secret = "sk-live-SETTINGS-SECRET"

    class SettingsFixture(SagBaseSettings):
        values: list[int]

    monkeypatch.setenv("VALUES", secret)
    with pytest.raises(ConfigError) as caught:
        SettingsFixture()

    error = caught.value
    assert error.details == {"model": "SettingsFixture", "error_type": "SettingsError"}
    assert secret not in json.dumps(error.to_dict(), ensure_ascii=False)


def test_public_model_validation_is_always_a_sag_error() -> None:
    from aimlab.sag.pipeline import ChunkOptions, SearchRequest, SourceDescriptor

    invalid_constructors = (
        lambda: ChunkOptions(max_tokens=1),
        lambda: SourceDescriptor(source_type="unknown"),
        lambda: SearchRequest(query=""),
        lambda: ChunkOptions(1),
    )

    for construct in invalid_constructors:
        with pytest.raises(SagError) as caught:
            construct()
        assert caught.value.code in {ErrorCode.VALIDATION, "sag.invalid_input"}


def test_public_model_classmethods_and_assignment_use_sag_error() -> None:
    from aimlab.sag.pipeline import ChunkOptions, SourceDescriptor

    with pytest.raises(SagError) as invalid_payload:
        SourceDescriptor.model_validate({"source_type": "unknown"})
    assert invalid_payload.value.code == ErrorCode.VALIDATION

    options = ChunkOptions()
    with pytest.raises(SagError) as frozen_assignment:
        options.max_tokens = 100  # type: ignore[misc]
    assert frozen_assignment.value.code == ErrorCode.VALIDATION


async def test_async_public_boundary_normalizes_bare_errors() -> None:
    from aimlab.sag.engine import _normalize_errors

    @_normalize_errors("parse")
    async def fail() -> None:
        raise ValueError("bad input")

    with pytest.raises(SagError) as caught:
        await fail()

    assert caught.value.operation == "parse"
    assert caught.value.code == ErrorCode.UNEXPECTED
    assert isinstance(caught.value.cause, ValueError)


async def test_public_boundary_enriches_existing_sag_error_operation() -> None:
    from aimlab.sag.engine import _normalize_errors

    original = SagError("structured", code="sag.structured")

    @_normalize_errors("index")
    async def fail() -> None:
        raise original

    with pytest.raises(SagError) as caught:
        await fail()

    assert caught.value is original
    assert caught.value.operation == "index"


def test_sync_public_boundary_normalizes_bare_errors() -> None:
    from aimlab.sag.engine import _normalize_sync_errors

    @_normalize_sync_errors("resources")
    def fail() -> None:
        raise RuntimeError("not started")

    with pytest.raises(SagError) as caught:
        fail()

    assert caught.value.operation == "resources"
    assert caught.value.code == ErrorCode.UNEXPECTED
    assert isinstance(caught.value.cause, RuntimeError)


def test_pipeline_error_legacy_kwargs_routed_to_details() -> None:
    from aimlab.sag.pipeline.errors import PipelineError

    err = PipelineError(
        "pipeline failed",
        stage="extract",
        code="extraction_rolled_back",
        run_id="run-1",
        retryable=True,
        item_id="evt-1",
        provider="openai",
        partial_result={"partial": True},
        cause_summary="RuntimeError",
    )
    assert err.code == "extraction_rolled_back"
    assert err.stage == "extract"
    assert err.retryable is True
    assert err.item_id == "evt-1"
    assert err.provider == "openai"
    assert err.details["run_id"] == "run-1"
    assert err.details["partial_result"] == {"partial": True}
    assert err.details["cause_summary"] == "RuntimeError"


def test_legacy_custom_init_attributes_preserved() -> None:
    """既有自定义 __init__ 的附加属性(diffs/missing_objects/failed_ids)不变。"""
    schema = StorageSchemaMismatchError("schema 不一致", diffs=["data_source"])
    assert schema.diffs == ["data_source"]
    assert "data_source" in str(schema)
    assert schema.code == ErrorCode.STORAGE_SCHEMA

    init = StorageInitializationRequiredError("缺表", missing_objects=["data_source"])
    assert init.missing_objects == ["data_source"]
    assert init.code == ErrorCode.STORAGE_INIT

    sync = VectorSyncError(provider="fake-vector", collection="c", failed_ids=["a", "a", "b"])
    assert sync.provider == "fake-vector"
    assert sync.collection == "c"
    assert sync.failed_ids == ("a", "b")
    assert sync.code == ErrorCode.VECTOR_SYNC


@pytest.mark.parametrize("exc", [LLMTimeoutError("t"), SagError("x"), SearchError("s")])
def test_all_public_errors_are_sag_error(exc: SagError) -> None:
    assert isinstance(exc, SagError)
    assert isinstance(exc.code, str)
    assert isinstance(exc.to_dict(), dict)


def test_legacy_subclass_code_not_clobbered_by_base_init() -> None:
    """vendored 核心中旧式 self.code 赋值改为 code= 传参后不再被基类默认值覆盖。

    回归背景:基类 SagError.__init__ 无条件写 self.code,子类若在 super().__init__
    之前赋 self.code 会被覆盖为类级默认(如 "sag.extract"),导致
    _pipeline_adapters.py 的 article_summary_failed 判断永不命中。
    """
    from aimlab.sag.modules.extract.extractor import (
        ArticleSummaryBatchError,
        ParentSummaryBatchError,
    )
    from aimlab.sag.modules.extract.processor import ExtractionRetryExhausted

    assert ArticleSummaryBatchError(RuntimeError("boom")).code == "article_summary_failed"

    parent = ParentSummaryBatchError(RuntimeError("x"), stats={})
    assert parent.code == "parent_summary_failed"
    assert parent.failures[0]["code"] == "parent_summary_failed"

    assert ExtractionRetryExhausted(attempts=2, issues=()).code == "extraction_retry_exhausted"
