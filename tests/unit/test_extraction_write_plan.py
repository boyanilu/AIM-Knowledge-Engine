from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from aimlab.sag._pipeline_adapters import BuiltinExtractAdapter
from aimlab.sag.core.adapters import MissingCapabilityError
from aimlab.sag.core.storage.index_schemas import (
    dimensions_for_index,
    prepare_vector_for_index,
)
from aimlab.sag.exceptions import InvalidInputError, ValidationError
from aimlab.sag.modules.extract.config import (
    ExtractBaseConfig,
    ExtractionWritePlan,
)
from aimlab.sag.pipeline import (
    ExtractionExecutionOptions,
    ExtractionOptions,
    PersistedChunkSelector,
)
from aimlab.sag.pipeline.contracts import WriteStatus
from aimlab.sag.pipeline.errors import UnsupportedStageOptionError


def test_normal_and_lite_write_plans_are_manifest_driven() -> None:
    normal = ExtractionWritePlan.from_storage_mode("normal")
    lite = ExtractionWritePlan.from_storage_mode("lite")

    assert normal.write_event_vectors is True
    assert normal.write_event_title_vectors is True
    assert normal.write_entity_index is True
    assert normal.write_entity_vectors is True
    assert normal.write_event_entity_vectors is True

    assert lite.write_event_vectors is True
    assert lite.write_event_title_vectors is False
    assert lite.write_entity_index is True
    assert lite.write_entity_vectors is False
    assert lite.write_event_entity_vectors is True


def test_event_entity_vector_dimensions_follow_storage_mode() -> None:
    vector = [float(index) for index in range(256)]

    assert dimensions_for_index("normal", "event_entity_vectors", 256) == 256
    assert dimensions_for_index("normal", "event_entity_vectors", None) is None
    assert dimensions_for_index("lite", "event_entity_vectors", 256) == 128
    assert dimensions_for_index("lite", "entity_vectors", 256) == 128
    assert dimensions_for_index("lite", "event_vectors_wide", None) is None
    assert dimensions_for_index("lite", "source_chunks", None) == 1024
    assert prepare_vector_for_index("normal", "event_entity_vectors", vector) is vector
    assert prepare_vector_for_index("lite", "event_entity_vectors", vector) == vector[:128]

    with pytest.raises(InvalidInputError, match="need>=128"):
        prepare_vector_for_index("lite", "event_entity_vectors", vector[:127])
    with pytest.raises(InvalidInputError, match="after lite truncation"):
        prepare_vector_for_index("lite", "event_entity_vectors", [0.0] * 128 + [1.0])


def test_legacy_vector_switches_are_rejected() -> None:
    with pytest.raises(ValidationError, match="enable_event_vector_sync"):
        ExtractBaseConfig(
            storage_mode="normal",
            write_plan=ExtractionWritePlan.from_storage_mode("normal"),
            enable_event_vector_sync=False,
        )


def test_write_plan_must_match_storage_mode() -> None:
    with pytest.raises(ValidationError):
        ExtractBaseConfig(
            storage_mode="normal",
            write_plan=ExtractionWritePlan.from_storage_mode("lite"),
        )


@pytest.mark.parametrize("storage_mode", ["normal", "lite"])
def test_event_entity_vectors_can_be_opted_out(storage_mode: str) -> None:
    """关联索引可由调用方关闭，其余未指定项仍由 manifest 派生。"""
    default = ExtractionWritePlan.from_storage_mode(storage_mode)
    opted_out = ExtractionWritePlan.from_storage_mode(
        storage_mode,
        write_event_entity_vectors=False,
    )

    assert default.write_event_entity_vectors is True
    assert opted_out.write_event_entity_vectors is False
    # 关掉关联索引不得连带改动其他写入项
    assert default.model_dump(exclude={"write_event_entity_vectors"}) == opted_out.model_dump(
        exclude={"write_event_entity_vectors"}
    )

    config = ExtractBaseConfig(storage_mode=storage_mode, write_plan=opted_out)
    assert config.write_plan.write_event_entity_vectors is False


def test_normal_entity_vectors_can_be_opted_out() -> None:
    plan = ExtractionWritePlan.from_storage_mode(
        "normal",
        write_entity_vectors=False,
    )

    assert plan.write_entity_index is True
    assert plan.write_entity_vectors is False


def test_lite_entity_vectors_remain_disabled() -> None:
    plan = ExtractionWritePlan.from_storage_mode(
        "lite",
        write_entity_vectors=True,
    )

    assert plan.write_entity_vectors is False


def test_manifest_locked_fields_still_rejected_when_tampered() -> None:
    """放开关联索引后，manifest 锁定的其他字段仍须被拦截。"""
    tampered = ExtractionWritePlan.from_storage_mode("lite").model_copy(
        update={"write_entity_vectors": True}
    )
    with pytest.raises(ValidationError):
        ExtractBaseConfig(storage_mode="lite", write_plan=tampered)


def test_extraction_option_controls_write_plan() -> None:
    """ExtractionExecutionOptions 的开关要真正传导到 write_plan。"""
    from aimlab.sag.pipeline.options import ExtractionExecutionOptions

    assert ExtractionExecutionOptions().write_event_entity_vectors is True
    assert (
        ExtractionExecutionOptions(write_event_entity_vectors=False).write_event_entity_vectors
        is False
    )
    assert ExtractionExecutionOptions(write_entity_vectors=False).write_entity_vectors is False


def test_extraction_concurrency_never_exceeds_engine_llm_capacity() -> None:
    adapter = BuiltinExtractAdapter(
        session_factory=object(),
        extractor=object(),
        storage_mode="normal",
        embedding_dimensions=1536,
        llm_concurrency=8,
    )
    resolved = {
        "data_source_id": "ds",
        "source_id": "source",
        "physical_type": "ARTICLE",
        "source_version": "sv",
        "chunk_ids": ["chunk"],
        "generation_id": "generation",
    }

    config = adapter._build_config(  # noqa: SLF001 - adapter invariant qualification
        resolved,
        ExtractionOptions(
            execution=ExtractionExecutionOptions(max_concurrency=20, progress_interval=1),
        ),
    )

    assert config.max_concurrency == 8
    assert config.progress_interval == 1


async def test_lite_embedding_dimension_is_rejected_before_extractor_call(
    monkeypatch,
) -> None:
    called = False

    class Extractor:
        async def extract_batch(self, config):
            nonlocal called
            del config
            called = True

    adapter = BuiltinExtractAdapter(
        session_factory=object(),
        extractor=Extractor(),
        storage_mode="lite",
        embedding_dimensions=64,
    )

    async def resolve(target):
        del target
        return {
            "data_source_id": "ds",
            "source_id": "source",
            "public_type": "article",
            "physical_type": "ARTICLE",
            "source_version": "sv",
            "chunk_version": "cv",
            "generation_id": None,
            "chunk_ids": ["chunk"],
        }

    monkeypatch.setattr(adapter, "_resolve", resolve)
    target = PersistedChunkSelector(data_source_id="ds", chunk_ids=("chunk",))

    with pytest.raises(UnsupportedStageOptionError) as caught:
        await adapter.extract(target, ExtractionOptions())

    assert caught.value.code == "embedding_dimensions_too_small"
    assert called is False


async def test_missing_summary_extra_maps_to_public_capability_error(monkeypatch) -> None:
    class Extractor:
        async def extract_batch(self, config):
            del config
            raise MissingCapabilityError("install aimlab-sag[summary]")

    adapter = BuiltinExtractAdapter(
        session_factory=object(),
        extractor=Extractor(),
        storage_mode="normal",
        embedding_dimensions=1536,
    )

    async def resolve(target):
        del target
        return {
            "data_source_id": "ds",
            "source_id": "source",
            "public_type": "article",
            "physical_type": "ARTICLE",
            "source_version": "sv",
            "chunk_version": "cv",
            "generation_id": None,
            "chunk_ids": ["chunk"],
        }

    monkeypatch.setattr(adapter, "_resolve", resolve)
    target = PersistedChunkSelector(data_source_id="ds", chunk_ids=("chunk",))

    with pytest.raises(UnsupportedStageOptionError) as caught:
        await adapter.extract(
            target,
            ExtractionOptions(enable_article_summary=True),
        )

    assert caught.value.code == "article_summary_capability_missing"


async def test_extract_adapter_persists_success_status(monkeypatch) -> None:
    status_calls: list[bool] = []

    class Extractor:
        async def extract_batch(self, config):
            del config
            return SimpleNamespace(events=(), failures=(), stats={})

    adapter = BuiltinExtractAdapter(
        session_factory=object(),
        extractor=Extractor(),
        storage_mode="normal",
        embedding_dimensions=1536,
    )

    async def resolve(target):
        del target
        return {
            "data_source_id": "ds",
            "source_id": "source",
            "public_type": "article",
            "physical_type": "ARTICLE",
            "source_version": "sv",
            "chunk_version": "cv",
            "generation_id": None,
            "chunk_ids": ["chunk"],
        }

    async def update_status(resolved, *, succeeded, error=None):
        del resolved, error
        status_calls.append(succeeded)
        return None

    monkeypatch.setattr(adapter, "_resolve", resolve)
    monkeypatch.setattr(adapter, "_update_source_status", update_status)
    target = PersistedChunkSelector(data_source_id="ds", chunk_ids=("chunk",))

    result = await adapter.extract(target, ExtractionOptions())

    assert status_calls == [True]
    assert result.stats["source_status"] == "completed"


@pytest.mark.parametrize(
    ("physical_type", "succeeded", "expected_status"),
    [
        ("ARTICLE", True, "COMPLETED"),
        ("ARTICLE", False, "EXTRACTION_FAILED"),
        ("CHAT", True, "COMPLETED"),
        ("RECORDING", False, "FAILED"),
    ],
)
async def test_terminal_source_status_mapping(
    physical_type: str,
    succeeded: bool,
    expected_status: str,
    monkeypatch,
) -> None:
    from contextlib import nullcontext
    from unittest.mock import AsyncMock

    from aimlab.sag._operation_store import OperationStore

    guard = AsyncMock()
    monkeypatch.setattr(OperationStore, "write_coordination", lambda self: nullcontext())
    monkeypatch.setattr(OperationStore, "guard_stage_write", guard)
    source = SimpleNamespace(
        status="PENDING",
        parse_status="PARSED",
        error="old error",
        sync_date=None,
    )

    class Session:
        committed = False

        def get_bind(self):
            return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            del exc_type, exc, traceback

        async def get(self, model, source_id):
            del model
            assert source_id == "source"
            return source

        async def scalar(self, statement):
            del statement
            return datetime(2026, 1, 1)

        async def commit(self):
            self.committed = True

    session = Session()
    adapter = BuiltinExtractAdapter(
        session_factory=lambda: session,
        extractor=object(),
        storage_mode="normal",
        embedding_dimensions=1536,
    )

    error = await adapter._update_source_status(
        {"physical_type": physical_type, "data_source_id": "ds", "source_id": "source"},
        succeeded=succeeded,
    )

    assert error is None
    guard.assert_awaited_once_with(session, source_id="source")
    assert session.committed is True
    assert source.parse_status == expected_status
    assert source.sync_date is not None
    if physical_type == "ARTICLE":
        assert source.status == ("COMPLETED" if succeeded else "FAILED")
        assert source.error is None if succeeded else source.error == "extract_failed"


def test_entity_type_contract_changes_extract_version() -> None:
    adapter = BuiltinExtractAdapter(
        session_factory=object(),
        extractor=object(),
        storage_mode="normal",
        embedding_dimensions=1536,
    )
    resolved = {
        "data_source_id": "ds",
        "source_id": "source",
        "public_type": "article",
        "physical_type": "ARTICLE",
        "source_version": "sv",
        "chunk_version": "cv",
        "generation_id": None,
        "chunk_ids": ["chunk"],
    }
    common = {
        "prompt_fingerprint": "prompt",
        "article_summary_fingerprint": "",
        "parent_prompt_fingerprint": "",
    }

    first = adapter._event_ref(
        resolved,
        ExtractionOptions(),
        [],
        [],
        parent_event_ids=[],
        stats={**common, "entity_type_fingerprint": "entities-v1"},
        vector_status=WriteStatus.SUCCEEDED,
    )
    second = adapter._event_ref(
        resolved,
        ExtractionOptions(),
        [],
        [],
        parent_event_ids=[],
        stats={**common, "entity_type_fingerprint": "entities-v2"},
        vector_status=WriteStatus.SUCCEEDED,
    )

    assert first.extract_version != second.extract_version


@pytest.mark.parametrize("policy", ["raise", "drop_event"])
def test_adapter_forwards_event_contract_policy(policy):
    adapter = BuiltinExtractAdapter(
        session_factory=object(),
        extractor=object(),
        storage_mode="normal",
        embedding_dimensions=32,
    )
    config = adapter._build_config(
        {
            "data_source_id": "ds",
            "source_id": "source",
            "physical_type": "ARTICLE",
            "source_version": "v1",
            "chunk_ids": ["c1"],
            "generation_id": None,
        },
        ExtractionOptions(on_contract_violation=policy),
    )
    assert config.on_contract_violation == policy
