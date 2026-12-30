import importlib.util
from types import SimpleNamespace

import pytest

from aimlab.sag._pipeline_adapters import _ReuseVectorResolver
from aimlab.sag._reuse_artifacts import ChunkReuseArtifact, VectorBinding
from aimlab.sag._source_reuse import vector_key
from aimlab.sag.core.adapters.models import ModelReuseIdentity, PreparedEmbeddingInput, VectorRecord
from aimlab.sag.exceptions import StateError


def test_feature_snapshot_budget_does_not_truncate_values():
    assert importlib.util.find_spec("aimlab.sag._reuse_artifacts"), "missing bounded artifact codec"
    from aimlab.sag._reuse_artifacts import admit_snapshot_entry

    state = {}
    assert admit_snapshot_entry(state, "a", {"values": [1.0, 2.0]}, maximum_bytes=80)
    assert not admit_snapshot_entry(state, "b", {"values": [3.0] * 100}, maximum_bytes=80)
    assert state == {"a": {"values": [1.0, 2.0]}}


def test_vector_values_reject_bool_nonfinite_and_wrong_dimension():
    assert importlib.util.find_spec("aimlab.sag._source_reuse"), "missing pure reuse matcher"
    from aimlab.sag._source_reuse import valid_vector

    assert valid_vector([1.0, 2.0], 2) == (1.0, 2.0)
    assert valid_vector([True, 2.0], 2) is None
    assert valid_vector([float("nan"), 2.0], 2) is None
    assert valid_vector([1.0], 2) is None
    assert valid_vector([0.0, 0.0], None) is None


class _Embedding:
    def __init__(self):
        self.calls = []
        self.model = "m"

    def prepare_input(self, text):
        return PreparedEmbeddingInput(
            text, ModelReuseIdentity("test", "http://local", self.model, "{}", "v1")
        )

    async def batch_generate(self, texts):
        self.calls.extend(texts)
        return [[3.0, 4.0] for _ in texts]


def _resolver(records, *, state=None, storage_error=None, dimensions=None):
    embedding = _Embedding()
    embedding.schema_dimensions = dimensions
    key = vector_key(embedding, "same", "normal")
    binding = VectorBinding(
        collection="chunks",
        record_id="old",
        field="content_vector",
        key=key,
        dimensions=2,
        generation_id="g0",
        source_id="s0",
        data_source_id="ds",
    )
    artifact = ChunkReuseArtifact(
        data_source_id="ds",
        logical_source_id="doc",
        source_id="s0",
        generation_id="g0",
        vectors=(binding,),
    )
    state = state or {
        "version": 1,
        "logical_source_id": artifact.logical_source_id,
        "baseline_source_id": artifact.source_id,
        "baseline_generation_id": artifact.generation_id,
        "artifacts": {"old": artifact.model_dump(mode="json")},
        "vectors": {},
        "vector_budget_misses": [],
        "miss_reasons": {},
        "budget_exhausted": False,
    }
    calls = []

    async def get_many(collection, ids):
        calls.append((collection, ids))
        if storage_error:
            raise storage_error
        return records

    async def save(entries):
        state["vectors"].update(entries)
        return state

    resolver = _ReuseVectorResolver(
        state=state,
        embedding=embedding,
        vector_store=SimpleNamespace(get_many=get_many),
        storage_mode="normal",
        data_source_id="ds",
        source_id="s1",
        generation_id="g1",
        save=save,
    )
    return resolver, embedding, calls, state


def _old_record(**kwargs):
    return VectorRecord(
        id=kwargs.get("id", "old"),
        payload=kwargs.get(
            "payload", {"data_source_id": "ds", "source_id": "s0", "generation_id": "g0"}
        ),
        vectors=kwargs.get("vectors", {"content_vector": [1.0, 2.0]}),
    )


@pytest.mark.parametrize("records", [[_old_record(id="unknown")], [_old_record(), _old_record()]])
async def test_unknown_or_duplicate_vector_records_fail(records):
    resolver, *_ = _resolver(records)
    with pytest.raises(StateError):
        await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])


async def test_vector_scope_mismatch_fails():
    resolver, *_ = _resolver(
        [_old_record(payload={"data_source_id": "wrong", "source_id": "s0", "generation_id": "g0"})]
    )
    with pytest.raises(StateError):
        await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])


@pytest.mark.parametrize(
    "records",
    [
        [],
        [_old_record(vectors={"content_vector": [float("inf"), 2.0]})],
        [_old_record(vectors={"content_vector": [0.0, 0.0]})],
        [_old_record(vectors={"content_vector": [1e-40, 0.0]})],
        [_old_record(vectors={"content_vector": [1e30, 0.0]})],
        [_old_record(vectors={"content_vector": [1.0]})],
    ],
)
async def test_vector_misses_recompute_and_checkpoint_before_return(records):
    resolver, embedding, _, state = _resolver(records)
    result = await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])
    assert result[("new", "content_vector")] == [3.0, 4.0]
    assert embedding.calls == ["same"]
    assert state["vectors"]["chunks:new:content_vector"]["values"] == [3.0, 4.0]
    assert state["vectors"]["chunks:new:content_vector"]["miss_reason"] == (
        "vector_invalid" if records else "vector_missing"
    )


async def test_unchanged_provider_key_still_checks_the_current_schema_width():
    resolver, embedding, _, state = _resolver([_old_record()], dimensions=3)

    async def new_width(texts):
        return [[1.0, 2.0, 3.0] for _ in texts]

    embedding.batch_generate = new_width
    result = await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])
    assert result[("new", "content_vector")] == [1.0, 2.0, 3.0]
    assert state["vectors"]["chunks:new:content_vector"]["miss_reason"] == "vector_invalid"


async def test_invalid_provider_output_never_enters_a_durable_snapshot():
    resolver, embedding, _, state = _resolver([])

    async def invalid_result(texts):
        return [[0.0, 0.0] for _ in texts]

    embedding.batch_generate = invalid_result
    with pytest.raises(StateError, match="invalid numeric vector"):
        await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])
    assert state["vectors"]["chunks:new:content_vector"]["values"] is None


async def test_zero_current_snapshot_is_corruption_and_never_replayed():
    from aimlab.sag._reuse_artifacts import validate_reuse_state
    from aimlab.sag.exceptions import ValidationError

    resolver, _, _, state = _resolver([_old_record()])
    fields = [("new", "content_vector", "same", "chunk")]
    await resolver.resolve("chunks", fields)
    state["vectors"]["chunks:new:content_vector"]["values"] = [0.0, 0.0]
    with pytest.raises(ValidationError, match="invalid vector snapshot values"):
        validate_reuse_state(state)
    with pytest.raises(StateError, match="snapshot is corrupt"):
        await resolver.resolve("chunks", fields)


async def test_storage_exception_is_not_converted_to_reuse_miss():
    resolver, embedding, *_ = _resolver([], storage_error=PermissionError("storage unavailable"))
    with pytest.raises(PermissionError):
        await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])
    assert not embedding.calls


async def test_checkpointed_vector_replay_never_reads_collected_baseline():
    resolver, embedding, calls, state = _resolver([_old_record()])
    expected = await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])
    resumed, other, reads, _ = _resolver([], state=state)
    assert await resumed.resolve("chunks", [("new", "content_vector", "same", "chunk")]) == expected
    assert not other.calls and not reads


async def test_current_snapshot_rejects_changed_embedding_identity():
    resolver, *_ = _resolver([_old_record()])
    await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])
    resolver.embedding.model = "changed"
    with pytest.raises(StateError):
        await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])


async def test_frozen_vector_miss_does_not_switch_to_reuse_after_crash():
    resolver, embedding, _, state = _resolver([])

    async def crash(texts):
        raise RuntimeError("crash after durable miss")

    embedding.batch_generate = crash
    with pytest.raises(RuntimeError):
        await resolver.resolve("chunks", [("new", "content_vector", "same", "chunk")])
    resumed, other, reads, _ = _resolver([_old_record()], state=state)
    result = await resumed.resolve("chunks", [("new", "content_vector", "same", "chunk")])
    assert result[("new", "content_vector")] == [3.0, 4.0]
    assert other.calls == ["same"] and not reads
