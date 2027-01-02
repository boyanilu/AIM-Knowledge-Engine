"""Generation operations must never target an active or unrelated database."""

from contextlib import asynccontextmanager, closing
from unittest.mock import AsyncMock, MagicMock, Mock, call
from uuid import UUID, uuid4

import pytest
from sqlalchemy import exc as sa

from aimlab.sag import EngineConfig
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EmbeddingConfig,
    InfinityVectorConfig,
    LanceDBVectorConfig,
    LLMConfig,
    MilvusVectorConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    ParadeDBVectorConfig,
    PgVectorConfig,
    PostgresConnectionConfig,
    QdrantVectorConfig,
    RelationalConfig,
)
from aimlab.sag.core.storage import generations
from aimlab.sag.exceptions import (
    DatabaseError,
    StorageError,
    StorageModeMismatchError,
    ValidationError,
)
from aimlab.sag.storage import (
    discard_vector_generation,
    prepare_vector_generation,
    vector_generation_name,
)

_OBJECTS = (
    "entity_vectors",
    "event_vectors_wide",
    "event_entity_vectors",
    "source_chunks",
    "document_images",
)


def _config(vector=None, *, data_dir="./.zleap"):
    return EngineConfig(
        storage_mode="normal",
        data_dir=data_dir,
        vector=vector,
        llm=LLMConfig(api_key="offline", model="offline"),
        embedding=EmbeddingConfig(model="offline"),
    )


def _sql(provider, name):
    fields = {"database": name, "user": "test", "password": "test"}
    if provider in {"pgvector", "paradedb"}:
        model = PgVectorConfig if provider == "pgvector" else ParadeDBVectorConfig
        return _config(model(connection=PostgresConnectionConfig(**fields)))
    return _config(OceanBaseVectorConfig(connection=OceanBaseConnectionConfig(**fields)))


@pytest.mark.parametrize("provider", ["pgvector", "paradedb", "oceanbase"])
async def test_reject_unsafe_names_and_storage_collisions_before_connecting(monkeypatch, provider):
    runtime = Mock(side_effect=AssertionError("must validate before connecting"))
    monkeypatch.setattr(generations, "SqlRuntime", runtime)
    base = _sql(provider, "main")
    generation = uuid4().hex
    name = vector_generation_name(generation)
    for invalid in ("other_database", name + '"', name + "`", name + "\n", name.upper()):
        with pytest.raises(ValidationError):
            await prepare_vector_generation(base, _sql(provider, invalid))
    with pytest.raises(ValidationError):
        await discard_vector_generation(base, "*", active_generation=None)
    for protected in (_sql(provider, name), _sql(provider, "main")):
        if protected.vector.connection.database == "main":
            protected.relational = RelationalConfig(database=name.upper())
        with pytest.raises(ValidationError):
            await discard_vector_generation(protected, generation, active_generation=None)
        with pytest.raises(ValidationError):
            await prepare_vector_generation(protected, _sql(provider, name))
    other_server = _sql(provider, name)
    other_server.vector.connection.port += 1
    with pytest.raises(ValidationError):
        await prepare_vector_generation(base, other_server)
    runtime.assert_not_called()


@pytest.mark.parametrize(
    ("provider", "quote"), [("pgvector", '"'), ("paradedb", '"'), ("oceanbase", "`")]
)
async def test_database_creation_and_retirement_are_bounded(monkeypatch, provider, quote):
    connection = AsyncMock()
    connection.scalar.side_effect = [None, 1]

    @asynccontextmanager
    async def connect(_):
        yield connection

    monkeypatch.setattr(generations, "_connection", connect)
    base = _sql(provider, "original")
    generation = str(uuid4())
    name = vector_generation_name(generation)
    target = _sql(provider, name)
    await prepare_vector_generation(base, target)
    await prepare_vector_generation(base, target)
    if provider in {"pgvector", "paradedb"}:
        connection.exec_driver_sql.assert_awaited_once_with(f'CREATE DATABASE "{name}"')
    else:
        assert (
            connection.exec_driver_sql.await_args_list
            == [call(f"CREATE DATABASE IF NOT EXISTS `{name}`")] * 2
        )
    connection.reset_mock()
    await discard_vector_generation(base, generation, active_generation=None)
    connection.exec_driver_sql.assert_awaited_once_with(
        f"DROP DATABASE IF EXISTS {quote}{name}{quote}"
    )
    connection.reset_mock()
    await discard_vector_generation(base, None, active_generation=generation)
    assert connection.exec_driver_sql.await_args_list == [
        call(f"DROP TABLE IF EXISTS {quote}{key}{quote}") for key in _OBJECTS
    ]


def test_remote_generation_names_cannot_overlap_another_destination(monkeypatch):
    from aimlab.sag.core.storage.remote_backend import make_backend

    monkeypatch.setattr("httpx.Client", Mock())
    names = set()
    # A single underscore would make aim_event + entity_vectors collide with
    # aim + event_entity_vectors. Check every text and image name together.
    for namespace in ("a", "aim", "aim_event", "a" * 40):
        for generation in (
            None,
            vector_generation_name("a" * 32),
            vector_generation_name("b" * 32),
        ):
            vector = QdrantVectorConfig(
                url="https://vector.example", namespace=namespace, generation=generation
            )
            if generation:
                with pytest.raises(ValidationError):
                    QdrantVectorConfig(url=vector.url, namespace=vector.collection_prefix)
            with closing(make_backend(vector)) as store:
                for key in _OBJECTS:
                    name = store.name(key)
                    assert name not in names
                    names.add(name)


@pytest.mark.parametrize("model", [MilvusVectorConfig, QdrantVectorConfig, InfinityVectorConfig])
async def test_remote_rebuild_retirement_is_partitioned_by_namespace_and_generation(
    monkeypatch, model
):
    backend = Mock()
    factory = Mock(return_value=backend)
    monkeypatch.setattr("aimlab.sag.core.storage.remote_backend.make_backend", factory)
    original = model(url="https://vector.example", namespace="source_1")
    base = _config(original)
    generation = uuid4().hex
    name = vector_generation_name(generation)
    target = _config(original.model_copy(update={"generation": name}))
    assert target.vector.collection_prefix == f"source_1_{name}"
    await prepare_vector_generation(base, target)
    for changed in ({"namespace": "other"}, {"url": "https://other.example"}, {"generation": "*"}):
        invalid = target.model_copy(update={"vector": target.vector.model_copy(update=changed)})
        with pytest.raises(ValidationError):
            await prepare_vector_generation(base, invalid)
    unsafe = base.model_copy(update={"vector": original.model_copy(update={"namespace": "*"})})
    for config in (unsafe, target):
        with pytest.raises(ValidationError):
            await discard_vector_generation(config, generation, active_generation=None)
    with pytest.raises(ValidationError):
        await discard_vector_generation(base, generation, active_generation=str(UUID(generation)))
    factory.assert_not_called()
    await discard_vector_generation(base, generation, active_generation=None)
    factory.assert_called_once_with(target.vector, language=base.language)
    assert backend.drop.call_args_list == [call(key) for key in _OBJECTS]
    backend.close.assert_called_once()
    factory.reset_mock()
    backend.reset_mock()
    backend.drop.side_effect = RuntimeError("private details")
    with pytest.raises(StorageError) as error:
        await discard_vector_generation(base, None, active_generation=generation)
    assert "private details" not in str(error.value.to_dict())
    factory.assert_called_once_with(original, language=base.language)
    backend.close.assert_called_once()


@pytest.mark.parametrize(
    ("failure", "retryable"),
    [
        (sa.TimeoutError("private details"), True),
        (sa.OperationalError(None, None, Exception(1213, "private details")), True),
        (ConnectionResetError("private details"), True),
        (sa.ProgrammingError(None, None, Exception("private details")), False),
    ],
)
async def test_sql_failure_classification_preserves_redaction(monkeypatch, failure, retryable):
    runtime = MagicMock(close=AsyncMock())
    connection = AsyncMock()
    connection.execution_options.return_value = connection
    runtime.engine.return_value.connect.return_value.__aenter__.return_value = connection
    connection.exec_driver_sql.side_effect = failure
    monkeypatch.setattr(generations, "SqlRuntime", Mock(return_value=runtime))
    base = _sql("oceanbase", "main")
    with pytest.raises(DatabaseError) as error:
        await discard_vector_generation(base, uuid4().hex, active_generation=None)
    assert error.value.retryable is retryable
    assert "private details" not in str(error.value.to_dict())
    assert error.value.__cause__ is None
    runtime.close.assert_awaited_once()


async def test_es_retires_exact_physical_indexes_and_releases_the_client(monkeypatch):
    base = _config(ElasticsearchVectorConfig())
    generation = uuid4().hex
    name = vector_generation_name(generation)
    target = _config(ElasticsearchVectorConfig(namespace=name))
    client = AsyncMock()
    store = Mock(close=AsyncMock())
    store._raw.return_value = client
    factory = Mock(return_value=store)
    monkeypatch.setattr(generations, "ESVectorStore", factory)
    await prepare_vector_generation(base, target)
    with pytest.raises(ValidationError):
        await discard_vector_generation(target, None, active_generation=generation)
    with pytest.raises(ValidationError):
        await prepare_vector_generation(
            base, _config(ElasticsearchVectorConfig(namespace="custom"))
        )
    factory.assert_not_called()
    await discard_vector_generation(base, generation, active_generation=None)
    assert client.delete_index.await_args_list == [call(f"{name}-{key}") for key in _OBJECTS]
    store.close.assert_awaited_once()
    client.delete_index.side_effect = RuntimeError("private details")
    with pytest.raises(StorageError) as error:
        await discard_vector_generation(base, None, active_generation=generation)
    assert "private details" not in str(error.value)
    assert store.close.await_count == 2


async def test_activation_uses_uuid_identity_and_preserves_local_ownership(monkeypatch):
    base = _config()
    generation = uuid4().hex
    assert vector_generation_name(str(UUID(generation))) == f"aim_vectors_{generation}"
    with pytest.raises(ValidationError):
        await discard_vector_generation(base, generation, active_generation=str(UUID(generation)))
    with pytest.raises(ValidationError):
        await discard_vector_generation(base, None, active_generation=None)
    with pytest.raises(StorageModeMismatchError):
        await prepare_vector_generation(base, base.model_copy(update={"storage_mode": "lite"}))
    with pytest.raises(ValidationError):
        await prepare_vector_generation(base, base)
    with monkeypatch.context() as patch:
        patch.setitem(generations.MODE_INDEX_NAMES, "normal", ("source_chunk",))
        with pytest.raises(StorageModeMismatchError):
            await discard_vector_generation(base, None, active_generation=generation)
    with pytest.raises(ValidationError):
        await prepare_vector_generation(base, _sql("pgvector", vector_generation_name(generation)))
    assert (
        await discard_vector_generation(base, generation, active_generation=None)
        == f"aim_vectors_{generation}"
    )
    assert await discard_vector_generation(base, None, active_generation=generation) == "lancedb"


async def test_local_cleanup_requires_the_original_managed_directory(tmp_path):
    generation = uuid4().hex
    for path in (tmp_path / "custom", tmp_path / "other" / "lancedb"):
        base = _config(LanceDBVectorConfig(path=str(path)), data_dir=str(tmp_path))
        with pytest.raises(ValidationError):
            await discard_vector_generation(base, None, active_generation=generation)
    named = tmp_path / "vector-generations" / vector_generation_name(generation)
    base = _config(LanceDBVectorConfig(path=str(named)), data_dir=str(tmp_path))
    with pytest.raises(ValidationError):
        await discard_vector_generation(base, generation, active_generation=None)


async def test_local_rebuild_requires_disjoint_directories(tmp_path):
    def local(path):
        return _config(LanceDBVectorConfig(path=str(path)))

    original = tmp_path / "vectors"
    sibling = tmp_path / "other"
    original.mkdir()
    sibling.mkdir()
    await prepare_vector_generation(local(original), local(sibling))
    for path in (sibling / ".." / "vectors", original / "next", tmp_path):
        with pytest.raises(ValidationError):
            await prepare_vector_generation(local(original), local(path))
