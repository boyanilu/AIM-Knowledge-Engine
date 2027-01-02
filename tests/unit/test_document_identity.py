"""Confirmation uses effective inputs and never prepares a store or calls a model."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import create_engine, update
from sqlalchemy.orm import Session

from aimlab.sag import document_configuration_digest
from aimlab.sag.config import EmbeddingConfig, EngineConfig, LLMConfig, RelationalConfig
from aimlab.sag.core.adapters import AdapterRegistry
from aimlab.sag.core.adapters.models import ModelReuseIdentity
from aimlab.sag.db import EntityType
from aimlab.sag.exceptions import InvalidInputError, ServiceUnavailableError
from aimlab.sag.pipeline import (
    ChunkOptions,
    ExtractionExecutionOptions,
    ExtractionOptions,
)


@pytest.fixture
def config(tmp_path):
    return EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path),
        relational=RelationalConfig(
            provider="sqlite", path=str(tmp_path / "指纹 # % sample.db"), sqlite_wal=True
        ),
        llm=LLMConfig(api_key="first", model="offline"),
        embedding=EmbeddingConfig(model="local"),
    )


@pytest.fixture
def store(config):
    engine = create_engine(f"sqlite:///{config.relational.path}")
    try:
        EntityType.__table__.create(engine)
        with Session(engine) as session:
            session.add_all(
                [
                    EntityType(id="1", type="item", name="默认", is_default=True),
                    EntityType(id="2", type="item", name="shadow", data_source_id="source"),
                    EntityType(id="3", type="size", name="active", data_source_id="source"),
                    EntityType(
                        id="4",
                        type="old",
                        name="inactive",
                        data_source_id="source",
                        is_active=False,
                    ),
                    EntityType(id="5", type="other", name="other", data_source_id="elsewhere"),
                ]
            )
            session.commit()
        yield engine
    finally:
        engine.dispose()


class OfflineModel:
    """A scoped adapter that only implements a local identity and cleanup."""

    def __init__(self, config, closed, version="1"):
        self.model = config.model
        self.closed = closed
        self.version = version

    def reuse_identity(self):
        if self.version is None:
            return None
        return ModelReuseIdentity("offline", None, self.model, "{}", self.version)

    async def close(self):
        self.closed.append(self.model)


async def test_digest_preserves_replay_and_detects_semantic_changes(config, store):
    adapters = AdapterRegistry()
    closed = []
    adapters.register("llm", "openai", lambda config: OfflineModel(config, closed))
    adapters.register("embedding", "openai", lambda config: OfflineModel(config, closed))

    async def digest(*, concurrency=1, max_tokens=800, parser="v1"):
        return await document_configuration_digest(
            config,
            "source",
            adapters=adapters,
            chunking=ChunkOptions(max_tokens=max_tokens),
            extraction=ExtractionOptions(
                execution=ExtractionExecutionOptions(max_concurrency=concurrency),
            ),
            additional_inputs={"parser": parser},
        )

    original = await digest()
    assert closed == ["local", "offline"]
    with store.begin() as conn:
        assert conn.exec_driver_sql("PRAGMA journal_mode").scalar() == "delete"
        conn.execute(
            update(EntityType).where(EntityType.id.in_(["2", "4", "5"])).values(name="ignored")
        )
    config.llm.api_key = "rotated"
    config.embedding.timeout = 25
    assert await digest(concurrency=4) == original
    assert await digest(max_tokens=700) != original
    assert await digest(parser="v2") != original
    with store.begin() as conn:
        conn.execute(
            update(EntityType).where(EntityType.id == "3").values(value_constraints={"min": 2})
        )
    changed = await digest()
    assert changed != original
    adapters.register("llm", "openai", lambda config: OfflineModel(config, closed, "2"))
    assert await digest() != changed
    adapters.register("llm", "openai", lambda config: OfflineModel(config, closed, None))
    closed.clear()
    with pytest.raises(ServiceUnavailableError) as error:
        await digest()
    assert error.value.details["component"] == "model_identity"
    assert closed == ["local", "offline"]


async def test_custom_adapter_identity_and_optional_cleanup(config, store):
    adapters = AdapterRegistry()
    llm = SimpleNamespace(chat=AsyncMock(), chat_with_schema=AsyncMock(), aclose=AsyncMock())
    embedding = SimpleNamespace(
        generate=AsyncMock(),
        batch_generate=AsyncMock(),
        reuse_identity=lambda: ModelReuseIdentity("offline", None, "embed", "{}", "1"),
    )
    adapters.register("llm", "openai", lambda config: llm)
    adapters.register("embedding", "openai", lambda config: embedding)

    async def digest():
        return await document_configuration_digest(
            config,
            "source",
            adapters=adapters,
            chunking=ChunkOptions(),
            extraction=ExtractionOptions(),
        )

    with pytest.raises(ServiceUnavailableError) as error:
        await digest()
    assert error.value.details["component"] == "model_identity"
    llm.aclose.assert_awaited_once()
    llm.reuse_identity = lambda: ModelReuseIdentity("offline", None, "llm", "{}", "1")
    result = await digest()
    closed = []
    embedding.close = lambda: closed.append("embedding")
    assert await digest() == result
    assert closed == ["embedding"]
    assert llm.aclose.await_count == 3


async def test_confirmation_keeps_legacy_paradedb_language_when_analyzer_matches(config, store):
    from aimlab.sag.config import ParadeDBVectorConfig, PostgresConnectionConfig

    connection = PostgresConnectionConfig(user="test", password="secret", database="vectors")
    legacy = SimpleNamespace(
        provider="paradedb",
        model_dump=lambda **_: {
            "provider": "paradedb",
            "connection": connection.model_dump(mode="json", exclude={"password"}),
        },
    )
    adapters = AdapterRegistry()
    for kind in ("llm", "embedding"):
        adapters.register(kind, "openai", lambda config: OfflineModel(config, []))

    async def digest(vector):
        return await document_configuration_digest(
            config.model_copy(update={"vector": vector}),
            "source",
            adapters=adapters,
            chunking=ChunkOptions(),
            extraction=ExtractionOptions(),
        )

    before = await digest(legacy)
    assert await digest(ParadeDBVectorConfig(connection=connection)) == before
    assert await digest(ParadeDBVectorConfig(connection=connection, index_language="en")) == before
    assert await digest(ParadeDBVectorConfig(connection=connection, index_language="zh")) != before


async def test_confirmation_does_not_create_missing_storage(config):
    with pytest.raises(ServiceUnavailableError) as error:
        await document_configuration_digest(
            config, "source", chunking=ChunkOptions(), extraction=ExtractionOptions()
        )
    assert error.value.details["component"] == "entity_contract"
    assert not Path(config.relational.path).exists()


async def test_host_cannot_replace_engine_inputs(config, store):
    with pytest.raises(InvalidInputError):
        await document_configuration_digest(
            config,
            "source",
            chunking=ChunkOptions(),
            extraction=ExtractionOptions(),
            additional_inputs={"entity_contract": []},
        )
