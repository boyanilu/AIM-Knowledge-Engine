"""Physical destinations for offline rebuilds. The host owns activation and local files."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from aimlab.sag._async_tasks import finish_on_cancel
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EngineConfig,
    LanceDBVectorConfig,
    OceanBaseVectorConfig,
    ParadeDBVectorConfig,
    PgVectorConfig,
    RemoteVectorConfig,
)
from aimlab.sag.core.adapters.defaults import ESVectorStore
from aimlab.sag.exceptions import (
    DatabaseError,
    SagError,
    StorageError,
    StorageModeMismatchError,
    ValidationError,
)
from aimlab.sag.multimodal.types import IMAGE_TABLE_NAME
from aimlab.sag.utils.retry import is_retryable_db_error

from .index_schemas import INDEX_SCHEMAS, MODE_INDEX_NAMES
from .runtime import SqlRuntime

_PostgresVector = PgVectorConfig | ParadeDBVectorConfig
_SQLVector = _PostgresVector | OceanBaseVectorConfig
_PREFIX = "aim_vectors_"


def vector_generation_name(generation: str) -> str:
    """Return the stable physical name of a generation identified by a UUID."""
    try:
        return _PREFIX + UUID(generation).hex
    except (ValueError, TypeError, AttributeError):
        raise ValidationError("Expected a vector generation UUID") from None


def _objects(base: EngineConfig) -> tuple[str, ...]:
    objects = MODE_INDEX_NAMES.get(base.storage_mode)
    if not objects or not set(objects).issubset(INDEX_SCHEMAS):
        raise StorageModeMismatchError("Unknown vector storage mode or undeclared index")
    return (*objects, IMAGE_TABLE_NAME)


def _candidate_name(name: str | None) -> str:
    # A caller can supply a custom config or use model_copy without validation.
    # Never place an arbitrary configured database or namespace in DDL.
    if not isinstance(name, str) or not re.fullmatch(_PREFIX + r"[0-9a-f]{32}", name):
        raise ValidationError("Expected a canonical vector generation name")
    return name


def _check_sql_name(base: EngineConfig, vector: _SQLVector, name: str) -> None:
    protected = {vector.connection.database.casefold()}
    if base.relational:
        protected.add(base.relational.database.casefold())
    if name.casefold() in protected:
        raise ValidationError("A generation must be separate from configured storage")


def _original_remote(vector: RemoteVectorConfig) -> RemoteVectorConfig:
    # model_copy(update=...) skips validation, including the namespace and endpoint.
    checked = type(vector).model_validate(vector)
    if checked.generation is not None:
        raise ValidationError("Expected the original remote vector destination")
    return checked


def _discard_remote(vector: RemoteVectorConfig, objects: tuple[str, ...], language: str) -> None:
    from .remote_backend import make_backend, writer_lock

    try:
        store = make_backend(vector, language=language)
        try:
            for collection in objects:
                with writer_lock(vector, collection):
                    store.drop(collection)
        finally:
            store.close()
    except SagError:
        raise
    except Exception:
        raise StorageError("Cannot retire remote generation", provider=vector.provider) from None


@asynccontextmanager
async def _connection(vector: _SQLVector) -> AsyncIterator[AsyncConnection]:
    runtime = SqlRuntime(vector.connection)
    try:
        try:
            async with runtime.engine().connect() as conn:
                yield await conn.execution_options(isolation_level="AUTOCOMMIT")
        finally:
            await runtime.close()
    except SagError:
        raise
    except Exception as exc:
        # Let the host retry transient failures without exposing driver diagnostics.
        raise DatabaseError(
            "Vector generation SQL operation failed",
            provider=vector.provider,
            retryable=isinstance(exc, (ConnectionError, TimeoutError, BlockingIOError))
            or is_retryable_db_error(exc),
        ) from None


async def prepare_vector_generation(base: EngineConfig, target: EngineConfig) -> None:
    """Validate an isolated rebuild and create its SQL database if missing.

    Use the original, unscoped configuration as base. Non-SQL objects are
    created later by normal schema preparation.
    """
    _objects(base)
    if base.storage_mode != target.storage_mode:
        raise StorageModeMismatchError("Cannot change physical storage mode during a rebuild")
    vector, candidate = base.vector, target.vector
    if type(vector) is not type(candidate):
        raise ValidationError("Cannot change vector backend during a rebuild")
    if isinstance(vector, LanceDBVectorConfig) and isinstance(candidate, LanceDBVectorConfig):
        original = Path(vector.path).resolve()
        destination = Path(candidate.path).resolve()
        if original.is_relative_to(destination) or destination.is_relative_to(original):
            raise ValidationError("A generation requires a separate vector directory")
        return
    if isinstance(vector, ElasticsearchVectorConfig) and isinstance(
        candidate, ElasticsearchVectorConfig
    ):
        if vector.namespace is not None or vector.hosts != candidate.hosts:
            raise ValidationError("Expected the original Elasticsearch destination")
        _candidate_name(candidate.namespace)
        return
    if isinstance(vector, RemoteVectorConfig) and isinstance(candidate, RemoteVectorConfig):
        remote = _original_remote(vector)
        name = _candidate_name(candidate.generation)
        if candidate != remote.model_copy(update={"generation": name}):
            raise ValidationError("A generation must stay in the configured vector namespace")
        return
    if not isinstance(vector, _SQLVector) or not isinstance(candidate, _SQLVector):
        raise ValidationError("Unsupported vector generation provider")
    old, new = vector.connection, candidate.connection
    if (old.host, old.port, old.user) != (new.host, new.port, new.user):
        raise ValidationError("A generation must use the configured vector server")
    name = _candidate_name(new.database)
    _check_sql_name(base, vector, name)
    _check_sql_name(target, vector, name)
    async with _connection(vector) as conn:
        if isinstance(vector, _PostgresVector):
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname=:name"), {"name": name}
            )
            if not exists:
                await conn.exec_driver_sql(f'CREATE DATABASE "{name}"')
        else:
            await conn.exec_driver_sql(f"CREATE DATABASE IF NOT EXISTS `{name}`")


async def discard_vector_generation(
    base: EngineConfig, generation: str | None, *, active_generation: str | None
) -> str | None:
    """Retire a generation after the host has switched or abandoned a rebuild.

    None designates the original destination. Never drop its database, only
    declared vector objects. Return the validated directory name for local
    cleanup by the host, or None after a server operation. Local cleanup
    requires the original data_dir/lancedb configuration. Hosts with custom
    paths must manage their own directory layout.
    """
    name = vector_generation_name(generation) if generation is not None else None
    active = vector_generation_name(active_generation) if active_generation is not None else None
    if name == active:
        raise ValidationError("Cannot remove the active vector generation")
    objects = _objects(base)
    vector = base.vector
    if isinstance(vector, LanceDBVectorConfig):
        if Path(vector.path) != Path(base.data_dir) / "lancedb":
            raise ValidationError("Expected the original data_dir/lancedb destination")
        return name or "lancedb"
    if isinstance(vector, ElasticsearchVectorConfig):
        if vector.namespace is not None:
            raise ValidationError("Expected the original Elasticsearch destination")
        store = ESVectorStore(config=vector, storage_mode=base.storage_mode)
        try:
            try:
                client = store._raw()
                for index in objects:
                    # The unscoped client accepts exact physical identifiers,
                    # including the separately managed image index.
                    await client.delete_index(f"{name}-{index}" if name else index)
            finally:
                await store.close()
        except SagError:
            raise
        except Exception:
            raise StorageError(
                "Cannot retire Elasticsearch generation", provider=vector.provider
            ) from None
        return None
    if isinstance(vector, RemoteVectorConfig):
        original = _original_remote(vector)
        target = original.model_copy(update={"generation": name})
        await finish_on_cancel(asyncio.to_thread(_discard_remote, target, objects, base.language))
        return None
    if not isinstance(vector, _SQLVector):
        raise ValidationError("Unsupported vector generation provider")
    if name is not None:
        _check_sql_name(base, vector, name)
    elif active is not None:
        _check_sql_name(base, vector, active)
    quote = '"' if isinstance(vector, _PostgresVector) else "`"
    async with _connection(vector) as conn:
        if name is None:
            for index in objects:
                await conn.exec_driver_sql(f"DROP TABLE IF EXISTS {quote}{index}{quote}")
        else:
            await conn.exec_driver_sql(f"DROP DATABASE IF EXISTS {quote}{name}{quote}")
    return None
