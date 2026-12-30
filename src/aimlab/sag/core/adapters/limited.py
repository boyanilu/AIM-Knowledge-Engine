"""Concurrency-limited adapters owned by one engine instance."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, TypeVar

from aimlab.sag._async_tasks import finish_on_cancel
from aimlab.sag.core.adapters.capabilities import Capability
from aimlab.sag.core.adapters.models import (
    BulkResult,
    ModelReuseIdentity,
    PreparedEmbeddingInput,
    VectorDeleteCallback,
    VectorHit,
    VectorQuery,
    VectorRecord,
    VectorTableResult,
)
from aimlab.sag.core.ai.usage import measure_embedding_call
from aimlab.sag.core.resources import close_model
from aimlab.sag.core.storage.index_schemas import valid_cosine_vector
from aimlab.sag.exceptions import AIError, ConfigError
from aimlab.sag.runtime import RuntimeGovernor, RuntimeResource

_T = TypeVar("_T")


class LimitedLLMAdapter:
    provider = "limited"

    def __init__(self, inner: Any, governor: RuntimeGovernor) -> None:
        self.inner = inner
        self._governor = governor

    def reuse_identity(self) -> ModelReuseIdentity | None:
        method = getattr(self.inner, "reuse_identity", None)
        return method() if callable(method) else None

    @property
    def supports_provider_response_schema(self) -> bool:
        return (
            getattr(self.chat_with_schema, "__func__", None) is LimitedLLMAdapter.chat_with_schema
            and getattr(self.chat_with_schema_once, "__func__", None)
            is LimitedLLMAdapter.chat_with_schema_once
            and getattr(self.inner, "supports_provider_response_schema", False) is True
        )

    async def chat(self, messages: Sequence[Any], **kwargs: Any) -> Any:
        async with self._governor.slot(RuntimeResource.LLM):
            return await self.inner.chat(messages, **kwargs)

    async def chat_with_schema(
        self, messages: Sequence[Any], response_schema: dict[str, Any], **kwargs: Any
    ) -> Any:
        async with self._governor.slot(RuntimeResource.LLM):
            return await self.inner.chat_with_schema(
                messages, response_schema=response_schema, **kwargs
            )

    async def chat_with_schema_once(
        self, messages: Sequence[Any], response_schema: dict[str, Any], **kwargs: Any
    ) -> Any:
        method = getattr(self.inner, "chat_with_schema_once", None)
        async with self._governor.slot(RuntimeResource.LLM):
            if method is not None:
                return await method(messages, response_schema=response_schema, **kwargs)
            return await self.inner.chat_with_schema(
                messages, response_schema=response_schema, **kwargs
            )

    async def close(self) -> None:
        await close_model(self.inner)


class LimitedEmbeddingAdapter:
    provider = "limited"

    def __init__(
        self, inner: Any, governor: RuntimeGovernor, *, schema_dimensions: int | None = None
    ) -> None:
        self.inner = inner
        self._governor = governor
        self.schema_dimensions = schema_dimensions

    def _validate(self, vectors: Sequence[list[float]], expected_count: int) -> None:
        """Registered host adapters must meet the same contract as built-in providers."""
        if len(vectors) != expected_count:
            raise AIError("Embedding provider returned the wrong number of vectors")
        width = self.schema_dimensions
        for vector in vectors:
            if not valid_cosine_vector(vector, width):
                raise AIError(
                    "Embedding provider returned an invalid cosine vector",
                    details={"failure_kind": "invalid_embedding_response"},
                )
            if width is None:
                width = len(vector)

    def reuse_identity(self) -> ModelReuseIdentity | None:
        method = getattr(self.inner, "reuse_identity", None)
        return method() if callable(method) else None

    def prepare_input(self, text: str) -> PreparedEmbeddingInput | None:
        method = getattr(self.inner, "prepare_input", None)
        return method(text) if callable(method) else None

    async def generate(self, text: str) -> list[float]:
        with measure_embedding_call():
            async with self._governor.slot(RuntimeResource.EMBEDDING):
                vector = await self.inner.generate(text)
        self._validate([vector], 1)
        return vector

    async def batch_generate(self, texts: list[str]) -> list[list[float]]:
        with measure_embedding_call():
            async with self._governor.slot(RuntimeResource.EMBEDDING):
                vectors = await self.inner.batch_generate(texts)
        self._validate(vectors, len(texts))
        return vectors

    async def generate_multimodal(self, item: dict[str, str]) -> list[float]:
        generate = getattr(self.inner, "generate_multimodal", None)
        if not callable(generate):
            raise ConfigError("The configured embedding provider does not support images")
        with measure_embedding_call():
            async with self._governor.slot(RuntimeResource.EMBEDDING):
                vector = await generate(item)
        self._validate([vector], 1)
        return vector

    async def close(self) -> None:
        await close_model(self.inner)


class LimitedRerankAdapter:
    provider = "limited"

    def __init__(self, inner: Any, governor: RuntimeGovernor) -> None:
        self.inner = inner
        self._governor = governor

    async def rerank(
        self,
        query: str,
        documents: list[dict[str, str]],
        top_n: int | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        async with self._governor.slot(RuntimeResource.RERANK):
            return await self.inner.rerank(query, documents, top_n=top_n, **kwargs)

    async def close(self) -> None:
        await close_model(self.inner)


class LimitedVectorStore:
    """Limit writes while leaving reads under the engine-level search budget."""

    def __init__(self, inner: Any, governor: RuntimeGovernor) -> None:
        self.inner = inner
        self._governor = governor
        self.provider = inner.provider
        self._write_guard: ContextVar[Callable[[], AbstractAsyncContextManager[None]] | None] = (
            ContextVar("vector_write_guard", default=None)
        )

    @property
    def capabilities(self) -> frozenset[Capability]:
        # SQL-backed stores can discover additional capabilities during schema validation.
        return self.inner.capabilities

    @property
    def lexical_unavailable_reason(self) -> str | None:
        return getattr(self.inner, "lexical_unavailable_reason", None)

    @contextmanager
    def _bind_write_guard(
        self, guard: Callable[[], AbstractAsyncContextManager[None]]
    ) -> Iterator[None]:
        token = self._write_guard.set(guard)
        try:
            yield
        finally:
            self._write_guard.reset(token)

    async def _write(
        self, operation: Callable[[], Awaitable[_T]], *, drain_on_cancel: bool = False
    ) -> _T:
        guard = self._write_guard.get()
        # A dispatched ES write can outlive its cancelled caller. Drain it
        # before standalone compensation starts reading or deleting its IDs.
        if guard is None and not drain_on_cancel and self.provider != "es":
            async with self._governor.slot(RuntimeResource.VECTOR_WRITE):
                return await operation()
        # Match deletion's lock order: range/fence first, then vector capacity.
        # The guard covers only storage I/O, never embedding or model requests.
        async with (
            guard() if guard else nullcontext(),
            self._governor.slot(RuntimeResource.VECTOR_WRITE),
        ):
            # A provider may complete a dispatched write after cancellation. Keep
            # deletion behind the guard until that in-flight call is drained.
            return await finish_on_cancel(operation())

    async def upsert(self, collection: str, records: Sequence[VectorRecord]) -> BulkResult:
        return await self._write(lambda: self.inner.upsert(collection, records))

    async def insert_many(self, collection: str, records: Sequence[VectorRecord]) -> BulkResult:
        return await self._write(lambda: self.inner.insert_many(collection, records))

    def read_vector_batches(
        self,
        collection: str,
        fields: Sequence[str],
        *,
        ids: Sequence[str] | None = None,
        data_source_id: str | None = None,
        required_fields: Sequence[str] = (),
        batch_size: int = 500,
    ) -> AsyncIterator[Any]:
        return self.inner.read_vector_batches(
            collection,
            fields,
            ids=ids,
            data_source_id=data_source_id,
            required_fields=required_fields,
            batch_size=batch_size,
        )

    async def get_many(self, collection: str, ids: Sequence[str]) -> list[VectorRecord]:
        return await self.inner.get_many(collection, ids)

    async def _refresh_for_update(self, collection: str) -> None:
        refresh = getattr(self.inner, "_refresh_for_update", None)
        if refresh is not None:
            async with self._governor.slot(RuntimeResource.VECTOR_WRITE):
                await refresh(collection)

    async def query(self, collection: str, request: VectorQuery) -> list[VectorHit]:
        return await self.inner.query(collection, request)

    async def delete(self, collection: str, ids: Sequence[str]) -> BulkResult:
        return await self._write(lambda: self.inner.delete(collection, ids))

    async def delete_partition(
        self, data_source_id: str, *, on_progress: VectorDeleteCallback | None = None
    ) -> tuple[VectorTableResult, ...]:
        # The engine already holds the range guard for the entire partition.
        return await self._write(
            lambda: self.inner.delete_partition(data_source_id, on_progress=on_progress),
            drain_on_cancel=True,
        )

    async def publish(self, collections: Sequence[str]) -> None:
        async with self._governor.slot(RuntimeResource.VECTOR_WRITE):
            await self.inner.publish(collections)

    async def schema_object_names(self) -> frozenset[str]:
        return await self.inner.schema_object_names()

    async def validate_schema_object(self, name: str, dimensions: int | None) -> int | None:
        return await self.inner.validate_schema_object(name, dimensions)

    async def create_schema_object(self, name: str, dimensions: int) -> None:
        async with self._governor.slot(RuntimeResource.VECTOR_WRITE):
            await self.inner.create_schema_object(name, dimensions)

    async def optimize(self) -> bool:
        async with self._governor.slot(RuntimeResource.VECTOR_WRITE):
            return bool(await self.inner.optimize())

    async def ping(self, timeout: float = 5.0) -> None:
        await self.inner.ping(timeout)

    async def close(self) -> None:
        await self.inner.close()


__all__ = [
    "LimitedEmbeddingAdapter",
    "LimitedLLMAdapter",
    "LimitedRerankAdapter",
    "LimitedVectorStore",
]
