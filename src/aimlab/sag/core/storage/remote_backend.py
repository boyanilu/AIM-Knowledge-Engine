"""Shared wire contract for server collections used by both SAG and the image index."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from functools import cache
from threading import RLock
from typing import TYPE_CHECKING, Any

from pydantic_core import to_json

from aimlab.sag.core.adapters.models import Filter, VectorHit, VectorQuery, VectorRecord
from aimlab.sag.core.storage.index_schemas import INDEX_SCHEMAS, IndexSchema
from aimlab.sag.exceptions import ConfigError, InvalidInputError, StorageError

if TYPE_CHECKING:
    from ssl import SSLContext

    import httpx

    from aimlab.sag.config import RemoteVectorConfig


@cache
def _tls_context() -> SSLContext:
    # Loading the same root bundle for every short-lived image client is expensive.
    # Only share the default trust policy. Credentials and connections stay per client.
    import httpx

    return httpx.create_ssl_context(trust_env=False)


_WRITERS = tuple(RLock() for _ in range(32))


def writer_lock(config: RemoteVectorConfig, collection: str) -> RLock:
    """Serialize check-then-write operations across local handles to a collection."""
    key = (config.provider, config.collection_prefix, collection)
    return _WRITERS[hash(key) % len(_WRITERS)]


def json_integer(token: str) -> int | float:
    # Some REST gateways emit float32 negative zero as the JSON token -0.
    # The standard integer decoder would silently lose that sign on export.
    return -0.0 if token == "-0" else int(token)


def _schema(collection: str) -> IndexSchema:
    if collection == "document_images":
        from aimlab.sag.multimodal._remote import KEY_FIELDS

        return IndexSchema(
            collection, vector_fields=("vector",), keyword_fields=(*KEY_FIELDS, "identity_key")
        )
    if collection not in INDEX_SCHEMAS:
        raise InvalidInputError("Unknown remote vector collection")
    return INDEX_SCHEMAS[collection]


def vector_fields(collection: str) -> tuple[str, ...]:
    return _schema(collection).vector_fields


def lexical_fields(collection: str) -> tuple[str, ...]:
    schema = _schema(collection)
    return (*schema.text_fields, *schema.text_keyword_fields)


def filter_fields(collection: str) -> dict[str, str]:
    schema = _schema(collection)
    return {
        "id": "str",
        **dict.fromkeys((*schema.keyword_fields, *schema.text_keyword_fields), "str"),
        **dict.fromkeys(schema.array_fields, "array"),
        **dict.fromkeys(schema.datetime_fields, "date"),
        **dict.fromkeys(schema.int_fields, "int"),
        **dict.fromkeys(schema.bool_fields, "bool"),
    }


def weighted_fields(collection: str, request: VectorQuery) -> list[tuple[str, float]]:
    allowed = lexical_fields(collection)
    pairs = []
    for item in request.text_fields or ("content",):
        field, marker, raw = item.partition("^")
        try:
            weight = float(raw) if marker else 1.0
        except ValueError:
            raise InvalidInputError("Invalid field weight") from None
        if field not in allowed or not math.isfinite(weight) or weight <= 0:
            raise InvalidInputError("Invalid lexical field or weight")
        pairs.append((field, weight))
    return pairs


class PartialWriteError(StorageError):
    """Retain confirmed receipts if a later update in the same group fails."""

    def __init__(self, succeeded_ids: Sequence[str]) -> None:
        self.succeeded_ids = tuple(succeeded_ids)
        super().__init__("Remote vector write incomplete")


class RemoteBackend(ABC):
    """Blocking transports. A caller owns the client and runs I/O outside the event loop."""

    def __init__(self, config: RemoteVectorConfig, *, language: str = "en") -> None:
        try:
            import httpx
        except ImportError:
            raise ConfigError("Remote vector stores require aimlab-sag[remote]") from None

        config = type(config).model_validate(config)
        self.config = config
        self.namespace = config.collection_prefix
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.namespace):
            raise ConfigError("Invalid collection namespace")
        self.language = getattr(config, "index_language", None) or language
        headers: dict[str, str] = {}
        if config.api_key:
            if config.provider == "milvus":
                headers["Authorization"] = f"Bearer {config.api_key}"
            elif config.provider == "qdrant":
                headers["api-key"] = config.api_key
            else:
                raise ConfigError("Unexpected API key for remote backend")
        self.client = httpx.Client(
            base_url=config.url,
            headers=headers,
            timeout=config.timeout,
            verify=_tls_context(),
            trust_env=False,
            follow_redirects=False,
        )

    def name(self, collection: str) -> str:
        _schema(collection)
        # A single underscore would alias 'aim_event' + 'entity_vectors'
        # and 'aim' + 'event_entity_vectors'.
        return f"{self.namespace}__{collection}"

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        import httpx

        if not path.startswith("/") or path.startswith("//"):
            raise InvalidInputError("Expected a service-local path")
        # Keep field order and float precision while encoding large dense batches.
        if kwargs.get("json") is not None:
            kwargs["content"] = to_json(kwargs.pop("json"))
            kwargs["headers"] = {"Content-Type": "application/json", **kwargs.get("headers", {})}
        try:
            return self.client.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise StorageError(
                "Remote vector request failed",
                provider=self.config.provider,
                retryable=isinstance(
                    error, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
                ),
            ) from None

    def checked(self, response: httpx.Response) -> dict[str, Any]:
        if response.is_success:
            try:
                result = response.json(parse_int=json_integer)
            except ValueError:
                result = None
            if isinstance(result, dict):
                return result
        raise StorageError(
            f"Invalid vector response (HTTP {response.status_code})",
            provider=self.config.provider,
            retryable=response.status_code in (408, 429) or 500 <= response.status_code < 600,
        )

    def close(self) -> None:
        self.client.close()

    @abstractmethod
    def ping(self) -> None: ...

    @abstractmethod
    def collection_names(self) -> list[str]: ...

    @abstractmethod
    def dimensions(self, collection: str) -> int | None: ...

    @abstractmethod
    def create(self, collection: str, dimensions: int) -> None: ...

    @abstractmethod
    def write(
        self, collection: str, records: Sequence[VectorRecord], *, insert_only: bool
    ) -> None: ...

    @abstractmethod
    def delete(self, collection: str, ids: Sequence[str]) -> None: ...

    @abstractmethod
    def delete_filtered(self, collection: str, filters: Filter) -> None: ...

    @abstractmethod
    def scan(
        self, collection: str, filters: Filter | None, *, include_vectors: bool, batch_size: int
    ) -> Iterator[VectorRecord]: ...

    @abstractmethod
    def search(self, collection: str, request: VectorQuery) -> list[VectorHit]: ...

    @abstractmethod
    def publish(self, collection: str) -> None: ...

    @abstractmethod
    def drop(self, collection: str) -> None: ...


def make_backend(config: RemoteVectorConfig, *, language: str = "en") -> RemoteBackend:
    if config.provider == "qdrant":
        from .qdrant_store import QdrantBackend

        return QdrantBackend(config, language=language)
    if config.provider == "milvus":
        from .milvus_store import MilvusBackend

        return MilvusBackend(config, language=language)
    if config.provider == "infinity":
        from .infinity_store import InfinityBackend

        return InfinityBackend(config, language=language)
    raise ConfigError("Unknown remote vector backend")
