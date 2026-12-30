"""Elasticsearch image storage. Every scoped search ranks the allowed rows exactly."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

from aimlab.sag.config import ElasticsearchVectorConfig
from aimlab.sag.core.adapters.es_filters import terms_filter
from aimlab.sag.exceptions import DatabaseError

from ._remote import KEY_FIELDS, check_generation, document, filters, projection
from .types import (
    IMAGE_BATCH_SIZE,
    IMAGE_FIELDS,
    IMAGE_TABLE_NAME,
    AssetKey,
    ImageIndexDimensionMismatch,
    ImageIndexInputError,
    ImageIndexSchemaMismatch,
    ImageIndexStorageError,
    ImageScope,
    Row,
)

# Only generations registered by this image adapter are deletion targets.
_GENERATIONS = "document_image_generations"
_KEYS = ("identity_key", *KEY_FIELDS)


def _mapping(width: int) -> Row:
    # The URL and caption are never queried as terms. Only the bounded exact
    # keys and the vector need to be searchable. Keep all fields in _source.
    return {
        "dynamic": "strict",
        "properties": {
            **{key: {"type": "keyword"} for key in _KEYS},
            **{key: {"type": "text", "index": False} for key in IMAGE_FIELDS},
            "vector": {"type": "dense_vector", "dims": width, "index": False},
        },
    }


def _query(terms: Iterable[tuple[str, list[str], bool]]) -> Row:
    include: list[Row] = []
    exclude: list[Row] = []
    for field, values, negate in terms:
        if not values and not negate:
            return {"match_none": {}}
        (exclude if negate else include).append(terms_filter(field, values))
    return {"bool": {"filter": include, "must_not": exclude}}


class ESImageStore:
    def __init__(self, config: ElasticsearchVectorConfig, generation: str | None = None):
        if generation is None:
            generation = config.namespace
        check_generation(generation)
        self.config = config
        self.index = f"{generation}-{IMAGE_TABLE_NAME}" if generation else IMAGE_TABLE_NAME

    @contextmanager
    def _client(self) -> Iterator[Any]:
        from elastic_transport import TransportError
        from elasticsearch import ApiError, Elasticsearch
        from elasticsearch.helpers import BulkIndexError, ScanError

        config = self.config
        options: dict[str, Any] = {
            "request_timeout": config.timeout,
            "connections_per_node": config.max_connections,
            "max_retries": config.max_retries,
            "verify_certs": config.verify_certs,
        }
        if config.username and config.password:
            options["basic_auth"] = (config.username, config.password)
        for name in ("ca_certs", "client_cert", "client_key"):
            if value := getattr(config, name):
                options[name] = value
        hosts = [host if "://" in host else f"http://{host}" for host in config.hosts]
        try:
            with Elasticsearch(hosts, **options) as client:
                yield client
        except (ApiError, TransportError, BulkIndexError, ScanError) as exc:
            if isinstance(exc, BulkIndexError):
                # A retry replays the whole batch, including any permanently rejected row.
                statuses = [item.get("status") for error in exc.errors for item in error.values()]
            else:
                statuses = [getattr(exc, "status_code", None)]
            raise DatabaseError(
                "Elasticsearch image index operation failed",
                provider="elasticsearch",
                retryable=all(
                    status is None or status in (408, 409, 429, 500, 502, 503, 504)
                    for status in statuses
                ),
            ) from None

    def generation_names(self) -> list[str]:
        from elasticsearch import NotFoundError

        with self._client() as client:
            try:
                names = client.indices.get_alias(name=_GENERATIONS)
            except NotFoundError:
                return []
            suffix = f"-{IMAGE_TABLE_NAME}"
            return sorted(name.removesuffix(suffix) for name in names if name.endswith(suffix))

    def _dimension(self, client: Any) -> int | None:
        from elasticsearch import NotFoundError

        try:
            data = client.indices.get_mapping(index=self.index)
        except NotFoundError as error:
            if error.error != "index_not_found_exception":
                raise
            return None
        mapping = data.get(self.index, {}).get("mappings", {})
        properties = mapping.get("properties", {})
        width = properties.get("vector", {}).get("dims")
        if (
            type(width) is not int
            or width <= 0
            or mapping.get("_source", {}).get("enabled") is False
            or properties["vector"].get("element_type", "float") != "float"
            or any(
                properties.get(name, {}).get(field) != value
                for name, spec in _mapping(width)["properties"].items()
                for field, value in spec.items()
            )
        ):
            raise ImageIndexSchemaMismatch("Elasticsearch 图片索引结构不兼容")
        return width

    def dimensions(self, *, strict: bool = False) -> int | None:
        with self._client() as client:
            return self._dimension(client)

    def rows(
        self, scope: ImageScope, *, columns: tuple[str, ...] | None = None, limit: int | None = None
    ) -> Iterator[Row]:
        from elasticsearch.helpers import scan

        selected = projection(columns)
        with self._client() as client:
            if (limit is not None and limit <= 0) or self._dimension(client) is None:
                return
            # A scroll keeps exports bounded and independent of max_result_window.
            hits = scan(
                client,
                index=self.index,
                size=IMAGE_BATCH_SIZE,
                query={"query": _query(filters(scope)), "_source": list(selected)},
                allow_partial_search_results=False,
            )
            try:
                for i, hit in enumerate(hits, 1):
                    yield {name: hit["_source"].get(name) for name in selected}
                    if limit is not None and i >= limit:
                        break
            finally:
                if isinstance(hits, Generator):
                    hits.close()

    def nearest(self, scope: ImageScope, vector: list[float], limit: int) -> list[Row]:
        with self._client() as client:
            width = self._dimension(client)
            if width is None or limit <= 0:
                return []
            if width != len(vector):
                raise ImageIndexDimensionMismatch("图片查询向量维度不匹配", width, len(vector))
            result = client.search(
                index=self.index,
                size=limit,
                source=list(IMAGE_FIELDS),
                allow_partial_search_results=False,
                sort=["_score", "identity_key"],
                query={
                    "script_score": {
                        "query": _query(filters(scope)),
                        "script": {
                            "source": "cosineSimilarity(params.q, 'vector') + 1.0",
                            "params": {"q": vector},
                        },
                    }
                },
            )
            if result.get("timed_out"):
                raise ImageIndexStorageError("图片向量查询超时")
            return [
                {**hit["_source"], "_distance": 2.0 - float(hit["_score"])}
                for hit in result["hits"]["hits"]
            ]

    def _delete(self, client: Any, terms: list[tuple[str, list[str], bool]]) -> None:
        result = client.delete_by_query(index=self.index, query=_query(terms), refresh=True)
        if (
            result.get("timed_out")
            or result.get("failures")
            or result.get("version_conflicts")
            or result["deleted"] != result["total"]
        ):
            raise ImageIndexStorageError("图片向量删除不完整")

    def merge(
        self,
        scope: ImageScope,
        dimensions: int,
        rows: list[Row],
        *,
        replace: bool,
        keep_urls: tuple[str, ...],
    ) -> None:
        from elasticsearch import BadRequestError
        from elasticsearch.helpers import bulk

        scope = scope.merge_scope(rows, full=replace)
        with self._client() as client:
            width = self._dimension(client)
            if width is None:
                if not rows:
                    return
                aliases: dict[str, Any] = (
                    {_GENERATIONS: {}} if self.index != IMAGE_TABLE_NAME else {}
                )
                try:
                    client.indices.create(
                        index=self.index,
                        mappings=_mapping(dimensions),
                        aliases=aliases,
                    )
                except BadRequestError as error:
                    if error.error != "resource_already_exists_exception":
                        raise
                width = self._dimension(client)
            if width != dimensions:
                raise ImageIndexDimensionMismatch("图片索引维度不匹配", width, dimensions)
            # _id is stable across retries. A partial bulk failure must leave
            # old assets intact until the entire replacement is searchable.
            entries = [document(row) for row in rows]
            if entries:
                bulk(
                    client,
                    (
                        {"_index": self.index, "_id": row["identity_key"], "_source": row}
                        for row in entries
                    ),
                    chunk_size=IMAGE_BATCH_SIZE,
                    refresh=True,
                )
            if replace or entries:
                # Older generations keyed rows by their full URL. Prune those IDs
                # only in this patch's asset scope after the new rows are visible.
                terms = list(filters(scope, keep_urls=keep_urls))
                if entries:
                    terms.append(("identity_key", [row["identity_key"] for row in entries], True))
                self._delete(client, terms)

    def delete(
        self,
        scope: ImageScope,
        *,
        obsolete: dict[AssetKey, str] | None = None,
        keep: tuple[AssetKey, ...] | None = None,
    ) -> None:
        if not any(filters(scope)):
            raise ImageIndexInputError("An image deletion requires an explicit scope")
        with self._client() as client:
            if self._dimension(client) is not None:
                self._delete(client, list(filters(scope, obsolete=obsolete, keep=keep)))
