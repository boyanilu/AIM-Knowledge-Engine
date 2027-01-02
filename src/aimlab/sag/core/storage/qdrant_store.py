"""Qdrant named cosine vectors and field-aware BM25 sparse retrieval over REST."""

from __future__ import annotations

import base64
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import date
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid4, uuid5
from zlib import crc32

import numpy as np
from pydantic_core import to_json

from aimlab.sag.core.adapters.models import (
    Filter,
    VectorHit,
    VectorQuery,
    VectorRecord,
    _GenerationPairs,
    _PartitionGroups,
)
from aimlab.sag.core.storage.remote_backend import (
    PartialWriteError,
    RemoteBackend,
    filter_fields,
    lexical_fields,
    vector_fields,
    weighted_fields,
)
from aimlab.sag.exceptions import InvalidInputError, StorageError, StorageSchemaMismatchError

if TYPE_CHECKING:
    import httpx

_FORMAT = "sag-qdrant-v2"
_SPARSE = "lexical"
_HAN = r"\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af"
_WORDS = re.compile(rf"([{_HAN}]+)|[^\W_{_HAN}]+")
_SCOPE_KEYS = {
    "generation_pair": ("source_id", "generation_id"),
    "active": ("data_source_id", "source_id", "generation_id"),
    "managed": ("data_source_id", "source_id"),
}
_INDEXES = {
    "data_source_id",
    "source_id",
    "generation_id",
    "entity_id",
    "entity_ids",
    "event_id",
    "chunk_id",
    "name",
    "source_type",
    "type",
    "category",
}


def _point_id(key: str) -> str:
    # SAG identifiers are arbitrary strings. Qdrant accepts only uint64 and UUID point IDs.
    return str(uuid5(NAMESPACE_URL, "aimlab.sag:" + key))


def _tokens(text: str, *, query: bool) -> Iterator[str]:
    """CJK bigrams parallel ES cjk. Keep unigrams for single-character queries."""
    for match in _WORDS.finditer(unicodedata.normalize("NFKC", text).casefold()):
        word = match[0]
        if match[1] is None:
            yield word
        else:
            if not query or len(word) == 1:
                yield from word
            for i in range(len(word) - 1):
                yield word[i : i + 2]


def _sparse(
    collection: str, *, payload: dict[str, Any] | None = None, query: VectorQuery | None = None
) -> dict[str, Any] | None:
    # Disjoint ranges per field let one sparse dot product apply query-time field boosts.
    # TF uses BM25 k1=1.2, b=.75 and fixed average length 256 for streaming inserts.
    # The collection's IDF modifier maintains the corpus-dependent term weights.
    fields = lexical_fields(collection)
    values: dict[int, float] = {}
    if query is not None:
        boosts = weighted_fields(collection, query)
    else:
        boosts = [(field, 1.0) for field in fields]
    for field, boost in boosts:
        text = query.text if query is not None else (payload or {}).get(field)
        if not text:
            continue
        slot = fields.index(field) << 29
        terms = Counter(
            slot | (crc32(token.encode()) & 0x1FFF_FFFF)
            for token in _tokens(text, query=query is not None)
        )
        factor = 1.2 * (0.25 + 0.75 * terms.total() / 256)
        for index, tf in terms.items():
            values[index] = boost if query is not None else 2.2 * tf / (tf + factor)
    if not values:
        return None
    indices = sorted(values)
    return {"indices": indices, "values": [values[i] for i in indices]}


def _scope_key(parts: tuple[Any, ...]) -> str:
    # A JSON tuple keeps case, Unicode and delimiters exact. Never combine independent
    # allowlists: a generation published for one source must not unlock another.
    return to_json(parts).decode()


def _condition(collection: str, clause: Filter) -> dict[str, Any]:
    op, name, value = clause.operator, clause.field, clause.value
    if op == "or" and isinstance(clause.children, (_GenerationPairs, _PartitionGroups)):
        if "generation_id" not in filter_fields(collection):
            raise InvalidInputError("Invalid Qdrant generation filter")
        if not clause.children:
            return {"has_id": []}
        # A large manifest becomes a single keyword lookup instead of thousands of ORs.
        parts: Sequence[tuple[str, ...]]
        if isinstance(clause.children, _GenerationPairs):
            key, parts = "generation_pair", clause.children.values()
        else:
            key = "active" if clause.children.with_generations else "managed"
            parts = clause.children.keys()
        return {"key": key, "match": {"any": [_scope_key(part) for part in parts]}}
    if op in ("and", "or", "not"):
        if op == "not" and len(clause.children) != 1:
            raise InvalidInputError("Qdrant negation requires one child")
        if op == "or" and not clause.children:
            return {"has_id": []}
        conjunction = {"and": "must", "or": "should", "not": "must_not"}[op]
        return {conjunction: [_condition(collection, c) for c in clause.children]}
    if op == "exists" and name in vector_fields(collection):
        return {"has_vector": name}
    if not name or (
        name not in filter_fields(collection)
        and not (op == "exists" and name in lexical_fields(collection))
    ):
        raise InvalidInputError("Unsupported Qdrant filter field")
    key = "id" if name == "id" else f"data.{name}"
    if op == "exists":
        return {"must_not": [{"is_empty": {"key": key}}]}
    if op == "range" and value:
        if (
            not isinstance(value, dict)
            or not value.keys() <= {"gt", "gte", "lt", "lte"}
            or any(v is None for v in value.values())
        ):
            raise InvalidInputError("Invalid Qdrant range")
        bounds = {k: v.isoformat() if isinstance(v, date) else v for k, v in value.items()}
        return {"key": key, "range": bounds}
    if op not in ("eq", "in"):
        raise InvalidInputError("Unsupported Qdrant filter")
    items = [value] if op == "eq" else list(value)
    if not items:
        return {"has_id": []}
    if name == "id":
        if any(not isinstance(item, str) for item in items):
            raise InvalidInputError("Expected Qdrant string ID")
        return {"has_id": [_point_id(item) for item in items]}
    if len(items) == 1:
        if items[0] is None:
            return {"is_empty": {"key": key}}
        return {"key": key, "match": {"value": items[0]}}
    return {"key": key, "match": {"any": items}}


def _filter(collection: str, expression: Filter | None) -> dict[str, Any]:
    if expression is None:
        return {}
    return {"filter": {"must": [_condition(collection, expression)]}}


def _point(collection: str, row: VectorRecord, receipt: str | None) -> dict[str, Any]:
    vectors: dict[str, Any] = {k: v for k, v in row.vectors.items() if v is not None}
    # Cosine storage normalizes on write. Keep original float32 bytes for exact package
    # export and rebuild. Ordinary searches exclude this payload field.
    originals = {
        key: base64.b64encode(np.asarray(vector, dtype="<f4").tobytes()).decode("ascii")
        for key, vector in vectors.items()
    }
    if sparse := _sparse(collection, payload=row.payload):
        vectors[_SPARSE] = sparse
    payload = {"id": row.id, "data": row.payload, "f32": originals}
    if "generation_id" in filter_fields(collection):
        for key, fields in _SCOPE_KEYS.items():
            payload[key] = _scope_key(tuple(row.payload.get(field) for field in fields))
    if receipt:
        payload["receipt"] = receipt
    return {"id": _point_id(row.id), "vector": vectors, "payload": payload}


def _record(point: dict[str, Any], include_vectors: bool) -> VectorRecord:
    try:
        payload = point["payload"]
        record_id = payload["id"]
        if _point_id(record_id) != point["id"] or not isinstance(payload["data"], dict):
            raise ValueError
        vectors = {}
        if include_vectors:
            for key, raw in payload["f32"].items():
                encoded = base64.b64decode(raw, validate=True)
                vectors[key] = np.frombuffer(encoded, dtype="<f4").tolist()
        return VectorRecord(record_id, payload["data"], vectors)
    except (KeyError, TypeError, AttributeError, ValueError):
        raise StorageError("Invalid Qdrant point") from None


def _schema(collection: str, dimensions: int) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "vectors": {
            name: {"size": dimensions, "distance": "Cosine"} for name in vector_fields(collection)
        },
        "metadata": {"sag_format": _FORMAT, "sag_collection": collection},
    }
    if lexical_fields(collection):
        schema["sparse_vectors"] = {_SPARSE: {"modifier": "idf"}}
    return schema


class QdrantBackend(RemoteBackend):
    """One point per logical document, including all available named vectors."""

    _insert_mode: bool | None = None

    def _path(self, collection: str) -> str:
        return "/collections/" + self.name(collection)

    def _result(self, response: httpx.Response) -> Any:
        body = self.checked(response)
        if body.get("status") != "ok" or body.get("result") is None:
            raise StorageError("Qdrant operation failed")
        return body["result"]

    def _mutate(self, method: str, path: str, body: dict[str, Any]) -> None:
        result = self._result(self.request(method, path, params={"wait": "true"}, json=body))
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise StorageError("Qdrant did not confirm the write")

    def ping(self) -> None:
        version = self.checked(self.request("GET", "/")).get("version")
        match = re.match(r"^(\d+)\.(\d+)\.", str(version))
        if not match or tuple(map(int, match.groups())) < (1, 16):
            raise StorageError("Qdrant 1.16 or later required")
        self._insert_mode = tuple(map(int, match.groups())) >= (1, 17)

    def collection_names(self) -> list[str]:
        result = self._result(self.request("GET", "/collections"))
        return [value["name"] for value in result["collections"]]

    def dimensions(self, collection: str) -> int | None:
        response = self.request("GET", self._path(collection))
        if response.status_code == 404:
            return None
        try:
            config = self._result(response)["config"]
            params = config["params"]
            dense = params["vectors"]
            sparse = params.get("sparse_vectors") or {}
            if not isinstance(dense, dict) or not isinstance(sparse, dict):
                raise TypeError
        except (KeyError, TypeError, AttributeError):
            raise StorageSchemaMismatchError("Invalid Qdrant collection") from None
        fields = vector_fields(collection)
        first = dense.get(fields[0])
        width = first.get("size") if isinstance(first, dict) else None
        if (
            config.get("metadata") != _schema(collection, 1)["metadata"]
            or type(width) is not int
            or width < 1
            or set(dense) != set(fields)
            or any(
                not isinstance(item, dict)
                or item.get("size") != width
                or item.get("distance") != "Cosine"
                or item.get("datatype") not in (None, "float32")
                or item.get("multivector_config")
                for item in dense.values()
            )
            or set(sparse) != ({_SPARSE} if lexical_fields(collection) else set())
            or any(
                not isinstance(item, dict) or item.get("modifier") != "idf"
                for item in sparse.values()
            )
        ):
            raise StorageSchemaMismatchError("Incompatible Qdrant collection")
        return int(width)

    def create(self, collection: str, dimensions: int) -> None:
        path = self._path(collection)
        width = self.dimensions(collection)
        if width is None:
            response = self.request("PUT", path, json=_schema(collection, dimensions))
            if response.status_code != 409 and self._result(response) is not True:
                raise StorageError("Qdrant collection creation failed")
            width = self.dimensions(collection)
        if width != dimensions:
            raise StorageSchemaMismatchError("Qdrant vector width mismatch")
        fields = filter_fields(collection)
        indexes = ["data." + key for key in fields if key in _INDEXES or key.endswith("_key")]
        if "generation_id" in fields:
            indexes.extend(_SCOPE_KEYS)
        for name in indexes:
            self._mutate("PUT", path + "/index", {"field_name": name, "field_schema": "keyword"})

    def write(self, collection: str, records: Sequence[VectorRecord], *, insert_only: bool) -> None:
        if not records:
            return
        if insert_only:
            if self._insert_mode is None:
                self.ping()
            if not self._insert_mode:
                raise StorageError("Qdrant insert-only writes require version 1.17 or later")
        path = self._path(collection) + "/points"
        confirmed: list[str] = []
        try:
            for offset in range(0, len(records), 64):
                batch = records[offset : offset + 64]
                receipt = uuid4().hex if insert_only else None
                points = [_point(collection, row, receipt) for row in batch]
                body: dict[str, Any] = {"points": points}
                if insert_only:
                    body["update_mode"] = "insert_only"
                self._mutate("PUT", path, body)
                if receipt is None:
                    confirmed.extend(row.id for row in batch)
                    continue
                # insert_only skips colliding IDs without failing the operation.
                check = {"ids": [p["id"] for p in points], "with_payload": ["receipt"]}
                saved = self._result(self.request("POST", path, json=check))
                matching = {
                    point.get("id")
                    for point in saved
                    if (point.get("payload") or {}).get("receipt") == receipt
                }
                confirmed.extend(
                    row.id
                    for row, point in zip(batch, points, strict=True)
                    if point["id"] in matching
                )
                if len(confirmed) != offset + len(batch):
                    raise StorageError("Qdrant insert conflict")
        except Exception:
            if confirmed:
                raise PartialWriteError(confirmed) from None
            raise

    def delete(self, collection: str, ids: Sequence[str]) -> None:
        if ids:
            self._mutate(
                "POST",
                self._path(collection) + "/points/delete",
                {"points": [_point_id(i) for i in ids]},
            )

    def delete_filtered(self, collection: str, filters: Filter) -> None:
        if filters is None or (filters.operator == "and" and not filters.children):
            raise InvalidInputError("Qdrant deletion requires a filter")
        self._mutate(
            "POST", self._path(collection) + "/points/delete", _filter(collection, filters)
        )

    def scan(
        self, collection: str, filters: Filter | None, *, include_vectors: bool, batch_size: int
    ) -> Iterator[VectorRecord]:
        path = self._path(collection) + "/points/scroll"
        body = {
            **_filter(collection, filters),
            "limit": batch_size,
            "with_vector": False,
            "with_payload": True if include_vectors else ["id", "data"],
        }
        seen: set[str | int] = set()
        while True:
            result = self._result(self.request("POST", path, json=body))
            for point in result["points"]:
                yield _record(point, include_vectors)
            offset = result["next_page_offset"]
            if offset is None:
                return
            if type(offset) not in (str, int) or offset in seen:
                raise StorageError("Qdrant scroll made no progress")
            seen.add(offset)
            body["offset"] = offset

    def search(self, collection: str, request: VectorQuery) -> list[VectorHit]:
        dense = request.vector is not None
        if dense and request.vector_field not in vector_fields(collection):
            raise InvalidInputError("Unknown Qdrant vector field")
        query = request.vector if dense else _sparse(collection, query=request)
        if not query:
            return []
        body = {
            **_filter(collection, request.filters),
            "query": query,
            "using": request.vector_field if dense else _SPARSE,
            "limit": request.limit,
            "with_vector": False,
            "with_payload": True if request.include_vectors else ["id", "data"],
        }
        result = self._result(
            self.request("POST", self._path(collection) + "/points/query", json=body)
        )
        hits = []
        for point in result["points"]:
            record = _record(point, request.include_vectors)
            score = float(point["score"])
            if not math.isfinite(score):
                raise StorageError("Non-finite Qdrant score")
            if dense:
                score = min(1.0, max(0.0, (1.0 + score) / 2))
            hits.append(VectorHit(record.id, score, record.payload, record.vectors))
        return hits

    def publish(self, collection: str) -> None:
        # Every mutation already waited for its completed receipt.
        pass

    def drop(self, collection: str) -> None:
        if self.dimensions(collection) is None:
            return
        response = self.request("DELETE", self._path(collection))
        if response.status_code != 404 and self._result(response) is not True:
            raise StorageError("Qdrant collection deletion failed")
