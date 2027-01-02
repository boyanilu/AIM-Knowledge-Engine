"""Infinity's HTTP API for filtered cosine search and field-weighted, native BM25."""

from __future__ import annotations

import json
import math
import re
from array import array
from collections.abc import Iterator, Sequence
from typing import Any

from aimlab.sag.core.adapters.models import Filter, VectorHit, VectorQuery, VectorRecord
from aimlab.sag.exceptions import InvalidInputError, StorageError, StorageSchemaMismatchError

from .index_schemas import cosine_distance_to_score
from .infinity_filters import filter_columns, project, where
from .remote_backend import (
    PartialWriteError,
    RemoteBackend,
    json_integer,
    lexical_fields,
    vector_fields,
    weighted_fields,
)

_TABLES = "/databases/default_db/tables"
_ESCAPED_ID = "\x01"
_EMBEDDING = re.compile(r"embedding\(float,\s*(\d+)\)", re.IGNORECASE)


def _columns(collection: str, size: int) -> dict[str, str]:
    schema = {"rid": "varchar", "body": "varchar", **filter_columns(collection)}
    for field in lexical_fields(collection):
        schema["t_" + field] = "varchar"
    for field in vector_fields(collection):
        schema["v_" + field] = f"vector,{size},float"
        schema["has_" + field] = "bigint"
    return schema


def _indexes(collection: str, language: str) -> dict[str, dict[str, str]]:
    columns = filter_columns(collection)
    indexes: dict[str, dict[str, str]] = {
        key: {"type": "secondary"}
        for key in (
            "f_id",
            "f_data_source_id",
            "f_entity_id",
            "f_event_id",
            "f_publication_key",
            "active_pair",
        )
        if key in columns
    }
    analyzer = "chinese" if language.lower().startswith("zh") else "standard"
    for field in lexical_fields(collection):
        indexes["t_" + field] = {"type": "fulltext", "analyzer": analyzer}
    for field in vector_fields(collection):
        indexes["v_" + field] = {
            "type": "hnsw",
            "metric": "cosine",
            "M": "16",
            "ef_construction": "100",
        }
    return indexes


def _encode(collection: str, record: VectorRecord) -> dict[str, Any]:
    row = project(collection, record)
    # Infinity 0.7 truncates raw VARCHAR at NUL. Preserve arbitrary logical IDs.
    key = record.id
    if "\x00" in key or key.startswith(_ESCAPED_ID):
        key = _ESCAPED_ID + json.dumps(key)
    row["rid"] = key
    row["body"] = json.dumps(
        record.payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    for field in lexical_fields(collection):
        row["t_" + field] = (record.payload.get(field) or "").replace("\x00", " ")
    for field in vector_fields(collection):
        vector = record.vectors.get(field)
        row["has_" + field] = int(vector is not None)
        # Mixed integer/float arrays are truncated at the first type change.
        row["v_" + field] = list(map(float, vector)) if vector is not None else None
    return row


def _projection(collection: str, include_vectors: bool) -> list[str]:
    output = ["rid", "body"]
    if include_vectors:
        for field in vector_fields(collection):
            output.extend(["v_" + field, "has_" + field])
    return output


def _decode(collection: str, row: dict[str, Any], include_vectors: bool) -> VectorRecord:
    vectors: dict[str, list[float]] = {}
    try:
        key, payload = row["rid"], json.loads(row["body"])
        if isinstance(key, str) and key.startswith(_ESCAPED_ID):
            key = json.loads(key[1:])
        if not isinstance(key, str) or not isinstance(payload, dict):
            raise ValueError
        if include_vectors:
            for field in vector_fields(collection):
                if int(row["has_" + field]):
                    vector = row["v_" + field]
                    if isinstance(vector, str):
                        vector = json.loads(vector, parse_int=json_integer)
                    if not isinstance(vector, list):
                        raise ValueError
                    # HTTP emits the shortest decimal that rounds back to float32.
                    vectors[field] = array("f", vector).tolist()
        return VectorRecord(key, payload, vectors)
    except (KeyError, ValueError, TypeError, OverflowError):
        raise StorageError("Invalid Infinity document response") from None


class InfinityBackend(RemoteBackend):
    """Own tables within one namespace of Infinity's built-in default_db."""

    def _table(self, collection: str) -> str:
        return f"{_TABLES}/{self.name(collection)}"

    def _call(self, method: str, path: str, body: Any = None) -> dict[str, Any]:
        response = self.request(method, path, json=body)
        # With the plain-text OR parser, punctuation and stopword-only input
        # can produce no query tree (Infinity 0.7 ParseMatchExprFailed).
        if response.status_code == 500 and method == "GET" and body and body.get("search"):
            if body["search"][0]["match_method"] == "text":
                try:
                    error = response.json()
                except ValueError:
                    error = None
                if isinstance(error, dict) and error.get("error_code") == 3052:
                    return {"error_code": 0, "output": []}
        result = self.checked(response)
        if result.get("error_code") != 0:
            raise StorageError("Infinity operation failed")
        return result

    def ping(self) -> None:
        self.collection_names()

    def collection_names(self) -> list[str]:
        names = self._call("GET", _TABLES).get("table_names", [])
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise StorageError("Invalid Infinity table list")
        return names

    def dimensions(self, collection: str) -> int | None:
        if self.name(collection) not in self.collection_names():
            return None
        table = self._table(collection)
        try:
            columns = self._call("GET", table + "/columns")["columns"]
            actual = {c["name"]: c["type"].lower() for c in columns}
            widths: set[int] = set()
            for field, kind in _columns(collection, 0).items():
                if kind.startswith("vector,"):
                    match = _EMBEDDING.fullmatch(actual[field])
                    if not match:
                        raise ValueError
                    widths.add(int(match[1]))
                elif actual[field] != kind:
                    raise ValueError
            if len(widths) != 1 or 0 in widths:
                raise ValueError
            for field, params in _indexes(collection, self.language).items():
                idx = self._call("GET", f"{table}/indexes/idx_{field}")
                if (
                    idx["index_column_names"] != field
                    or idx["index_type"].lower() != params["type"]
                ):
                    raise ValueError
                actual_options = idx["other_parameters"].split(", ")
                for option in ("metric", "analyzer"):
                    if option in params and f"{option} = {params[option]}" not in actual_options:
                        raise ValueError
            return widths.pop()
        except (ValueError, KeyError, TypeError, AttributeError):
            raise StorageSchemaMismatchError("Incompatible Infinity schema or indexes") from None

    def create(self, collection: str, dimensions: int) -> None:
        current = self.dimensions(collection)
        if current is not None:
            if current != dimensions:
                raise StorageSchemaMismatchError("Wrong Infinity vector width")
            return
        table = self._table(collection)
        fields = [
            {"name": name, "type": kind} for name, kind in _columns(collection, dimensions).items()
        ]
        self._call("POST", table, {"fields": fields, "create_option": "ignore_if_exists"})
        for field, params in _indexes(collection, self.language).items():
            self._call(
                "POST",
                f"{table}/indexes/idx_{field}",
                {"fields": [field], "index": params, "create_option": "ignore_if_exists"},
            )
        if self.dimensions(collection) != dimensions:
            raise StorageSchemaMismatchError("Wrong Infinity vector width")

    def _select(self, collection: str, body: dict[str, Any]) -> list[dict[str, Any]]:
        items = self._call("GET", self._table(collection) + "/docs", body).get("output", [])
        if not isinstance(items, list):
            raise StorageError("Invalid Infinity search response")
        # 0.7 returns a list of column objects per row, including null validity bits.
        rows = []
        for item in items:
            if not isinstance(item, list) or not all(isinstance(col, dict) for col in item):
                raise StorageError("Invalid Infinity search response")
            row = {k: v for col in item for k, v in col.items()}
            if not isinstance(row.get("rid"), str):
                raise StorageError("Missing Infinity record ID")
            rows.append(row)
        return rows

    def write(self, collection: str, records: Sequence[VectorRecord], *, insert_only: bool) -> None:
        if not records:
            return
        ids = [record.id for record in records]
        if len(set(ids)) != len(ids):
            raise InvalidInputError("Duplicate Infinity record IDs")
        path = self._table(collection) + "/docs"
        # Preflight the whole request before inserting a prefix of a conflicting batch.
        existing: set[str] = set()
        for start in range(0, len(ids), 500):
            check = Filter.one_of("id", ids[start : start + 500])
            found = self._select(
                collection, {"output": ["rid"], "filter": where(collection, check)}
            )
            keys = {r["rid"] for r in found}
            if len(keys) != len(found) or (insert_only and keys):
                raise StorageError("Conflicting Infinity record IDs")
            existing.update(keys)
        # Finish encoding before the first write. Each PUT and each bulk POST is
        # a distinct commit, so a later failure must retain earlier receipts.
        items = [(record.id, _encode(collection, record)) for record in records]
        confirmed: list[str] = []
        fresh = []
        try:
            for key, document in items:
                if document["rid"] not in existing:
                    fresh.append((key, document))
                    continue
                self._call(
                    "PUT",
                    path,
                    {
                        # Infinity 0.7 parses this JSON in a single forward pass.
                        "update": document,
                        "filter": where(collection, Filter.eq("id", key)),
                    },
                )
                confirmed.append(key)
            for start in range(0, len(fresh), 64):
                batch = fresh[start : start + 64]
                self._call("POST", path, [doc for _, doc in batch])
                confirmed.extend(key for key, _ in batch)
        except Exception:
            if confirmed:
                raise PartialWriteError(confirmed) from None
            raise

    def delete(self, collection: str, ids: Sequence[str]) -> None:
        for start in range(0, len(ids), 500):
            self.delete_filtered(collection, Filter.one_of("id", list(ids[start : start + 500])))

    def delete_filtered(self, collection: str, filters: Filter) -> None:
        if filters is None or filters == Filter.all():
            raise InvalidInputError("An Infinity delete requires a filter")
        expression = where(collection, filters)
        self._call("DELETE", self._table(collection) + "/docs", {"filter": expression})

    def scan(
        self, collection: str, filters: Filter | None, *, include_vectors: bool, batch_size: int
    ) -> Iterator[VectorRecord]:
        limit = min(256, batch_size)
        if limit < 1:
            raise InvalidInputError("Expected a positive Infinity scan batch size")
        request: dict[str, Any] = {
            "output": _projection(collection, include_vectors),
            "limit": str(limit),
            "sort": [{"rid": "asc"}],
        }
        if filters is not None:
            request["filter"] = where(collection, filters)
        offset = 0
        previous: str | None = None
        while True:
            rows = self._select(collection, {**request, "offset": str(offset)})
            if len(rows) > limit:
                raise StorageError("Infinity returned an oversized scan page")
            for row in rows:
                # Compare physical sort keys before undoing any control-character escapes.
                if previous is not None and row["rid"] <= previous:
                    raise StorageError("Infinity scan did not advance")
                previous = row["rid"]
                yield _decode(collection, row, include_vectors)
            if len(rows) < limit:
                return
            offset += len(rows)

    def search(self, collection: str, request: VectorQuery) -> list[VectorHit]:
        predicates = [where(collection, request.filters)] if request.filters else []
        match: dict[str, Any] = {"topn": request.limit}
        if request.vector is not None:
            field = request.vector_field
            if field not in vector_fields(collection):
                raise InvalidInputError("Invalid Infinity vector field")
            predicates.append(f"(has_{field} = 1)")
            score_name = "_similarity"
            match.update(
                match_method="dense",
                fields="v_" + field,
                query_vector=list(map(float, request.vector)),
                element_type="float",
                metric_type="cosine",
                params={"ef": str(max(request.limit, 64))},
            )
        elif request.text:
            score_name = "_score"
            fields = weighted_fields(collection, request)
            match.update(
                match_method="text",
                fields=",".join(f"t_{field}^{weight:g}" for field, weight in fields),
                matching_text=request.text,
                params={"operator": "or"},
            )
        else:
            raise InvalidInputError("Missing Infinity search input")
        body: dict[str, Any] = {
            "output": [*_projection(collection, request.include_vectors), score_name],
            "search": [match],
        }
        if predicates:
            body["filter"] = " and ".join(predicates)
        hits = []
        for row in self._select(collection, body):
            record = _decode(collection, row, request.include_vectors)
            try:
                score = float(row[score_name[1:].upper()])
                if not math.isfinite(score):
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                raise StorageError("Missing or invalid Infinity score") from None
            if request.vector is not None:
                score = cosine_distance_to_score(1.0 - score)
            hits.append(VectorHit(record.id, score, record.payload, record.vectors))
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits

    def publish(self, collection: str) -> None:
        # The HTTP write response commits a transaction and the indexes are real-time.
        # Probe this table only. A service-wide checkpoint would affect unrelated tenants.
        self._call("GET", self._table(collection))

    def drop(self, collection: str) -> None:
        if self.dimensions(collection) is None:
            return
        self._call("DELETE", self._table(collection), {"drop_option": "ignore_if_not_exists"})
