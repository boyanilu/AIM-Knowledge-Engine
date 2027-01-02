"""Milvus 2.6 REST v2 store with per-field BM25 and exact cosine search.

Event records use two dense fields and three BM25 fields, so standalone
deployments need proxy.maxVectorFieldNum >= 5. Strong reads are intentional:
a successful mutation must be visible before switching a document generation.
"""

from __future__ import annotations

import json
import math
import time
from array import array
from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime
from typing import Any

from aimlab.sag.core.adapters.models import (
    Filter,
    VectorHit,
    VectorQuery,
    VectorRecord,
    _GenerationPairs,
    _PartitionGroups,
)
from aimlab.sag.exceptions import InvalidInputError, StorageError, StorageSchemaMismatchError

from .index_schemas import cosine_distance_to_score
from .remote_backend import (
    RemoteBackend,
    filter_fields,
    lexical_fields,
    vector_fields,
    weighted_fields,
)

_MAX_STRING = 65535
_DEFAULTS: dict[str, str | int | bool] = {"str": "", "date": "", "int": 0, "bool": False}
_COMPARISONS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
# Primary keys are non-null. Both constants also work with empty allowlists.
_ALL, _NONE = 'id >= ""', 'id < ""'


def _literal(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _scalar(kind: str, value: Any) -> Any:
    if kind != "date" or value is None:
        return value
    # Compare fixed-width UTC projections and preserve the original payload.
    try:
        raw = value.isoformat() if isinstance(value, date) else value
        moment = datetime.fromisoformat(raw)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        return moment.astimezone(UTC).isoformat(timespec="microseconds")
    except (ValueError, TypeError, OverflowError):
        raise InvalidInputError("Expected an ISO date for Milvus") from None


def _expression(collection: str, condition: Filter | None) -> str:
    """Compile the complete visibility tree, including negation and source/generation pairs."""
    fields = filter_fields(collection)

    def build(node: Filter) -> str:
        op = node.operator
        # Large manifests arrive as tagged pair/group disjunctions. Encode
        # tuples as JSON, never independent source and generation allowlists.
        if op == "or" and isinstance(node.children, (_GenerationPairs, _PartitionGroups)):
            if not {"source_id", "generation_id"} <= fields.keys():
                raise InvalidInputError("Invalid Milvus generation filter")
            keys: Sequence[tuple[str, ...]]
            if isinstance(node.children, _GenerationPairs):
                key, keys = "generation_pair", node.children.values()
            else:
                key = "active" if node.children.with_generations else "managed"
                keys = node.children.keys()
            return f'aux["{key}"] in {_literal([_literal(k) for k in keys])}' if keys else _NONE
        if op in {"and", "or"}:
            if not node.children:
                return _ALL if op == "and" else _NONE
            return f" {op} ".join(f"({build(child)})" for child in node.children)
        if op == "not" and len(node.children) == 1:
            return f"not ({build(node.children[0])})"

        field = node.field
        if op == "exists" and field in (*lexical_fields(collection), *vector_fields(collection)):
            return f'json_contains(aux["present"], "{field}")'
        if not field or field not in fields:
            raise InvalidInputError("Unsupported Milvus filter field")
        column = "id" if field == "id" else f"f_{field}"
        kind = fields[field]
        present = _ALL if field == "id" else f'json_contains(aux["present"], "{field}")'
        if op == "exists":
            return present
        if op in {"eq", "in"}:
            if op == "eq" and node.value is None:
                return f"not ({present})"
            values = [node.value] if op == "eq" else list(node.value)
            values = [_scalar(kind, value) for value in values]
            if not values:
                return _NONE
            if kind == "array":
                return f'json_contains_any(aux["{field}"], {_literal(values)})'
            if op == "eq":
                term = f"{column} == {_literal(values[0])}"
            else:
                term = f"{column} in {_literal(values)}"
            # Distinguish e.g. an empty string from a missing string, even under NOT.
            return f"{present} and {term}" if _DEFAULTS[kind] in values and field != "id" else term
        if op == "range" and kind in {"int", "str", "date"} and node.value:
            if set(node.value) <= _COMPARISONS.keys():
                bounds = [
                    f"{column} {_COMPARISONS[key]} {_literal(_scalar(kind, v))}"
                    for key, v in node.value.items()
                ]
                return " and ".join([present, *bounds])
        raise InvalidInputError("Unsupported Milvus filter")

    return build(condition) if condition else ""


def _varchar(name: str, **options: Any) -> dict[str, Any]:
    return {
        "fieldName": name,
        "dataType": "VarChar",
        "elementTypeParams": {"max_length": str(_MAX_STRING), **options},
    }


def _definition(collection: str, width: int, language: str) -> dict[str, Any]:
    analyzer = "chinese" if language.lower().startswith("zh") else "standard"
    fields = [
        {**_varchar("id"), "isPrimary": True},
        _varchar("payload"),
        {"fieldName": "aux", "dataType": "JSON"},
    ]
    functions, indexes = [], []
    text = lexical_fields(collection)
    for name, kind in filter_fields(collection).items():
        if name == "id" or kind == "array":
            continue
        if kind in {"int", "bool"}:
            fields.append(
                {"fieldName": f"f_{name}", "dataType": "Int64" if kind == "int" else "Bool"}
            )
        elif name not in text:
            fields.append(_varchar(f"f_{name}"))
    for name in vector_fields(collection):
        fields.append(
            {
                "fieldName": name,
                "dataType": "FloatVector",
                "nullable": True,
                "elementTypeParams": {"dim": str(width)},
            }
        )
        indexes.append({"fieldName": name, "indexType": "FLAT", "metricType": "COSINE"})
    for name in text:
        field, sparse = f"f_{name}", f"bm25_{name}"
        fields.append(
            _varchar(field, enable_analyzer="true", analyzer_params=_literal({"type": analyzer}))
        )
        fields.append({"fieldName": sparse, "dataType": "SparseFloatVector"})
        functions.append(
            {
                "name": f"analyze_{name}",
                "type": "BM25",
                "inputFieldNames": [field],
                "outputFieldNames": [sparse],
                "params": {},
            }
        )
        indexes.append(
            {"fieldName": sparse, "indexType": "SPARSE_INVERTED_INDEX", "metricType": "BM25"}
        )
    return {
        "schema": {
            "autoId": False,
            "enableDynamicField": False,
            "fields": fields,
            "functions": functions,
        },
        "indexParams": indexes,
        "params": {"consistencyLevel": "Strong"},
    }


def _entity(collection: str, record: VectorRecord) -> dict[str, Any]:
    # Milvus BM25 needs a non-null string. Keep a presence list for exact null
    # semantics, plus the original JSON so nullable and auxiliary fields round-trip.
    payload = _literal(record.payload)
    if len(payload.encode()) > _MAX_STRING:
        raise InvalidInputError("Milvus record payload exceeds 65535 UTF-8 bytes")
    aux: dict[str, Any] = {"present": []}
    row: dict[str, Any] = {"id": record.id, "payload": payload, "aux": aux}
    fields = filter_fields(collection)
    if "generation_id" in fields:
        owner = record.payload.get("data_source_id")
        source = record.payload.get("source_id")
        generation = record.payload.get("generation_id")
        aux["generation_pair"] = _literal([source, generation])
        aux["active"] = _literal([owner, source, generation])
        aux["managed"] = _literal([owner, source])
    for name, kind in fields.items():
        if name == "id":
            continue
        value = record.payload.get(name)
        if value is not None:
            aux["present"].append(name)
        if kind == "array":
            aux[name] = [] if value is None else value
        else:
            row[f"f_{name}"] = _DEFAULTS[kind] if value is None else _scalar(kind, value)
    for name in lexical_fields(collection):
        row[f"f_{name}"] = record.payload.get(name) or ""
        if name not in fields and record.payload.get(name) is not None:
            aux["present"].append(name)
    for name in vector_fields(collection):
        row[name] = record.vectors.get(name)
        if row[name] is not None:
            aux["present"].append(name)
    return row


def _output(collection: str, include_vectors: bool) -> list[str]:
    return ["id", "payload", *(vector_fields(collection) if include_vectors else ())]


def _record(collection: str, row: dict[str, Any], include_vectors: bool) -> VectorRecord:
    try:
        payload = json.loads(row["payload"])
        pk = row["id"]
        if not isinstance(pk, str) or not pk or not isinstance(payload, dict):
            raise ValueError
        # REST emits the shortest decimal that round-trips to a float32. Parsing
        # directly as Python binary64 would change the stored value on export.
        vectors = {
            name: array("f", row[name]).tolist()
            for name in vector_fields(collection)
            if include_vectors and row[name] is not None
        }
        return VectorRecord(pk, payload, vectors)
    except (KeyError, TypeError, ValueError, OverflowError):
        raise StorageError("Malformed Milvus record") from None


def _validate(collection: str, info: dict[str, Any], language: str) -> int:
    expected = _definition(collection, 1, language)
    try:
        fields = {field["name"]: field for field in info["fields"]}
        if (
            info["autoId"]
            or info["enableDynamicField"]
            or info["consistencyLevel"] != "Strong"
            or not fields["id"]["primaryKey"]
            or len(fields) != len(expected["schema"]["fields"])
        ):
            raise ValueError
        widths = set()
        for spec in expected["schema"]["fields"]:
            field = fields[spec["fieldName"]]
            if field["type"] != spec["dataType"]:
                raise ValueError
            params = {p["key"]: p["value"] for p in field.get("params") or []}
            if spec["dataType"] == "FloatVector":
                widths.add(int(params["dim"]))
                if not field["nullable"]:
                    raise ValueError
            if spec["dataType"] == "VarChar" and int(params["max_length"]) != _MAX_STRING:
                raise ValueError
            if "enable_analyzer" in spec.get("elementTypeParams", {}):
                if str(params["enable_analyzer"]).lower() != "true":
                    raise ValueError
                if json.loads(params["analyzer_params"]) != json.loads(
                    spec["elementTypeParams"]["analyzer_params"]
                ):
                    raise ValueError
        functions = {fn["name"]: fn for fn in info["functions"] or []}
        if len(functions) != len(expected["schema"]["functions"]):
            raise ValueError
        for spec in expected["schema"]["functions"]:
            function = functions[spec["name"]]
            if (
                function["type"] not in (1, "BM25")
                or function["inputFieldNames"] != spec["inputFieldNames"]
                or function["outputFieldNames"] != spec["outputFieldNames"]
            ):
                raise ValueError
        metrics = {idx["fieldName"]: idx["metricType"] for idx in info["indexes"]}
        for idx in expected["indexParams"]:
            if metrics[idx["fieldName"]] != idx["metricType"]:
                raise ValueError
        if len(widths) != 1 or min(widths) < 1:
            raise ValueError
        return widths.pop()
    except (KeyError, ValueError, TypeError):
        raise StorageSchemaMismatchError("Incompatible Milvus collection schema") from None


class MilvusBackend(RemoteBackend):
    """The backend owns collections in the explicitly configured namespace only."""

    def _call(self, action: str, collection: str | None = None, **body: Any) -> Any:
        if collection is not None:
            body["collectionName"] = self.name(collection)
        path = f"/v2/vectordb/{action}"
        result = self.checked(self.request("POST", path, json=body))
        # A previously created collection can have been released. Only repeat
        # operations that the proxy explicitly refused with CollectionNotLoaded.
        if (
            result.get("code") == 101
            and collection is not None
            and action in {"entities/search", "entities/query", "entities/delete"}
        ):
            self._load(collection)
            result = self.checked(self.request("POST", path, json=body))
        # REST v2 reports many errors inside HTTP 200. Message text may contain data.
        code = result.get("code")
        if type(code) is not int or code != 0:
            number = code if type(code) is int else "unknown"
            raise StorageError(f"Milvus {action} failed (code {number})", provider="milvus")
        return result.get("data")

    def collection_names(self) -> list[str]:
        names = self._call("collections/list")
        if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
            raise StorageError("Malformed Milvus collection list")
        return names

    def ping(self) -> None:
        self.collection_names()

    def dimensions(self, collection: str) -> int | None:
        exists = self._call("collections/has", collection)
        if not isinstance(exists, dict) or not isinstance(exists.get("has"), bool):
            raise StorageError("Malformed Milvus collection status")
        if not exists["has"]:
            return None
        info = self._call("collections/describe", collection)
        return _validate(collection, info, self.language)

    def create(self, collection: str, dimensions: int) -> None:
        width = self.dimensions(collection)
        if width is None:
            self._call(
                "collections/create",
                collection,
                **_definition(collection, dimensions, self.language),
            )
            width = self.dimensions(collection)
        if dimensions != width:
            raise StorageSchemaMismatchError("Unexpected Milvus vector dimension")
        self._load(collection)

    def _load(self, collection: str) -> None:
        self._call("collections/load", collection)
        deadline = time.monotonic() + 90
        while True:
            status = self._call("collections/get_load_state", collection)
            if not isinstance(status, dict) or not isinstance(status.get("loadState"), str):
                raise StorageError("Malformed Milvus load status")
            if status["loadState"] == "LoadStateLoaded":
                return
            if time.monotonic() >= deadline:
                raise StorageError("Timed out loading Milvus collection", retryable=True)
            time.sleep(0.2)

    def write(self, collection: str, records: Sequence[VectorRecord], *, insert_only: bool) -> None:
        # Milvus inserts do not check PK uniqueness. The adapter checks for existing
        # IDs under its write guard before calling this method for insert-only batches.
        if not records:
            return
        # Keep a single adapter batch in one request so a local validation
        # failure cannot leave half the batch persisted but reported failed.
        action = "insert" if insert_only else "upsert"
        batch = [_entity(collection, record) for record in records]
        result = self._call(f"entities/{action}", collection, data=batch)
        if not isinstance(result, dict) or result.get(action + "Count") != len(batch):
            raise StorageError("Incomplete Milvus write")

    def delete_filtered(self, collection: str, filters: Filter) -> None:
        expression = _expression(collection, filters)
        if not expression or expression == _ALL:
            raise InvalidInputError("A Milvus delete requires a filter")
        if expression != _NONE:
            self._call("entities/delete", collection, filter=expression)

    def delete(self, collection: str, ids: Sequence[str]) -> None:
        if ids:
            self.delete_filtered(collection, Filter.one_of("id", list(ids)))

    def scan(
        self, collection: str, filters: Filter | None, *, include_vectors: bool, batch_size: int
    ) -> Iterator[VectorRecord]:
        if batch_size < 1:
            raise InvalidInputError("Expected a positive Milvus batch size")
        predicate = _expression(collection, filters)
        fields = _output(collection, include_vectors)
        limit = min(batch_size, 128 if include_vectors else 512)
        # Keyset paging avoids Milvus's offset + limit ceiling (16,384).
        last = ""
        while True:
            expression = predicate
            if last:
                cursor = f"id > {_literal(last)}"
                expression = f"({predicate}) and {cursor}" if predicate else cursor
            rows = self._call(
                "entities/query",
                collection,
                filter=expression,
                outputFields=fields,
                consistencyLevel="Strong",
                limit=limit,
                orderByFields=["id:asc"],
            )
            if not isinstance(rows, list):
                raise StorageError("Malformed Milvus query result")
            for row in rows:
                record = _record(collection, row, include_vectors)
                if record.id <= last:
                    raise StorageError("Milvus did not return increasing primary keys")
                last = record.id
                yield record
            if len(rows) < limit:
                return

    def search(self, collection: str, request: VectorQuery) -> list[VectorHit]:
        predicate = _expression(collection, request.filters)
        dense = request.vector is not None
        if dense:
            if request.vector_field not in vector_fields(collection):
                raise InvalidInputError("Unknown Milvus vector field")
            branches = [(request.vector_field, 1.0)]
        else:
            branches = [
                (f"bm25_{name}", weight) for name, weight in weighted_fields(collection, request)
            ]
        if request.limit > 16384:
            raise InvalidInputError("Milvus top K exceeds 16384")
        # Match the engine's best-field scoring: apply every prefilter at the
        # server, then merge the bounded results using each requested boost.
        hits: dict[str, VectorHit] = {}
        for field, weight in branches:
            rows = self._call(
                "entities/search",
                collection,
                annsField=field,
                data=[request.vector if dense else request.text],
                filter=predicate,
                limit=request.limit,
                consistencyLevel="Strong",
                outputFields=_output(collection, request.include_vectors),
                searchParams={"metricType": "COSINE" if dense else "BM25"},
            )
            if not isinstance(rows, list):
                raise StorageError("Malformed Milvus search result")
            for row in rows:
                data = _record(collection, row, request.include_vectors)
                score = row.get("distance")
                if not isinstance(score, (int, float)) or not math.isfinite(score):
                    raise StorageError("Invalid Milvus result score")
                if not dense and score <= 0:
                    continue
                score = cosine_distance_to_score(1 - score) if dense else weight * score
                if data.id not in hits or hits[data.id].score < score:
                    hits[data.id] = VectorHit(data.id, score, data.payload, data.vectors)
        return sorted(hits.values(), key=lambda h: (-h.score, h.id))[: request.limit]

    def publish(self, collection: str) -> None:
        # A strong read waits for prior writes without forcing a tiny sealed segment per batch.
        rows = self._call(
            "entities/query",
            collection,
            filter="",
            outputFields=["id"],
            limit=1,
            consistencyLevel="Strong",
        )
        if not isinstance(rows, list):
            raise StorageError("Malformed Milvus publication response")

    def drop(self, collection: str) -> None:
        if self.dimensions(collection) is not None:
            self._call("collections/drop", collection)
