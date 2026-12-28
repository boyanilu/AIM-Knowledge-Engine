"""Provider-neutral storage value objects."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from aimlab.sag.exceptions import InvalidInputError

FilterOperator = Literal["eq", "in", "range", "exists", "and", "or", "not"]


@dataclass(frozen=True)
class Filter:
    """Backend-independent filter expression tree."""

    operator: FilterOperator
    field: str | None = None
    value: Any = None
    exact: bool = False
    children: tuple[Filter, ...] = ()

    @classmethod
    def eq(cls, field: str, value: Any, *, exact: bool = False) -> Filter:
        return cls("eq", field=field, value=value, exact=exact)

    @classmethod
    def one_of(cls, field: str, values: list[Any] | tuple[Any, ...]) -> Filter:
        return cls("in", field=field, value=tuple(values))

    @classmethod
    def range(cls, field: str, **bounds: Any) -> Filter:
        allowed = {"gt", "gte", "lt", "lte"}
        unknown = set(bounds) - allowed
        if unknown:
            raise InvalidInputError(f"未知 range 边界: {', '.join(sorted(unknown))}")
        return cls("range", field=field, value=dict(bounds))

    @classmethod
    def exists(cls, field: str) -> Filter:
        return cls("exists", field=field)

    @classmethod
    def all(cls, *children: Filter) -> Filter:
        return cls("and", children=tuple(children))

    @classmethod
    def any(cls, *children: Filter) -> Filter:
        return cls("or", children=tuple(children))

    @classmethod
    def negate(cls, child: Filter) -> Filter:
        return cls("not", children=(child,))


class _PartitionGroups(tuple[Filter, ...]):
    """Disjunction of owners with either managed IDs or active source/generation pairs."""

    @property
    def with_generations(self) -> bool:
        return bool(self) and isinstance(self[0].children[1].children, _GenerationPairs)

    def keys(self) -> list[tuple[str, ...]]:
        keys: list[tuple[str, ...]] = []
        for group in self:
            owner, inputs = group.children
            if isinstance(inputs.children, _GenerationPairs):
                keys.extend((owner.value, *pair) for pair in inputs.children.values())
            else:
                keys.extend((owner.value, source) for source in inputs.value)
        return keys


class _GenerationPairs(tuple[Filter, ...]):
    """Recognize an intact pair disjunction without changing the public Filter tree."""

    @classmethod
    def matching(cls, pairs: list[tuple[str, str]]) -> Filter:
        children = cls(
            Filter.all(Filter.eq("source_id", source), Filter.eq("generation_id", generation))
            for source, generation in pairs
        )
        return Filter("or", children=children)

    def values(self) -> list[tuple[str, str]]:
        return [(node.children[0].value, node.children[1].value) for node in self]


@dataclass(frozen=True)
class VectorRecord:
    """One logical record, with scalar payload and one or more named vectors."""

    id: str
    payload: dict[str, Any] = field(default_factory=dict)
    vectors: dict[str, list[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class VectorQuery:
    """Vector, lexical, filter-only, or match-all query without backend DSL."""

    vector: list[float] | None = None
    vector_field: str = "vector"
    text: str | None = None
    text_fields: tuple[str, ...] = ()
    filters: Filter | None = None
    limit: int = 10
    include_vectors: bool = False
    sort: tuple[tuple[str, Literal["asc", "desc"]], ...] = ()
    distinct_field: str | None = None

    def __post_init__(self) -> None:
        if self.limit < 1:
            raise InvalidInputError("VectorQuery.limit 必须大于 0")
        if self.sort and (self.vector is not None or self.text):
            raise InvalidInputError("VectorQuery.sort 仅支持过滤或 match-all 查询")
        if self.distinct_field and (self.vector is not None or self.text):
            raise InvalidInputError("VectorQuery.distinct_field 仅支持过滤或 match-all 查询")


@dataclass(frozen=True)
class VectorHit:
    id: str
    score: float
    payload: dict[str, Any]
    vectors: dict[str, list[float]] = field(default_factory=dict)


@dataclass(frozen=True)
class FailedItem:
    id: str
    error: str


@dataclass(frozen=True)
class BulkResult:
    succeeded_ids: tuple[str, ...] = ()
    failed_items: tuple[FailedItem, ...] = ()

    @property
    def success_count(self) -> int:
        return len(self.succeeded_ids)

    @property
    def failure_count(self) -> int:
        return len(self.failed_items)


@dataclass(frozen=True, slots=True)
class VectorTableResult:
    """One confirmed partition delete. An absent collection has no elapsed time."""

    position: int
    deleted_rows: int | None
    elapsed_ms: int | None


VectorDeleteCallback = Callable[[tuple[str, ...], VectorTableResult | None], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class ModelReuseIdentity:
    """Immutable effective model semantics, without credentials or execution limits."""

    provider: str
    endpoint: str | None
    model: str
    output_options_json: str
    formatter_version: str

    def __post_init__(self) -> None:
        for name in ("provider", "model", "formatter_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise InvalidInputError(f"ModelReuseIdentity.{name} 必须是非空规范字符串")
        if self.endpoint is not None and (
            not isinstance(self.endpoint, str) or not self.endpoint.strip()
        ):
            raise InvalidInputError("ModelReuseIdentity.endpoint 必须是非空字符串或 None")
        try:
            options = json.loads(self.output_options_json)
            if not isinstance(options, dict):
                raise InvalidInputError("model output options must be an object")
            canonical = json.dumps(options, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise InvalidInputError(
                "ModelReuseIdentity.output_options_json 必须是有限 JSON object"
            ) from exc
        object.__setattr__(self, "output_options_json", canonical)


@dataclass(frozen=True, slots=True)
class PreparedEmbeddingInput:
    """The exact provider input and the model semantics that produced it."""

    wire_text: str
    model_identity: ModelReuseIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.wire_text, str) or not isinstance(
            self.model_identity, ModelReuseIdentity
        ):
            raise InvalidInputError("PreparedEmbeddingInput 必须带文本及有效模型身份")


__all__ = [
    "FilterOperator",
    "Filter",
    "VectorRecord",
    "VectorQuery",
    "VectorHit",
    "FailedItem",
    "BulkResult",
    "VectorDeleteCallback",
    "VectorTableResult",
    "ModelReuseIdentity",
    "PreparedEmbeddingInput",
]
