"""Generation-owned reuse artifacts and bounded JSON codecs; no storage I/O."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from aimlab.sag.exceptions import ValidationError
from aimlab.sag.modules.extract.artifacts import ExtractionPassArtifact
from aimlab.sag.validation import SagBaseModel

REUSE_KEY = "sag_reuse_v1"
MAX_REUSE_SNAPSHOT_BYTES = 32 * 1024 * 1024


class _ArtifactModel(SagBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    @field_validator("schema_version", mode="before", check_fields=False)
    @classmethod
    def _version(cls, value: Any) -> Any:
        if type(value) is not int or value != 1:
            raise ValidationError("unsupported artifact schema")
        return value


class ChunkExtractionArtifact(_ArtifactModel):
    schema_version: Literal[1] = 1
    input_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    non_time_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference_time: datetime
    passes: tuple[ExtractionPassArtifact, ...]

    @field_validator("reference_time")
    @classmethod
    def _time(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValidationError("artifact time must be aware")
        return value.astimezone(UTC)


class VectorBinding(_ArtifactModel):
    collection: str = Field(min_length=1, max_length=191, strict=True)
    record_id: str = Field(min_length=1, max_length=191, strict=True)
    field: str = Field(min_length=1, max_length=191, strict=True)
    key: str = Field(pattern=r"^[0-9a-f]{64}$")
    dimensions: int = Field(ge=1, le=2**63 - 1, strict=True)
    generation_id: str = Field(min_length=1, max_length=191, strict=True)
    source_id: str = Field(min_length=1, max_length=191, strict=True)
    data_source_id: str = Field(min_length=1, max_length=191, strict=True)


class ChunkReuseArtifact(_ArtifactModel):
    schema_version: Literal[1] = 1
    data_source_id: str = Field(min_length=1, max_length=191, strict=True)
    logical_source_id: str = Field(min_length=1, max_length=191, strict=True)
    source_id: str = Field(min_length=1, max_length=191, strict=True)
    generation_id: str = Field(min_length=1, max_length=191, strict=True)
    rank: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    extraction: ChunkExtractionArtifact | None = None
    vectors: tuple[VectorBinding, ...] = ()

    @model_validator(mode="after")
    def _binding_provenance(self) -> ChunkReuseArtifact:
        expected = (self.data_source_id, self.source_id, self.generation_id)
        if any(
            (item.data_source_id, item.source_id, item.generation_id) != expected
            for item in self.vectors
        ):
            raise ValidationError("vector binding belongs to another artifact generation")
        fields = [(item.collection, item.record_id, item.field) for item in self.vectors]
        if len(fields) != len(set(fields)):
            raise ValidationError("duplicate artifact vector field")
        return self


def encode_artifact(artifact: ChunkReuseArtifact) -> dict[str, Any]:
    return artifact.model_dump(mode="json")


def decode_artifact(value: Any) -> ChunkReuseArtifact | None:
    try:
        return ChunkReuseArtifact.model_validate(value)
    except (ValidationError, ValueError, TypeError):
        return None


def json_size(value: Any) -> int:
    return len(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    )


def admit_snapshot_entry(
    state: dict[str, Any], key: str, value: Any, *, maximum_bytes: int = MAX_REUSE_SNAPSHOT_BYTES
) -> bool:
    candidate = {**state, key: value}
    if json_size(candidate) > maximum_bytes:
        return False
    state[key] = value
    return True


def validate_reuse_state(
    value: Any, *, expected_data_source_id: str | None = None
) -> dict[str, Any]:
    """Reject corrupt current-operation snapshots instead of treating them as cache misses."""
    from aimlab.sag._source_reuse import valid_vector

    if (
        not isinstance(value, dict)
        or type(value.get("version")) is not int
        or value["version"] != 1
    ):
        raise ValidationError("invalid reuse snapshot version")
    if type(value.get("budget_exhausted")) is not bool:
        raise ValidationError("invalid reuse budget decision")
    if (
        not isinstance(value.get("artifacts"), dict)
        or not isinstance(value.get("vectors"), dict)
        or not isinstance(value.get("miss_reasons"), dict)
    ):
        raise ValidationError("invalid reuse snapshot containers")
    for raw in value["artifacts"].values():
        artifact = decode_artifact(raw)
        if artifact is None:
            raise ValidationError("invalid frozen artifact")
        if (
            artifact.logical_source_id != value.get("logical_source_id")
            or artifact.source_id != value.get("baseline_source_id")
            or artifact.generation_id != value.get("baseline_generation_id")
            or (
                expected_data_source_id is not None
                and artifact.data_source_id != expected_data_source_id
            )
        ):
            raise ValidationError("frozen artifact provenance changed")
    for token, item in value["vectors"].items():
        if (
            not isinstance(token, str)
            or not isinstance(item, dict)
            or item.get("origin") not in {"generated", "reused"}
        ):
            raise ValidationError("invalid vector snapshot identity")
        key = item.get("key")
        if (
            not isinstance(key, str)
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
        ):
            raise ValidationError("invalid vector snapshot key")
        if item.get("values") is None:
            if item.get("origin") != "generated" or item.get("dimensions") is not None:
                raise ValidationError("invalid vector miss")
        elif (
            type(item.get("dimensions")) is not int
            or valid_vector(item["values"], item["dimensions"]) is None
        ):
            raise ValidationError("invalid vector snapshot values")
    for reason, count in value["miss_reasons"].items():
        if not isinstance(reason, str) or type(count) is not int or count < 0 or count > 2**63 - 1:
            raise ValidationError("invalid reuse miss count")
    if json_size(value) > MAX_REUSE_SNAPSHOT_BYTES:
        raise ValidationError("reuse snapshot exceeds feature budget")
    return value
