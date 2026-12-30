"""Public durable mutation contracts.

These DTOs are provider-neutral and safe for host applications to persist, replay, and
map without importing SAG ORM models or repositories.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, field_validator, model_serializer, model_validator

from aimlab.sag.exceptions import ValidationError as SagValidationError
from aimlab.sag.pipeline.contracts import (
    ContractModel,
    JsonValue,
    SourceInput,
)
from aimlab.sag.pipeline.options import (
    ChunkOptions,
    ExtractionOptions,
    IndexOptions,
    ParseOptions,
    ReplacePolicy,
)

_MAX_OPERATION_IDENTIFIER_CHARACTERS = 191
_MAX_FENCE_SCOPE_CHARACTERS = 512
_MAX_STORAGE_ID_CHARACTERS = 36
_MAX_DURABLE_REQUEST_BYTES = 32 * 1024 * 1024


class OperationType(StrEnum):
    PROCESS_SOURCE = "process_source"
    DELETE_SOURCE = "delete_source"
    DELETE_DATA_SOURCE = "delete_data_source"


class OperationStatus(StrEnum):
    ACCEPTED = "accepted"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class OperationCheckpoint(StrEnum):
    ACCEPTED = "accepted"
    PARSED = "parsed"
    CHUNKED = "chunked"
    INDEXED = "indexed"
    EXTRACT_PREPARED = "extract_prepared"
    EXTRACTED = "extracted"
    READY = "ready"
    DELETE_HIDDEN = "delete_hidden"
    VECTORS_DELETED = "vectors_deleted"
    RELATIONS_DELETED = "relations_deleted"


class OperationContext(ContractModel):
    operation_id: str
    idempotency_key: str
    request_digest: str
    fence_scope: str
    fence_token: int = Field(ge=1)
    owner_id: str
    lease_seconds: int = Field(default=300, ge=30, le=3600)
    deadline_at: datetime | None = None
    request_id: str | None = None
    trace_id: str | None = None
    isolation: Literal["input"] | None = None

    @model_serializer(mode="wrap")
    def _serialize_context(self, handler: Any) -> dict[str, Any]:
        payload = handler(self)
        if self.isolation is None:
            payload.pop("isolation", None)
        return payload

    @field_validator(
        "operation_id",
        "idempotency_key",
        "owner_id",
        "request_id",
        "trace_id",
    )
    @classmethod
    def _normalize_identifiers(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise SagValidationError("operation identifiers cannot be blank")
        if len(normalized) > _MAX_OPERATION_IDENTIFIER_CHARACTERS:
            raise SagValidationError(
                "operation identifiers cannot exceed "
                f"{_MAX_OPERATION_IDENTIFIER_CHARACTERS} characters"
            )
        return normalized

    @field_validator("fence_scope")
    @classmethod
    def _normalize_fence_scope(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise SagValidationError("fence_scope cannot be blank")
        if len(normalized) > _MAX_FENCE_SCOPE_CHARACTERS:
            raise SagValidationError(
                f"fence_scope cannot exceed {_MAX_FENCE_SCOPE_CHARACTERS} characters"
            )
        return normalized

    @field_validator("request_digest")
    @classmethod
    def _validate_digest(cls, value: str) -> str:
        normalized = value.strip().lower()
        if len(normalized) != 64 or any(ch not in "0123456789abcdef" for ch in normalized):
            raise SagValidationError("request_digest must be a SHA-256 hex digest")
        return normalized

    @field_validator("deadline_at")
    @classmethod
    def _normalize_deadline(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise SagValidationError("deadline_at must include a timezone")
        return value.astimezone(UTC)


class SourceImageIdentity(ContractModel):
    """A verified immutable image identity, separate from its delivery URL."""

    delivery_url: str = Field(min_length=1, max_length=8192)
    content_sha256: str
    size_bytes: int = Field(ge=0, le=2**63 - 1, strict=True)
    media_type: str = Field(min_length=1, max_length=255)

    @field_validator("content_sha256")
    @classmethod
    def _digest(cls, value: str) -> str:
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise SagValidationError("image digest must be canonical SHA-256 hex")
        return value


class SourceReuseOptions(ContractModel):
    """Reuse computations from one ready version of the same logical source."""

    baseline_source_id: str | None = None
    logical_source_id: str = Field(min_length=1, max_length=191)
    reference_time_policy: Literal["preserve_unchanged"] = "preserve_unchanged"
    reference_time: datetime
    image_identities: tuple[SourceImageIdentity, ...] = ()

    @field_validator("reference_time")
    @classmethod
    def _time(cls, value: datetime) -> datetime:
        normalized = OperationContext._normalize_deadline(value)
        assert normalized is not None
        return normalized

    @field_validator("baseline_source_id")
    @classmethod
    def _source_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or len(value) > _MAX_STORAGE_ID_CHARACTERS:
            raise SagValidationError("baseline_source_id must be a bounded storage ID")
        return value

    @field_validator("logical_source_id")
    @classmethod
    def _logical_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise SagValidationError("logical_source_id cannot be blank")
        return value

    @model_validator(mode="after")
    def _unique_images(self) -> SourceReuseOptions:
        urls = [image.delivery_url for image in self.image_identities]
        if len(urls) != len(set(urls)):
            raise SagValidationError("image delivery URLs must be unique")
        return self


class ProcessingReuseMiss(ContractModel):
    reason: Literal[
        "no_baseline",
        "baseline_not_ready",
        "artifact_missing",
        "artifact_invalid",
        "input_changed",
        "identity_unavailable",
        "related_events",
        "image_unverified",
        "vector_missing",
        "vector_invalid",
        "snapshot_budget_exceeded",
    ]
    count: int = Field(ge=0, le=2**63 - 1, strict=True)


class ProcessingReuseSummary(ContractModel):
    """Durable computation accounting; unavailable usage is never estimated."""

    schema_version: Literal[1] = 1
    source_chunk_count: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    extraction_total: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    extraction_reused: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    extraction_generated: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    checkpoint_restored: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    source_chunk_vector_fields_reused: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    source_chunk_vector_fields_generated: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    event_vector_fields_reused: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    event_vector_fields_generated: int = Field(default=0, ge=0, le=2**63 - 1, strict=True)
    llm_requests: int | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    prompt_tokens: int | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    completion_tokens: int | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    total_tokens: int | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    miss_reasons: tuple[ProcessingReuseMiss, ...] = ()
    parse_seconds: float | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    chunk_seconds: float | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    extract_seconds: float | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    embed_seconds: float | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    write_seconds: float | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)
    elapsed_seconds: float | None = Field(default=None, ge=0, le=2**63 - 1, strict=True)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _summary_version(cls, value: Any) -> Any:
        if type(value) is not int or value != 1:
            raise SagValidationError("processing summary schema must be integer 1")
        return value

    @field_validator(
        "parse_seconds",
        "chunk_seconds",
        "extract_seconds",
        "embed_seconds",
        "write_seconds",
        "elapsed_seconds",
        mode="before",
    )
    @classmethod
    def _finite_time(cls, value: Any) -> Any:
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise SagValidationError("processing times must be finite numbers")
        return value


class ProcessSourceRequest(ContractModel):
    context: OperationContext
    source: SourceInput
    reuse_options: SourceReuseOptions | None = None

    @model_serializer(mode="wrap")
    def _serialize_legacy_request(self, handler: Any) -> dict[str, Any]:
        payload = handler(self)
        if self.reuse_options is None:
            payload.pop("reuse_options", None)
        return payload

    parse_options: ParseOptions = Field(default_factory=ParseOptions)
    chunk_options: ChunkOptions = Field(default_factory=ChunkOptions)
    index_options: IndexOptions = Field(
        default_factory=lambda: IndexOptions(replace_policy=ReplacePolicy.REPLACE_CURRENT)
    )
    extraction_options: ExtractionOptions = Field(default_factory=ExtractionOptions)

    @model_validator(mode="after")
    def _require_durable_caller_owned_source(self) -> ProcessSourceRequest:
        descriptor = getattr(self.source, "descriptor", None)
        if descriptor is None or not descriptor.data_source_id or not descriptor.source_id:
            raise SagValidationError(
                "process_source requires descriptor.data_source_id and caller-owned source_id"
            )
        kind = getattr(self.source, "kind", None)
        if kind in {"file", "external"}:
            raise SagValidationError("process_source only accepts replayable inline source content")
        if kind == "article" and getattr(self.source, "content", None) is None:
            raise SagValidationError("process_source article input must carry inline content")
        if kind in {"conversation", "recording"} and not getattr(self.source, "units", ()):
            raise SagValidationError(f"process_source {kind} input must carry inline units")
        if (
            self.reuse_options is not None
            and descriptor.external_id != self.reuse_options.logical_source_id
        ):
            raise SagValidationError("reuse logical_source_id must match descriptor.external_id")
        encoded_size = len(
            json.dumps(
                self.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        if encoded_size > _MAX_DURABLE_REQUEST_BYTES:
            raise SagValidationError(
                f"process_source request exceeds {_MAX_DURABLE_REQUEST_BYTES} bytes"
            )
        return self


class DeleteSourceRequest(ContractModel):
    context: OperationContext
    data_source_id: str
    source_id: str

    @field_validator("data_source_id", "source_id")
    @classmethod
    def _normalize_target(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise SagValidationError("delete target identifiers cannot be blank")
        if len(normalized) > _MAX_STORAGE_ID_CHARACTERS:
            raise SagValidationError(
                f"delete target identifiers cannot exceed {_MAX_STORAGE_ID_CHARACTERS} characters"
            )
        return normalized


class DeleteDataSourceRequest(ContractModel):
    context: OperationContext
    data_source_id: str

    @field_validator("data_source_id")
    @classmethod
    def _normalize_target(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise SagValidationError("delete target identifier cannot be blank")
        if len(normalized) > _MAX_STORAGE_ID_CHARACTERS:
            raise SagValidationError(
                f"delete target identifier cannot exceed {_MAX_STORAGE_ID_CHARACTERS} characters"
            )
        return normalized


class OperationResult(ContractModel):
    operation_id: str
    idempotency_key: str
    request_digest: str
    operation_type: OperationType
    data_source_id: str
    source_id: str | None = None
    status: OperationStatus
    checkpoint: OperationCheckpoint
    fence_scope: str
    fence_token: int = Field(ge=1)
    generation_id: str | None = None
    retryable: bool | None = None
    failure_code: str | None = None
    failure_message: str | None = None
    superseded_by: str | None = None
    cleanup_pending: bool = False
    cleanup_error: str | None = None
    result: dict[str, JsonValue] | None = None
    extraction_progress: dict[str, JsonValue] | None = None
    attempts: int = Field(default=0, ge=0)
    created_at: datetime
    updated_at: datetime

    @property
    def terminal(self) -> bool:
        return self.status in {OperationStatus.SUCCEEDED, OperationStatus.FAILED}


__all__ = [
    "DeleteDataSourceRequest",
    "DeleteSourceRequest",
    "OperationCheckpoint",
    "OperationContext",
    "OperationResult",
    "OperationStatus",
    "OperationType",
    "ProcessSourceRequest",
    "SourceReuseOptions",
    "SourceImageIdentity",
    "ProcessingReuseSummary",
    "ProcessingReuseMiss",
]
