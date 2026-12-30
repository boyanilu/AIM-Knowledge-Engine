"""Immutable, validated extraction outputs with request-relative references."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import ConfigDict, Field, model_validator

from aimlab.sag.exceptions import ValidationError
from aimlab.sag.modules.extract.schema import ExtractedEntity, StrictReference
from aimlab.sag.validation import SagBaseModel


class CanonicalEvent(SagBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    title: str = Field(min_length=1, max_length=5000)
    content: str = Field(min_length=1, max_length=100000)
    summary: str = Field(default="", max_length=20000)
    references: tuple[StrictReference, ...] = ()
    entities: tuple[ExtractedEntity, ...] = ()
    is_valid: bool = Field(default=True, strict=True)
    children: tuple[CanonicalEvent, ...] = ()


def persistent_event(item: dict[str, Any]) -> dict[str, Any]:
    """Copy the event tree without audit-only model reasoning."""
    return {
        **{key: value for key, value in item.items() if key not in {"reason", "children"}},
        "children": [persistent_event(child) for child in item.get("children") or ()],
    }


class CanonicalExtractionOutput(SagBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    items: tuple[CanonicalEvent, ...] = ()

    @classmethod
    def from_validated(cls, response: dict[str, Any]) -> CanonicalExtractionOutput:
        # JSON validation turns arrays into immutable tuples without coercing scalars.
        return cls.model_validate_json(
            json.dumps(
                {
                    "items": [
                        persistent_event(item) for item in response.get("data", {}).get("items", ())
                    ]
                },
                allow_nan=False,
            )
        )


class ExtractionPassArtifact(SagBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    output: CanonicalExtractionOutput
    ordinals: tuple[StrictReference, ...]
    effective_contents: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _mapping(self) -> ExtractionPassArtifact:
        if not self.ordinals or len(set(self.ordinals)) != len(self.ordinals):
            raise ValidationError("pass ordinals must be nonempty and unique")
        if self.effective_contents and len(self.effective_contents) != len(self.ordinals):
            raise ValidationError("pass contents and ordinals differ")
        pending = list(self.output.items)
        while pending:
            item = pending.pop()
            if any(ref > len(self.ordinals) for ref in item.references):
                raise ValidationError("canonical reference outside pass")
            pending.extend(item.children)
        return self


@dataclass(frozen=True)
class PreparedExtractionInput:
    messages_json: str
    schema_json: str
    prompt_role: str
    prompt_fingerprint: str
    language: str
    provider_schema_json: str | None = None


__all__ = [
    "CanonicalExtractionOutput",
    "ExtractionPassArtifact",
    "PreparedExtractionInput",
    "persistent_event",
]
