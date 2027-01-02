"""Read-only configuration identity for confirming a document operation before admission."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import URL, or_, select
from sqlalchemy.exc import SQLAlchemyError

from aimlab.sag.config import EngineConfig, RelationalConfig
from aimlab.sag.core.resources import close_model
from aimlab.sag.exceptions import ConfigError, InvalidInputError, ServiceUnavailableError

if TYPE_CHECKING:
    from aimlab.sag.core.adapters import AdapterRegistry
    from aimlab.sag.pipeline.options import ChunkOptions, ExtractionOptions


async def _entity_contract(
    relational: RelationalConfig, data_source_id: str, factories: Any
) -> list[dict[str, Any]]:
    from aimlab.sag.db import EntityType
    from aimlab.sag.readers._scope import same_id

    try:
        if relational.provider == "sqlite":
            # Confirmation can run before the runtime opens. Never provision a
            # missing database or try to change its journal mode on this path.
            path = Path(relational.path).resolve(strict=True)
            if not path.is_file():
                raise OSError("SQLite store is not a file")
            # SQLite parses the file URI after SQLAlchemy parses its URL. Let
            # both layers escape their own paths, including literal # and %.
            url = URL.create("sqlite", database=path.as_uri(), query={"mode": "ro", "uri": "true"})
            relational = relational.model_copy(
                update={
                    "path": str(url).removeprefix("sqlite:///"),
                    "sqlite_wal": False,
                }
            )
        store = factories.create_relational_store(relational.provider, config=relational)
        try:
            async with store.session() as session:
                rows = await session.scalars(
                    select(EntityType)
                    .where(
                        EntityType.is_active.is_(True),
                        or_(
                            EntityType.is_default.is_(True),
                            same_id(EntityType.data_source_id, data_source_id),
                        ),
                    )
                    .order_by(EntityType.is_default.desc())
                )
                # Extraction gives the first active default precedence over source overrides.
                contract: dict[str, dict[str, Any]] = {}
                for row in rows:
                    contract.setdefault(
                        row.type,
                        {
                            "type": row.type,
                            "name": row.name,
                            "description": row.description or "",
                            "value_format": row.value_format,
                            "value_constraints": row.value_constraints,
                        },
                    )
                return [contract[key] for key in sorted(contract)]
        finally:
            await store.close()
    except (OSError, SQLAlchemyError):
        raise ServiceUnavailableError(
            "Cannot read document entity definitions", details={"component": "entity_contract"}
        ) from None


async def _model_identities(config: EngineConfig, factories: Any) -> dict[str, Any]:
    async with AsyncExitStack() as stack:
        llm = factories.create_llm(config=config.llm)
        stack.push_async_callback(close_model, llm)
        embedding = factories.create_embedding(config=config.embedding)
        stack.push_async_callback(close_model, embedding)
        identities = {}
        for name, adapter in (("llm", llm), ("embedding", embedding)):
            reuse = getattr(adapter, "reuse_identity", None)
            identity = reuse() if callable(reuse) else None
            if identity is None:
                raise ServiceUnavailableError(
                    "A document adapter has no model identity",
                    details={"component": "model_identity"},
                )
            identities[name] = asdict(identity)
        return identities


async def document_configuration_digest(
    config: EngineConfig,
    data_source_id: str,
    *,
    chunking: ChunkOptions,
    extraction: ExtractionOptions,
    additional_inputs: Mapping[str, Any] | None = None,
    adapters: AdapterRegistry | None = None,
) -> str:
    """Fingerprint the effective document configuration without invoking models.

    Hosts may include parser and other application-specific JSON inputs. Their
    keys cannot replace engine fields. File contents and checkpoint eligibility
    remain independent of this confirmation digest.
    """
    from aimlab.sag.core.adapters import registry
    from aimlab.sag.core.prompt.manager import PromptManager
    from aimlab.sag.modules.extract.prompts import (
        ExtractionPromptRegistry,
        prompt_role_for_source_type,
    )
    from aimlab.sag.modules.extract.schema import extraction_response_schema

    if config.relational is None or config.vector is None:
        raise ConfigError("Missing document storage configuration")
    if not data_source_id.strip():
        raise InvalidInputError("Document identity requires a data source")
    factories = adapters if adapters is not None else registry
    entity_contract = await _entity_contract(config.relational, data_source_id, factories)
    prompt = ExtractionPromptRegistry.from_prompt_manager(PromptManager(language=config.language))
    # Keep the original flat JSON layout used by persisted AIM confirmations.
    chunk_options = chunking.model_dump(mode="json", exclude_defaults=True)
    chunk_options.update(strategy=chunking.strategy, max_tokens=chunking.max_tokens)
    vector = config.vector.model_dump(
        mode="json", exclude={"password": True, "api_key": True, "connection": {"password": True}}
    )
    if config.vector.provider == "oceanbase" and config.vector.connection.tls is None:
        vector["connection"].pop("tls", None)
    # Older confirmations already include the prompt language. Only record
    # an analyzer override when it changes the effective index language.
    if vector.get("index_language") in (None, config.language):
        vector.pop("index_language", None)
    excluded = {"api_key", "timeout", "max_retries"}
    payload = {
        "llm": config.llm.model_dump(mode="json", exclude=excluded),
        "embedding": config.embedding.model_dump(mode="json", exclude=excluded),
        "language": config.language,
        "storage": {
            "data_dir": str(Path(config.data_dir).resolve()),
            "relational": config.relational.model_dump(
                mode="json", include={"provider", "host", "port", "user", "database", "path"}
            ),
            "vector": vector,
        },
        "chunking": chunk_options,
        "max_entities_per_event": extraction.limits.max_entities_per_event,
        "model_identities": await _model_identities(config, factories),
        "prompt": asdict(
            prompt.load(prompt_role_for_source_type(extraction.source_type or "article"))
        ),
        "schema": extraction_response_schema(extraction.contract),
        "provider_schema": extraction_response_schema(extraction.contract, for_provider=True),
        "extraction_options": extraction.model_dump(mode="json", exclude={"execution"}),
        "entity_contract": entity_contract,
    }
    if additional_inputs:
        if payload.keys() & additional_inputs.keys():
            raise InvalidInputError("Document identity inputs cannot replace engine fields")
        payload.update(additional_inputs)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
