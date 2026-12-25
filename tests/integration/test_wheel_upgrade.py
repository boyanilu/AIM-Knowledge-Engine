"""Open an official SAG store with the candidate wheel, using only loopback models."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import pytest
from input_isolation_models import local_models

from zleap.sag import DataEngine, EngineConfig
from zleap.sag.config import (
    EmbeddingConfig,
    JevConfig,
    LLMConfig,
    PgVectorConfig,
    PostgresConnectionConfig,
    RelationalConfig,
)
from zleap.sag.operations import OperationContext, ProcessSourceRequest
from zleap.sag.pipeline import (
    DocumentSource,
    ExtractionOptions,
    FileSource,
    MissingSearchCapabilityError,
    SearchOptions,
    SearchOutputOptions,
    SearchRequest,
    SearchScope,
    SourceDescriptor,
)

# zleap_sag-0.15.0-py3-none-any.whl, also pinned by AIM Knowledge Base.
UPSTREAM_SHA256 = "089b69aad011b2feade9cd3f382149e3d539d1830574df990e3b235a4c791a10"


def _request(document: Path) -> ProcessSourceRequest:
    content = document.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    data_source_id = str(uuid4())
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=str(uuid4()),
            idempotency_key=str(uuid4()),
            request_digest=digest,
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="worker",
            lease_seconds=30,
            isolation="input",
        ),
        source=DocumentSource(
            content=content.decode(),
            original_file=FileSource(path=str(document)),
            original_sha256=digest,
            descriptor=SourceDescriptor(
                data_source_id=data_source_id, source_id=str(uuid4()), source_type="article"
            ),
        ),
        extraction_options=ExtractionOptions(
            contract="rich", enable_article_summary=False, enable_parent_summary=False
        ),
    )


async def _snapshot(root: Path, endpoint: str, request: ProcessSourceRequest, pg_port: str) -> dict:
    storage = {}
    if pg_port:
        # Only use the dedicated database on the disposable loopback service.
        connection = PostgresConnectionConfig(
            host="127.0.0.1",
            port=int(pg_port),
            user="sag_isolation",
            password="local-test-only",
            database="sag_upgrade",
        )
        storage = {
            "relational": RelationalConfig.model_validate(connection.model_dump()),
            "vector": PgVectorConfig(connection=connection),
        }
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(root / "store"),
        llm=LLMConfig(api_key="local", model="local", base_url=endpoint, max_retries=0),
        embedding=EmbeddingConfig(
            api_key="local", model="local", base_url=endpoint, schema_dimensions=32
        ),
        jev=JevConfig(api_key="local", endpoint=f"{endpoint}/jev", max_retries=0),
        **storage,
    )
    data_source_id = request.context.fence_scope
    engine = DataEngine(config, data_source_id=data_source_id)
    if pg_port:
        await engine.init_schema()
    async with engine:
        receipt = await engine.process_source(request)
        assert receipt.status == "succeeded" and receipt.checkpoint == "ready", receipt
        snapshot = {"receipt": receipt.model_dump(mode="json")}
        for strategy in ("vector", "full_expand", "pruned_expand_rff", "pruned_expand_jev"):
            search = SearchRequest(
                query="Acme migration",
                scope=SearchScope(
                    data_source_ids=(data_source_id,),
                    source_ids=(request.source.descriptor.source_id,),
                ),
                options=SearchOptions(
                    strategy=strategy,
                    return_type="chunk",
                    output=SearchOutputOptions(
                        return_graph=strategy != "vector", include_ranked_candidates=True
                    ),
                ),
            )
            if pg_port and strategy != "vector":
                # The upstream planner requires lexical recall, including for
                # full_expand's empty-entity fallback. Bare pgvector lacks BM25.
                with pytest.raises(MissingSearchCapabilityError) as error:
                    await engine.search(search)
                assert error.value.code == "missing_search_capability:lexical_search"
                snapshot[strategy] = error.value.code
                continue
            result = await engine.search(search)
            assert result.stats["strategy"]["resolved"] == strategy
            assert result.chunks
            assert result.stats["ranking"]["fallback_reason"] is None
            ranked = result.stats["ranked_candidates"]
            if strategy != "vector":
                assert len(ranked) == 2 and result.graph is not None
            if strategy == "pruned_expand_jev":
                assert [item["score"] for item in ranked] == [0.95, 0.25]
            # Compare both event ordering and the hydrated chunks consumed by AIM.
            snapshot[strategy] = {
                "result": result.model_dump(mode="json", exclude={"stats"}),
                "ranked_candidates": ranked,
            }
        return snapshot


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["lancedb", "pgvector"])
async def test_aim_replays_upstream_store_without_reextraction(
    tmp_path: Path, backend: str
) -> None:
    path = os.getenv("SAG_UPSTREAM_WHEEL")
    if not path:
        pytest.skip("set SAG_UPSTREAM_WHEEL to the official 0.15.0 wheel")
    pg_port = os.getenv("SAG_UPGRADE_PG_PORT", "") if backend == "pgvector" else ""
    if backend == "pgvector" and not pg_port:
        pytest.skip("set SAG_UPGRADE_PG_PORT for the disposable sag_upgrade pgvector database")
    wheel = Path(path)
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == UPSTREAM_SHA256
    upstream = tmp_path / "upstream"
    with ZipFile(wheel) as archive:
        archive.extractall(upstream)
    (tmp_path / "document.md").write_text(
        "# 迁移记录\n\nAcme Corporation tested a backup and completed the database migration.",
        encoding="utf-8",
    )
    with local_models(rich=True) as models:
        subprocess.run(
            [sys.executable, __file__, str(tmp_path), models.base_url, pg_port],
            env={**os.environ, "PYTHONPATH": str(upstream)},
            check=True,
            timeout=120,
        )
        calls = models.calls.copy()
        assert calls
        request = ProcessSourceRequest.model_validate_json((tmp_path / "request.json").read_bytes())
        actual = await _snapshot(tmp_path, models.base_url, request, pg_port)
        assert models.calls == calls
        assert actual == json.loads((tmp_path / "baseline.json").read_bytes())


if __name__ == "__main__":
    # The two distributions share an import name, so seed in a fresh interpreter.
    import zleap.sag

    root = Path(sys.argv[1])
    assert Path(zleap.sag.__file__).is_relative_to(root / "upstream")
    request = _request(root / "document.md")
    (root / "request.json").write_text(request.model_dump_json(), encoding="utf-8")
    baseline = asyncio.run(_snapshot(root, sys.argv[2], request, sys.argv[3]))
    (root / "baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
