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

# Only the seeding subprocess has the official wheel on its import path.
if __name__ == "__main__":
    from zleap import sag
    from zleap.sag import config, operations, pipeline
else:
    from aimlab import sag
    from aimlab.sag import config, operations, pipeline

# Official zleap_sag-0.15.0-py3-none-any.whl.
UPSTREAM_SHA256 = "089b69aad011b2feade9cd3f382149e3d539d1830574df990e3b235a4c791a10"


def _request(document: Path) -> operations.ProcessSourceRequest:
    content = document.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    data_source_id = str(uuid4())
    return operations.ProcessSourceRequest(
        context=operations.OperationContext(
            operation_id=str(uuid4()),
            idempotency_key=str(uuid4()),
            request_digest=digest,
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="worker",
            lease_seconds=30,
            isolation="input",
        ),
        source=pipeline.DocumentSource(
            content=content.decode(),
            original_file=pipeline.FileSource(path=str(document)),
            original_sha256=digest,
            descriptor=pipeline.SourceDescriptor(
                data_source_id=data_source_id, source_id=str(uuid4()), source_type="article"
            ),
        ),
        extraction_options=pipeline.ExtractionOptions(
            contract="rich", enable_article_summary=False, enable_parent_summary=False
        ),
    )


async def _snapshot(
    root: Path,
    endpoint: str,
    request: operations.ProcessSourceRequest,
    pg_port: str,
    *,
    pause: bool = False,
    check_resume_identity: bool = False,
) -> dict:
    storage = {}
    if pg_port:
        # Only use the dedicated database on the disposable loopback service.
        connection = config.PostgresConnectionConfig(
            host="127.0.0.1",
            port=int(pg_port),
            user="sag_isolation",
            password="local-test-only",
            database="sag_upgrade",
        )
        storage = {
            "relational": config.RelationalConfig.model_validate(connection.model_dump()),
            "vector": config.PgVectorConfig(connection=connection),
        }
    engine_config = sag.EngineConfig(
        storage_mode="normal",
        data_dir=str(root / "store"),
        llm=config.LLMConfig(api_key="local", model="local", base_url=endpoint, max_retries=0),
        embedding=config.EmbeddingConfig(
            api_key="local", model="local", base_url=endpoint, schema_dimensions=32
        ),
        jev=config.JevConfig(api_key="local", endpoint=f"{endpoint}/jev", max_retries=0),
        **storage,
    )
    cancellation = pipeline.CancellationToken()

    def stop_before_commit(event):
        if event.kind == "checkpoint" and event.checkpoint == "extract_prepared":
            cancellation.cancel()

    data_source_id = request.context.fence_scope
    if check_resume_identity:
        from aimlab.sag.exceptions import OperationConflictError

        # The old formatter alone is compatible with a prepared checkpoint.
        # A real setting change must still be rejected before claiming it.
        changed = engine_config.model_copy(deep=True)
        changed.embedding.max_tokens += 1
        async with sag.DataEngine(changed, data_source_id=data_source_id) as probe:
            with pytest.raises(OperationConflictError) as caught:
                await probe.process_source(request)
            assert caught.value.details["reason"] == "resume_configuration_changed"
            stored = await probe.get_operation_status(request.context.operation_id)
            assert stored.attempts == 1 and stored.checkpoint == "extract_prepared"
    engine = sag.DataEngine(
        engine_config, data_source_id=data_source_id, observer=stop_before_commit if pause else None
    )
    if pg_port:
        await engine.init_schema()
    async with engine:
        if pause:
            with pytest.raises(asyncio.CancelledError):
                await engine.process_source(request, cancellation=cancellation)
            paused = await engine.get_operation_status(request.context.operation_id)
            assert paused.status == "failed" and paused.retryable
            assert paused.checkpoint == "extract_prepared" and paused.attempts == 1
            return {"receipt": paused.model_dump(mode="json")}

        receipt = await engine.process_source(request)
        assert receipt.status == "succeeded" and receipt.checkpoint == "ready", receipt
        # SQLite's clock can tick between building the receipt and committing it.
        # Always compare replays and snapshots against the exact persisted state.
        stored = await engine.get_operation_status(receipt.operation_id)
        assert stored is not None
        if stored.updated_at != receipt.updated_at:
            assert not pg_port and stored.updated_at > receipt.updated_at
            receipt = receipt.model_copy(update={"updated_at": stored.updated_at})
        assert stored == receipt
        assert await engine.process_source(request) == stored
        snapshot = {"receipt": stored.model_dump(mode="json")}
        for strategy in ("vector", "full_expand", "pruned_expand_rff", "pruned_expand_jev"):
            search = pipeline.SearchRequest(
                query="Acme migration",
                scope=pipeline.SearchScope(
                    data_source_ids=(data_source_id,),
                    source_ids=(request.source.descriptor.source_id,),
                ),
                options=pipeline.SearchOptions(
                    strategy=strategy,
                    return_type="chunk",
                    output=pipeline.SearchOutputOptions(
                        return_graph=strategy != "vector", include_ranked_candidates=True
                    ),
                ),
            )
            if pg_port and strategy != "vector":
                # The upstream planner requires lexical recall, including for
                # full_expand's empty-entity fallback. Bare pgvector lacks BM25.
                with pytest.raises(pipeline.MissingSearchCapabilityError) as error:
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
@pytest.mark.parametrize("checkpoint", ["ready", "extract_prepared"])
async def test_aim_replays_upstream_store_without_reextraction(
    tmp_path: Path, backend: str, checkpoint: str
) -> None:
    path = os.getenv("SAG_UPSTREAM_WHEEL")
    if not path:
        pytest.skip("set SAG_UPSTREAM_WHEEL to the official 0.15.0 wheel")
    pg_port = os.getenv("SAG_UPGRADE_PG_PORT", "") if backend == "pgvector" else ""
    if backend == "pgvector" and not pg_port:
        pytest.skip("set SAG_UPGRADE_PG_PORT for the disposable sag_upgrade pgvector database")
    wheel = Path(path)
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == UPSTREAM_SHA256
    assert sag.DataEngine.__module__.startswith("aimlab.sag.")
    upstream = tmp_path / "upstream"
    with ZipFile(wheel) as archive:
        archive.extractall(upstream)
    (tmp_path / "document.md").write_text(
        "# 迁移记录\n\nAcme Corporation tested a backup and completed the database migration.",
        encoding="utf-8",
    )
    with local_models(rich=True) as models:
        subprocess.run(
            [sys.executable, __file__, str(tmp_path), models.base_url, pg_port, checkpoint],
            env={**os.environ, "PYTHONPATH": str(upstream)},
            check=True,
            timeout=120,
        )
        calls = models.calls.copy()
        assert calls
        request = operations.ProcessSourceRequest.model_validate_json(
            (tmp_path / "request.json").read_bytes()
        )
        actual = await _snapshot(
            tmp_path,
            models.base_url,
            request,
            pg_port,
            check_resume_identity=checkpoint == "extract_prepared",
        )
        assert models.calls == calls
        baseline = json.loads((tmp_path / "baseline.json").read_bytes())
        if checkpoint == "ready":
            # Derive the new score metadata from the old wheel's own graph.
            # Keep every original field, including score, rank and order.
            baseline["receipt"]["superseded_by"] = None
            if not pg_port:
                for profile, source in (("full_expand", "llm"), ("pruned_expand_rff", "rrf")):
                    ranked = baseline[profile]
                    [chunk] = ranked["result"]["chunks"]
                    winner = ranked["ranked_candidates"][0]["id"]
                    assert winner == chunk["metadata"]["event_ids"][0]
                    if source == "llm":
                        assert chunk["score"] is None
                    [similarity] = [
                        edge["confidence"]
                        for edge in ranked["result"]["graph"]["clues"]
                        if edge["method"] == "event_vector" and edge["to"] == winner
                    ]
                    chunk["metadata"].update(score_source=source, vector_score=similarity)
            assert actual == baseline
        else:
            assert actual["receipt"]["attempts"] == 2
            for key in ("operation_id", "generation_id", "source_id"):
                assert actual["receipt"][key] == baseline["receipt"][key]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    assert Path(sag.__file__).resolve().is_relative_to((root / "upstream").resolve())
    assert sag.DataEngine.__module__.startswith("zleap.sag.")
    request = _request(root / "document.md")
    (root / "request.json").write_text(request.model_dump_json(), encoding="utf-8")
    baseline = asyncio.run(
        _snapshot(root, sys.argv[2], request, sys.argv[3], pause=sys.argv[4] == "extract_prepared")
    )
    (root / "baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
