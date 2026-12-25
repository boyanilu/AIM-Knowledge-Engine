"""Open an official SAG store with the candidate wheel, using only loopback models."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from input_isolation_models import local_models

from zleap.sag import DataEngine, EngineConfig
from zleap.sag.config import EmbeddingConfig, LLMConfig
from zleap.sag.operations import OperationContext, ProcessSourceRequest
from zleap.sag.pipeline import (
    DocumentSource,
    ExtractionOptions,
    FileSource,
    SearchOptions,
    SearchOutputOptions,
    SearchRequest,
    SearchScope,
    SourceDescriptor,
)

# zleap_sag-0.15.0-py3-none-any.whl, also pinned by AIM Knowledge Base.
UPSTREAM_SHA256 = "089b69aad011b2feade9cd3f382149e3d539d1830574df990e3b235a4c791a10"
DATA_SOURCE = "11111111-1111-1111-1111-111111111111"
SOURCE = "22222222-2222-2222-2222-222222222222"


def _request(document: Path) -> ProcessSourceRequest:
    content = document.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id="process-1",
            idempotency_key="publish-1",
            request_digest=digest,
            fence_scope=DATA_SOURCE,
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
                data_source_id=DATA_SOURCE, source_id=SOURCE, source_type="article"
            ),
        ),
        extraction_options=ExtractionOptions(
            contract="rich", enable_article_summary=False, enable_parent_summary=False
        ),
    )


async def _snapshot(root: Path, endpoint: str, request: ProcessSourceRequest) -> dict:
    config = EngineConfig(
        storage_mode="normal",
        data_dir=str(root / "store"),
        llm=LLMConfig(api_key="local", model="local", base_url=endpoint, max_retries=0),
        embedding=EmbeddingConfig(
            api_key="local", model="local", base_url=endpoint, schema_dimensions=32
        ),
    )
    async with DataEngine(config, data_source_id=DATA_SOURCE) as engine:
        receipt = await engine.process_source(request)
        assert receipt.status == "succeeded" and receipt.checkpoint == "ready", receipt
        snapshot = {"receipt": receipt.model_dump(mode="json")}
        for strategy, kind in (("vector", "chunk"), ("pruned_expand_rff", "event")):
            result = await engine.search(
                SearchRequest(
                    query="Acme migration",
                    scope=SearchScope(data_source_ids=(DATA_SOURCE,), source_ids=(SOURCE,)),
                    options=SearchOptions(
                        strategy=strategy,
                        return_type=kind,
                        output=SearchOutputOptions(return_graph=kind == "event"),
                    ),
                )
            )
            assert result.chunks if kind == "chunk" else result.events
            # Timings vary across runs. Keep IDs, text, ranking, scores and graph.
            snapshot[strategy] = result.model_dump(mode="json", exclude={"stats"})
        return snapshot


@pytest.mark.integration
async def test_aim_replays_upstream_store_without_reextraction(tmp_path: Path) -> None:
    path = os.getenv("SAG_UPSTREAM_WHEEL")
    if not path:
        pytest.skip("set SAG_UPSTREAM_WHEEL to the official 0.15.0 wheel")
    wheel = Path(path)
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == UPSTREAM_SHA256
    upstream = tmp_path / "upstream"
    with ZipFile(wheel) as archive:
        archive.extractall(upstream)
    (tmp_path / "document.md").write_text(
        "# 迁移记录\n\nAcme Corporation completed the database migration.", encoding="utf-8"
    )
    with local_models(rich=True) as models:
        subprocess.run(
            [sys.executable, __file__, str(tmp_path), models.base_url],
            env={**os.environ, "PYTHONPATH": str(upstream)},
            check=True,
            timeout=120,
        )
        calls = models.calls.copy()
        assert calls
        request = ProcessSourceRequest.model_validate_json((tmp_path / "request.json").read_bytes())
        actual = await _snapshot(tmp_path, models.base_url, request)
        assert models.calls == calls
        assert actual == json.loads((tmp_path / "baseline.json").read_bytes())


if __name__ == "__main__":
    # The two distributions share an import name, so seed in a fresh interpreter.
    import zleap.sag

    root = Path(sys.argv[1])
    assert Path(zleap.sag.__file__).is_relative_to(root / "upstream")
    request = _request(root / "document.md")
    (root / "request.json").write_text(request.model_dump_json(), encoding="utf-8")
    baseline = asyncio.run(_snapshot(root, sys.argv[2], request))
    (root / "baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
