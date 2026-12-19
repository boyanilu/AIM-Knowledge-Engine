"""图片缓存淘汰后的临时重读故障不应把整个持久任务变成终态。"""

from __future__ import annotations

import pytest
from test_input_isolation import _image_analysis_response, _image_processing_request

from zleap.sag import DataEngine
from zleap.sag.modules.load.images.fetcher import ImageLoadError


@pytest.mark.parametrize("failure_code", ["image_fetch_timeout", "image_fetch_failed"])
async def test_evicted_image_reread_failure_allows_same_operation_retry(
    tmp_path, monkeypatch, failure_code
):
    request, config, first = _image_processing_request(tmp_path)
    png = first.read_bytes()
    first.write_bytes(png + b"0" * (400 - len(png)))
    second = tmp_path / "other.png"
    second.write_bytes(png + b"1" * (400 - len(png)))
    request = request.model_copy(
        update={
            "source": request.source.model_copy(
                update={"content": f"![first]({first})\n\n![second]({second})"}
            )
        }
    )
    config.vlm.max_image_bytes = 512
    config.image_processing.max_concurrency = 1

    async with DataEngine(config, data_source_id=request.context.fence_scope) as engine:
        fetcher = engine._image_enricher._fetcher
        original = fetcher.fetch
        reads = {}

        async def unavailable_once(src, *, source_path):
            reads[src] = reads.get(src, 0) + 1
            if src == str(first) and reads[src] == 2:
                # Preflight succeeds; only the evicted image's second read fails.
                raise ImageLoadError(
                    "temporary image transport failure", stage="parse", code=failure_code
                )
            return await original(src, source_path=source_path)

        async def analyze(*args, **kwargs):
            return _image_analysis_response()

        async def extract(*args, **kwargs):
            return {"type": "response", "data": {"items": []}}

        monkeypatch.setattr(fetcher, "fetch", unavailable_once)
        monkeypatch.setattr(engine.resources.vlm, "chat_with_schema", analyze)
        monkeypatch.setattr(engine.resources.llm, "chat_with_schema", extract)
        monkeypatch.setattr(engine.resources.llm, "chat_with_schema_once", extract)
        failed = await engine.process_source(request)
        assert failed.status == "failed"
        assert failed.retryable is True
        assert failed.checkpoint == "accepted"

        monkeypatch.setattr(fetcher, "fetch", original)
        resumed = await engine.process_source(request)
        assert resumed.status == "succeeded", resumed
        assert resumed.attempts == failed.attempts + 1
        assert await engine.process_source(request) == resumed
