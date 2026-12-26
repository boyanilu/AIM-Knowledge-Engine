from __future__ import annotations

import asyncio
import hashlib
import io
import logging
from pathlib import Path
from typing import Any

from PIL import Image

from aimlab.sag.config import ImageProcessingConfig
from aimlab.sag.core.ai.models import LLMRole
from aimlab.sag.modules.load.images.analyzer import BuiltinImageEnricher
from aimlab.sag.modules.load.images.fetcher import ImageLoadError
from aimlab.sag.modules.load.images.types import LoadedImage
from aimlab.sag.pipeline import CancellationToken, ParsedBlock


def _loaded(
    size: tuple[int, int] = (64, 64),
    color: str = "white",
) -> LoadedImage:
    output = io.BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    data = output.getvalue()
    return LoadedImage(data=data, mime_type="image/png", sha256=hashlib.sha256(data).hexdigest())


def _block(src: str = "image.png", key: str = "image-0") -> ParsedBlock:
    return ParsedBlock(
        block_key=key,
        block_type="image",
        content=f"![roadmap]({src})",
        raw_content=f"![roadmap]({src})",
        metadata={"image_src": src, "alt_text": "roadmap", "link": None},
    )


class _Prompts:
    def render(self, name: str) -> str:
        assert name == "image_analysis"
        return "请执行 OCR 和场景理解，只返回 JSON。"


class _Fetcher:
    def __init__(self, loaded: LoadedImage | None = None, error: Exception | None = None) -> None:
        self.loaded = loaded or _loaded()
        self.error = error
        self.closed = False
        self.fetched: list[str] = []

    async def fetch(self, src: str, *, source_path: Path | None) -> LoadedImage:
        _ = source_path
        self.fetched.append(src)
        if self.error:
            raise self.error
        return self.loaded

    async def aclose(self) -> None:
        self.closed = True


class _VLM:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []
        self.closed = False

    async def chat_with_schema(self, messages, response_schema):
        self.calls.append((messages, response_schema))
        return {
            "type": "图像",
            "analysis": {
                "objects": ["时间轴"],
                "scene": "产品季度发布路线图",
                "explain": {"时间轴": "展示版本发布时间"},
                "ocr_text": "Beta 版本将于 3 月发布",
                "reasoning": "Beta 版本计划于 3 月发布",
            },
        }

    async def aclose(self) -> None:
        self.closed = True


def _enricher(
    vlm: _VLM,
    fetcher: _Fetcher,
    *,
    detail: str | None = None,
) -> BuiltinImageEnricher:
    return BuiltinImageEnricher(
        vlm=vlm,
        prompt_manager=_Prompts(),
        options=ImageProcessingConfig(max_concurrency=2),
        max_image_bytes=100_000,
        detail=detail,
        model_name="fake-vlm",
        fetcher=fetcher,  # type: ignore[arg-type]
    )


async def test_concurrent_bound_image_scopes_do_not_share_bytes_or_leak() -> None:
    import base64

    vlm = _VLM()
    fetcher = _Fetcher()
    enricher = _enricher(vlm, fetcher)
    images = [_loaded(color="red"), _loaded(color="blue")]
    entered = 0
    both = asyncio.Event()

    async def parse_image(loaded):
        nonlocal entered
        with enricher._bind_inputs({"same.png": loaded}):
            entered += 1
            if entered == 2:
                both.set()
            await both.wait()
            return await enricher.enrich_many(
                (_block("same.png"),), source_path=None, cancellation=CancellationToken()
            )

    results = await asyncio.gather(*(parse_image(loaded) for loaded in images))
    assert all(blocks[0].metadata["image_enrichment"]["status"] == "success" for blocks in results)
    assert not fetcher.fetched
    sent = {
        messages[1].content[1]["image_url"]["url"].split(",", 1)[1] for messages, _ in vlm.calls
    }
    assert sent == {base64.b64encode(loaded.data).decode() for loaded in images}
    await enricher.enrich_many(
        (_block("same.png"),), source_path=None, cancellation=CancellationToken()
    )
    assert fetcher.fetched == ["same.png"]


async def test_enricher_uses_system_prompt_and_deduplicates_same_image() -> None:
    vlm = _VLM()
    fetcher = _Fetcher()
    enricher = _enricher(vlm, fetcher)

    blocks = await enricher.enrich_many(
        (_block(key="image-0"), _block(key="image-1")),
        source_path=Path("doc.md"),
        cancellation=CancellationToken(),
    )

    assert len(vlm.calls) == 1
    messages = vlm.calls[0][0]
    assert messages[0].role is LLMRole.SYSTEM
    assert messages[1].role is LLMRole.USER
    assert "data:image/png;base64," in messages[1].content[1]["image_url"]["url"]
    assert "detail" not in messages[1].content[1]["image_url"]
    assert all(block.metadata["image_enrichment"]["status"] == "success" for block in blocks)
    assert "Beta 版本将于 3 月发布" in blocks[0].content
    assert "data:image" not in str(blocks[0].metadata)


async def test_same_url_is_fetched_once() -> None:
    """同一 URL 重复出现时只抓取一次；远程场景下重复下载代价远高于本地读盘。"""
    fetcher = _Fetcher()
    enricher = _enricher(_VLM(), fetcher)
    url = "http://192.168.110.6:9000/a.png?X-Amz-Signature=abc"

    blocks = await enricher.enrich_many(
        tuple(_block(url, key=f"image-{index}") for index in range(3)),
        source_path=None,
        cancellation=CancellationToken(),
    )

    assert fetcher.fetched == [url]
    assert all(block.metadata["image_enrichment"]["status"] == "success" for block in blocks)


async def test_enricher_sends_explicit_detail() -> None:
    vlm = _VLM()
    enricher = _enricher(vlm, _Fetcher(), detail="high")

    await enricher.enrich_many(
        (_block(),), source_path=Path("doc.md"), cancellation=CancellationToken()
    )

    image_part = vlm.calls[0][0][1].content[1]
    assert image_part["image_url"]["detail"] == "high"


async def test_tiny_image_is_kept_without_calling_vlm() -> None:
    vlm = _VLM()
    enricher = _enricher(vlm, _Fetcher(_loaded((31, 64))))

    (block,) = await enricher.enrich_many(
        (_block(),), source_path=Path("doc.md"), cancellation=CancellationToken()
    )

    assert vlm.calls == []
    assert block.metadata["image_enrichment"]["status"] == "skipped"
    assert block.metadata["image_enrichment"]["error_code"] == "tiny_image"
    assert "超小图片，可忽略" in block.content


async def test_single_image_failure_degrades_and_close_releases_fetcher() -> None:
    vlm = _VLM()
    fetcher = _Fetcher(error=ImageLoadError("no", stage="parse", code="image_read_failed"))
    enricher = _enricher(vlm, fetcher)

    (block,) = await enricher.enrich_many(
        (_block("missing.png"),),
        source_path=Path("doc.md"),
        cancellation=CancellationToken(),
    )
    await enricher.aclose()

    assert block.metadata["image_enrichment"]["status"] == "failed"
    assert "未获取成功" in block.content
    assert fetcher.closed is True
    assert vlm.closed is False


async def test_enricher_respects_max_concurrency_for_distinct_images() -> None:
    class TrackingVLM(_VLM):
        def __init__(self) -> None:
            super().__init__()
            self.active = 0
            self.max_active = 0
            self.two_calls_active = asyncio.Event()

        async def chat_with_schema(self, messages, response_schema):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if self.active == 2:
                self.two_calls_active.set()
            try:
                await asyncio.wait_for(self.two_calls_active.wait(), timeout=1)
                return await super().chat_with_schema(messages, response_schema)
            finally:
                self.active -= 1

    class DistinctFetcher(_Fetcher):
        async def fetch(self, src: str, *, source_path: Path | None) -> LoadedImage:
            del source_path
            colors = {
                f"{index}.png": color
                for index, color in enumerate(("red", "green", "blue", "yellow", "black"))
            }
            return _loaded(color=colors[src])

    vlm = TrackingVLM()
    enricher = _enricher(vlm, DistinctFetcher())

    await enricher.enrich_many(
        tuple(_block(f"{index}.png", key=f"image-{index}") for index in range(5)),
        source_path=Path("doc.md"),
        cancellation=CancellationToken(),
    )

    assert len(vlm.calls) == 5
    assert vlm.max_active == 2


async def test_failure_logs_do_not_expose_signed_url_or_image_payload(
    caplog,
) -> None:
    secret = "private-signature"
    fetcher = _Fetcher(error=ImageLoadError("no", stage="parse", code="image_download_failed"))
    enricher = _enricher(_VLM(), fetcher)

    with caplog.at_level(logging.WARNING, logger="aimlab.sag.load.images"):
        (block,) = await enricher.enrich_many(
            (_block(f"https://example.com/x.png?token={secret}"),),
            source_path=None,
            cancellation=CancellationToken(),
        )

    assert secret not in caplog.text
    assert "data:image" not in caplog.text
    assert block.metadata["image_src"] == "https://example.com/x.png"


def test_image_prompt_retains_legacy_business_requirements() -> None:
    prompt = (
        Path(__file__).parents[2] / "src" / "aimlab" / "sag" / "prompts" / "image_analysis.yaml"
    ).read_text(encoding="utf-8")
    for phrase in ("物体识别", "场景理解", "OCR提取", "逻辑推理", "除OCR内容外"):
        assert phrase in prompt
