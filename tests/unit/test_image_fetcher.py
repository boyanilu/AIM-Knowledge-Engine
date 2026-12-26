from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from aimlab.sag.modules.load.images.fetcher import (
    ImageFetcher,
    ImageLoadError,
    sanitize_image_src,
)


def _png(size: tuple[int, int] = (64, 64)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, "white").save(output, format="PNG")
    return output.getvalue()


async def test_fetcher_loads_relative_image_with_byte_cap(tmp_path: Path) -> None:
    markdown = tmp_path / "doc.md"
    markdown.write_text("![x](images/x.png)", encoding="utf-8")
    image = tmp_path / "images" / "x.png"
    image.parent.mkdir()
    image.write_bytes(_png())
    fetcher = ImageFetcher(max_bytes=100_000)

    loaded = await fetcher.fetch("images/x.png", source_path=markdown)

    assert loaded.data == image.read_bytes()
    assert loaded.mime_type == "image/png"
    assert len(loaded.sha256) == 64


async def test_fetcher_rejects_path_escape(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    markdown = root / "doc.md"
    markdown.write_text("", encoding="utf-8")
    (tmp_path / "secret.png").write_bytes(_png())
    fetcher = ImageFetcher(max_bytes=100_000)

    with pytest.raises(ImageLoadError) as captured:
        await fetcher.fetch("../secret.png", source_path=markdown)

    assert captured.value.code == "image_path_outside_source"


@pytest.mark.parametrize(
    ("src", "prepare", "code"),
    [
        ("missing.png", None, "image_read_failed"),
        ("unsupported.svg", b"<svg/>", "unsupported_image_mime"),
        ("empty.png", b"", "empty_image"),
    ],
)
async def test_fetcher_rejects_invalid_local_files(
    tmp_path: Path,
    src: str,
    prepare: bytes | None,
    code: str,
) -> None:
    markdown = tmp_path / "doc.md"
    markdown.write_text("", encoding="utf-8")
    if prepare is not None:
        (tmp_path / src).write_bytes(prepare)
    fetcher = ImageFetcher(max_bytes=100_000)

    with pytest.raises(ImageLoadError) as captured:
        await fetcher.fetch(src, source_path=markdown)
    assert captured.value.code == code


async def test_fetcher_rejects_oversize_local_image(tmp_path: Path) -> None:
    markdown = tmp_path / "doc.md"
    markdown.write_text("", encoding="utf-8")
    (tmp_path / "large.png").write_bytes(_png())
    fetcher = ImageFetcher(max_bytes=10)

    with pytest.raises(ImageLoadError) as captured:
        await fetcher.fetch("large.png", source_path=markdown)

    assert captured.value.code == "image_too_large"


@pytest.mark.parametrize(
    "src",
    [
        "//example.com/x.png",
        "s3://bucket/x.png",
        "file:///tmp/x.png",
        "data:image/png;base64,iVBORw0KGgo=",
    ],
)
async def test_fetcher_rejects_non_http_url_sources(src: str) -> None:
    fetcher = ImageFetcher(max_bytes=100_000)

    with pytest.raises(ImageLoadError) as captured:
        await fetcher.fetch(src, source_path=Path("doc.md"))

    assert captured.value.code == "unsupported_image_source"


def test_sanitize_image_src_removes_remote_secrets_only() -> None:
    assert (
        sanitize_image_src("https://user:pass@example.com/a.png?token=secret#part")
        == "https://example.com/a.png"
    )
    assert sanitize_image_src("./images/a.png") == "./images/a.png"
    assert sanitize_image_src("<https://example.com/a.png?token=x>") == (
        "https://example.com/a.png"
    )
    assert sanitize_image_src("https://example.com:bad/a.png?token=x") == (
        "https://example.com/a.png"
    )


async def test_fetcher_native_absolute_path(tmp_path: Path) -> None:
    image = tmp_path / "outside" / "x.png"
    image.parent.mkdir()
    image.write_bytes(_png())
    markdown = tmp_path / "docs" / "doc.md"
    markdown.parent.mkdir()
    fetcher = ImageFetcher(max_bytes=100_000)

    if image.drive:
        # The parser treats a drive letter as a URL scheme. Keep this limitation
        # explicit until the engine deliberately changes its path policy.
        for reference in (str(image), image.as_posix()):
            with pytest.raises(ImageLoadError) as captured:
                await fetcher.fetch(reference, source_path=markdown)
            assert captured.value.code == "unsupported_image_source"
        return

    loaded = await fetcher.fetch(str(image), source_path=markdown)

    assert loaded.data == image.read_bytes()
    assert loaded.mime_type == "image/png"


class _FakeContent:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    async def iter_chunked(self, size: int) -> Any:
        for offset in range(0, len(self._payload), size):
            yield self._payload[offset : offset + size]


class _FakeResponse:
    def __init__(
        self,
        *,
        status: int = 200,
        payload: bytes = b"",
        content_length: int | None = None,
        content_type: str = "image/png",
    ) -> None:
        self.status = status
        self.content_length = content_length
        self.content = _FakeContent(payload)
        self.headers = {"Content-Type": content_type}

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class _FakeSession:
    def __init__(self, response: _FakeResponse | Exception) -> None:
        self._response = response
        self.closed = False
        self.requested: list[str] = []
        self.allow_redirects: bool | None = None
        self.max_redirects: int | None = None

    def get(self, url: str, *, allow_redirects: bool = True, max_redirects: int = 10) -> Any:
        self.requested.append(url)
        self.allow_redirects = allow_redirects
        self.max_redirects = max_redirects
        if isinstance(self._response, Exception):
            raise self._response
        return self._response

    async def close(self) -> None:
        self.closed = True


def _remote_fetcher(
    monkeypatch: pytest.MonkeyPatch,
    session: _FakeSession,
    *,
    max_bytes: int = 100_000,
) -> ImageFetcher:
    fetcher = ImageFetcher(max_bytes=max_bytes)

    async def _session(self: ImageFetcher) -> _FakeSession:
        self._session = session  # type: ignore[assignment]
        return session

    monkeypatch.setattr(ImageFetcher, "_ensure_session", _session)
    return fetcher


async def test_remote_fetch_downloads_image(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _png()
    session = _FakeSession(_FakeResponse(payload=payload, content_length=len(payload)))
    fetcher = _remote_fetcher(monkeypatch, session)

    loaded = await fetcher.fetch(
        "http://192.168.110.6:9000/a.png?X-Amz-Signature=abc", source_path=None
    )

    assert loaded.data == payload
    assert loaded.mime_type == "image/png"
    # 签名参数必须原样送达，否则预签名 URL 失效
    assert session.requested == ["http://192.168.110.6:9000/a.png?X-Amz-Signature=abc"]


async def test_remote_fetch_downloads_public_https(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _png()
    session = _FakeSession(_FakeResponse(payload=payload, content_length=len(payload)))
    fetcher = _remote_fetcher(monkeypatch, session)

    loaded = await fetcher.fetch("https://httpbin.org/image/png", source_path=None)

    assert loaded.data == payload
    assert session.requested == ["https://httpbin.org/image/png"]


async def test_remote_fetch_follows_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    """图床/CDN 普遍用 302 跳到实际存储，必须跟随且限制跳数。"""
    payload = _png()
    session = _FakeSession(_FakeResponse(payload=payload))
    fetcher = _remote_fetcher(monkeypatch, session)

    await fetcher.fetch("https://cdn.example.com/a.png", source_path=None)

    assert session.allow_redirects is True
    assert session.max_redirects == 5


async def test_remote_fetch_maps_error_status(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _FakeSession(_FakeResponse(status=404))
    fetcher = _remote_fetcher(monkeypatch, session)

    with pytest.raises(ImageLoadError) as captured:
        await fetcher.fetch("http://192.168.110.6/a.png", source_path=None)

    assert captured.value.code == "image_fetch_failed"


async def test_remote_fetch_rejects_lying_content_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Content-Length 谎报为小值时，实际字节流仍必须被截断。"""
    session = _FakeSession(_FakeResponse(payload=b"x" * 5_000, content_length=10))
    fetcher = _remote_fetcher(monkeypatch, session, max_bytes=1_000)

    with pytest.raises(ImageLoadError) as captured:
        await fetcher.fetch("http://192.168.110.6/a.png", source_path=None)

    assert captured.value.code == "image_too_large"


async def test_remote_fetch_maps_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _FakeSession(TimeoutError())
    fetcher = _remote_fetcher(monkeypatch, session)

    with pytest.raises(ImageLoadError) as captured:
        await fetcher.fetch("http://192.168.110.6/a.png", source_path=None)

    assert captured.value.code == "image_fetch_timeout"


async def test_aclose_closes_session(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _png()
    session = _FakeSession(_FakeResponse(payload=payload))
    fetcher = _remote_fetcher(monkeypatch, session)

    await fetcher.fetch("http://192.168.110.6/a.png", source_path=None)
    await fetcher.aclose()

    assert session.closed is True


async def test_aclose_without_remote_fetch_is_noop() -> None:
    await ImageFetcher(max_bytes=100_000).aclose()
