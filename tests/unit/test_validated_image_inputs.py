"""Validated image failures retain metadata without retaining download buffers."""

from __future__ import annotations

import gc
import weakref

import pytest

from aimlab.sag.modules.load.images._inputs import ValidatedImageInputs
from aimlab.sag.modules.load.images.fetcher import ImageFetcher, ImageLoadError


class _DownloadBuffer(bytearray):
    pass


def _remember_failure(inputs):
    buffer = _DownloadBuffer(b"x" * (1024 * 1024))
    reference = weakref.ref(buffer)
    try:
        raise ImageLoadError(
            "image exceeded the per-image limit", stage="parse", code="image_too_large"
        )
    except ImageLoadError as error:
        inputs.remember("image.png", error)
    return reference


def test_failed_image_does_not_retain_download_buffer():
    inputs = ValidatedImageInputs(1024)
    buffer = _remember_failure(inputs)
    inputs.clear_bytes()
    gc.collect()

    assert buffer() is None
    assert inputs.fingerprint_rows() == [["image.png", "image_too_large"]]


async def test_failed_image_load_creates_fresh_error_with_safe_metadata():
    inputs = ValidatedImageInputs(1024)
    original = ImageLoadError(
        "image request failed",
        stage="parse",
        code="image_fetch_failed",
        cause_summary="status=403",
        cause=RuntimeError("provider internals"),
    )
    inputs.remember("image.png", original)
    fetcher = ImageFetcher(max_bytes=1024)
    with pytest.raises(ImageLoadError) as first:
        await inputs.load("image.png", fetcher, None)
    with pytest.raises(ImageLoadError) as second:
        await inputs.load("image.png", fetcher, None)

    assert first.value is not original
    assert second.value is not first.value
    assert first.value.code == "image_fetch_failed"
    assert first.value.message == "image request failed"
    assert first.value.stage == "parse"
    assert first.value.cause_summary == "status=403"
    assert first.value.cause is first.value.__cause__ is first.value.__context__ is None
    assert inputs.fingerprint_rows() == [["image.png", "image_fetch_failed"]]
