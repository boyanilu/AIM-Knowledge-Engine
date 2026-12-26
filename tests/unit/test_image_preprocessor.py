from __future__ import annotations

import hashlib
import io

import pytest
from PIL import Image

from aimlab.sag.modules.load.images.fetcher import ImageLoadError
from aimlab.sag.modules.load.images.preprocessor import preprocess_image
from aimlab.sag.modules.load.images.types import LoadedImage


def _loaded(size: tuple[int, int]) -> LoadedImage:
    output = io.BytesIO()
    Image.new("RGB", size, "white").save(output, format="PNG")
    data = output.getvalue()
    return LoadedImage(
        data=data, mime_type="application/octet-stream", sha256=hashlib.sha256(data).hexdigest()
    )


async def test_preprocessor_marks_31px_short_edge_as_tiny_without_mutating_bytes() -> None:
    loaded = _loaded((31, 80))
    enriched, code = await preprocess_image(loaded, min_short_edge=32)

    assert code == "tiny_image"
    assert (enriched.width, enriched.height) == (31, 80)
    assert enriched.mime_type == "image/png"
    assert enriched.data is loaded.data


async def test_preprocessor_accepts_32px_boundary() -> None:
    enriched, code = await preprocess_image(_loaded((32, 80)), min_short_edge=32)
    assert code is None
    assert (enriched.width, enriched.height) == (32, 80)


async def test_preprocessor_rejects_corrupt_image() -> None:
    loaded = LoadedImage(data=b"not-image", mime_type="image/png", sha256="x")
    with pytest.raises(ImageLoadError) as captured:
        await preprocess_image(loaded, min_short_edge=32)
    assert captured.value.code == "invalid_image"
