"""Cross-version image identities, independent of the machine's MIME registry."""

from __future__ import annotations

import hashlib
import mimetypes
from unittest.mock import Mock

import pytest

from aimlab.sag.config import EmbeddingConfig
from aimlab.sag.multimodal import fingerprints as fp
from aimlab.sag.multimodal.embedding import DashScopeEmbeddingAdapter


def _adapter(**overrides):
    config = EmbeddingConfig(
        model="qwen3-vl-embedding",
        base_url="https://gateway.invalid/compatible-mode/v1",
        schema_dimensions=2560,
        max_tokens=8192,
    )
    return DashScopeEmbeddingAdapter(config.model_copy(update=overrides), keyless=True)


@pytest.mark.parametrize(
    ("hint", "v1", "v2", "portable"),
    [
        (
            "第一节 示意图",
            "47ca712b8e9199023429a66d2645d782861212362636e010d99210bfcfc86f2b",
            "bf876ffda0717675a06c83866a45a7b26e07f2cb21f97a2d26579821364c461a",
            "4b52a964398ce24f99d7ada1b2464f7c9d63e8804f8f8d0a1e44ebf5cf0a5d4b",
        ),
        (
            "",
            "066149cf5c5fba8073b89e3c7e3833602f8e08909d56c0eccddf1f4e94fa7ba3",
            "1c0d00c3c5077c8574e1cdb7873d5ef66ce61c413caed89d14f68dce76edff84",
            "6a42910f6a6ff7fc481f3d476601ec3225f266c74d794ecbefccf5411f620836",
        ),
    ],
)
def test_pre_migration_index_and_export_keys(monkeypatch, hint, v1, v2, portable):
    # Captured with AIM Knowledge Base 5849cac and its pre-migration DashScope adapter.
    monkeypatch.setitem(mimetypes.types_map, ".jpg", "image/pjpeg")
    assert fp.image_mime("one.JPG") == "image/jpeg"
    for old_mimes, expected in [
        ({".jpg": "image/jpeg"}, v1),
        ({".jpg": "image/pjpeg"}, v2),
        ({}, v2),
    ]:
        monkeypatch.setattr(fp, "LEGACY_IMAGE_MIMES", old_mimes)
        args = (b"old-image", "one.JPG", hint, _adapter())
        assert fp.image_fingerprints(*args, portable=True) == (expected, bytes.fromhex(portable))
        assert fp.image_fingerprints(*args) == (expected, None)


def test_unregistered_extensions_and_unreadable_registry_are_distinct(monkeypatch):
    monkeypatch.setattr(mimetypes, "guess_type", lambda name: (None, None))
    old = fp.legacy_image_mimes()
    assert old[".webp"] == "image/webp"
    assert old[".png"] == old[".jpg"] == "image/jpeg"
    monkeypatch.setattr(mimetypes, "guess_type", Mock(side_effect=PermissionError))
    assert fp.legacy_image_mimes() == {}
    assert fp.image_mime("image.png") == "image/png"


def test_profile_and_wire_input_survive_a_gateway_change():
    original = _adapter()
    migrated = _adapter(
        model="provider/Qwen3-VL-Embedding",
        base_url="https://alternate.invalid/api/v1",
        max_tokens=512,
        api_key="unused",
    )
    expected = {
        "version": 1,
        "model": "qwen3-vl-embedding",
        "schema_dimensions": 2560,
        "request_dimensions": None,
        "dtype": "float32",
        "recipe_id": "image.multimodal.v1",
        "formatter_version": "dashscope.multimodal.text.v1",
        "input_hash_algorithm": "sha256",
    }
    assert (
        fp.build_image_vector_profile(original)
        == fp.build_image_vector_profile(migrated)
        == expected
    )
    assert fp.valid_profile(expected, 2560)
    assert not fp.valid_profile({**expected, "request_dimensions": True}, 2560)
    assert (
        fp.profile_mismatch(expected, {**expected, "request_dimensions": 2560})
        == "request_dimension_mismatch"
    )
    args = (b"data", "test.png", "示意图")
    local, export = fp.image_fingerprints(*args, original, portable=True)
    other, imported = fp.image_fingerprints(*args, migrated, portable=True)
    assert local != other and export == imported
    assert (
        fp.image_fingerprints(b"other", "test.png", "示意图", migrated, portable=True)[1] != export
    )


def test_versioned_profile_keeps_route_case_and_rejects_ambiguous_legacy_labels():
    def profile(version):
        return fp.build_image_vector_profile(
            _adapter(model=f"provider/Qwen3-VL-Embedding:{version}")
        )

    current = profile("Prod")
    assert fp.valid_profile(current, 2560)
    assert current["version"] == 2 and current["model"] == "qwen3-vl-embedding:Prod"
    assert fp.profile_mismatch(current, current) is None
    assert fp.profile_mismatch(current, profile("prod")) == "model_version_mismatch"
    assert fp.profile_mismatch({**current, "version": 1}, current) == "model_version_mismatch"


def test_matcher_caches_only_equal_hints_and_extensions(monkeypatch):
    monkeypatch.setattr(fp, "LEGACY_IMAGE_MIMES", {".jpg": "image/jpeg", ".png": "image/jpeg"})
    adapter = _adapter()
    local, _ = fp.image_fingerprints(b"data", "first.jpg", "第一节 示意图", adapter)
    observed = Mock(wraps=adapter)
    matches = fp.fingerprint_matcher(hashlib.sha256(b"data").hexdigest(), observed)
    row = {
        "heading": "第一节",
        "caption": "示意图",
        "image_path": "first.jpg",
        "input_fingerprint": local,
    }
    assert matches(row) and matches({**row, "image_path": "other.JPG"})
    assert not matches({**row, "input_fingerprint": None})
    assert observed.prepare_input.call_count == 1
    assert not matches({**row, "caption": "changed"})
    assert not matches({**row, "image_path": "image.png"})
    assert observed.prepare_input.call_count == 3
