"""多模态(VLM)配置、消息类型放宽、日志预览与容器槽位单测(免真机)。"""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from aimlab.sag.config import EmbeddingConfig, EngineConfig, LLMConfig, VLMConfig
from aimlab.sag.core import resources
from aimlab.sag.core.adapters import defaults, registry
from aimlab.sag.core.ai.image_messages import image_part_from_file, user_message_with_images
from aimlab.sag.core.ai.llm import OpenAIClient, _preview
from aimlab.sag.core.ai.models import LLMMessage, LLMRole
from aimlab.sag.exceptions import ConfigError, ValidationError

# 1x1 透明 PNG
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _base_config(**extra: object) -> EngineConfig:
    return EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="sk-abc", model="qwen-flash", base_url="https://gw/v1"),
        embedding=EmbeddingConfig(model="e"),
        **extra,  # type: ignore[arg-type]
    )


@pytest.fixture()
def png(tmp_path: Path) -> Path:
    p = tmp_path / "sample.png"
    p.write_bytes(_PNG)
    return p


# ── 配置：凭据回退，但模型名不回退 ──────────────────────────────
def test_vlm_falls_back_to_llm_credentials() -> None:
    cfg = _base_config(vlm=VLMConfig(model="qwen-vl"))
    assert cfg.vlm is not None
    assert cfg.vlm.api_key == "sk-abc"
    assert cfg.vlm.base_url == "https://gw/v1"
    assert cfg.vlm.detail is None


def test_vlm_keeps_own_credentials_when_given() -> None:
    cfg = _base_config(vlm=VLMConfig(model="qwen-vl", api_key="sk-vlm", base_url="https://v/v1"))
    assert cfg.vlm is not None
    assert cfg.vlm.api_key == "sk-vlm"
    assert cfg.vlm.base_url == "https://v/v1"


def test_vlm_model_is_required() -> None:
    """model 不回退 llm.model：否则会静默拿文本模型跑图片请求。"""
    with pytest.raises(ValidationError):
        VLMConfig()  # type: ignore[call-arg]


def test_vlm_absent_by_default() -> None:
    assert _base_config().vlm is None


def test_vlm_rejects_unknown_structured_output_mode() -> None:
    with pytest.raises(ValidationError):
        VLMConfig(model="qwen-vl", structured_output_mode="nope")


# ── 显式配置注入 ────────────────────────────────────────────────
def test_vlm_config_reaches_resource_adapter() -> None:
    cfg = _base_config(
        vlm=VLMConfig(
            model="qwen-vl",
            temperature=0.1,
            top_p=0.8,
            frequency_penalty=0.2,
            presence_penalty=-0.1,
            timeout=42,
            detail="high",
            max_image_bytes=1234,
            structured_output_mode="prompt_only",
        )
    )
    adapter = resources.build_container(cfg).require_vlm()
    assert isinstance(adapter, defaults.OpenAIVLMAdapter)
    assert adapter._model_config["model"] == "qwen-vl"
    assert adapter._model_config["api_key"] == "sk-abc"
    assert adapter._model_config["top_p"] == 0.8
    assert adapter._model_config["frequency_penalty"] == 0.2
    assert adapter._model_config["presence_penalty"] == -0.1
    assert adapter._model_config["structured_output_mode"] == "prompt_only"


def test_from_env_builds_vlm_with_llm_credential_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STORAGE_MODE", "normal")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env-gw/v1")
    monkeypatch.setenv("LLM_MODEL", "text-model")
    monkeypatch.setenv("EMBEDDING_MODEL", "embedding-model")
    monkeypatch.setenv("VLM_MODEL", "vision-model")
    monkeypatch.setenv("VLM_TOP_P", "0.75")
    monkeypatch.setenv("VLM_FREQUENCY_PENALTY", "0.25")
    monkeypatch.setenv("VLM_PRESENCE_PENALTY", "-0.25")
    monkeypatch.setenv("VLM_STRUCTURED_OUTPUT_MODE", "json_object")
    monkeypatch.delenv("VLM_API_KEY", raising=False)
    monkeypatch.delenv("VLM_BASE_URL", raising=False)

    cfg = EngineConfig.from_env()

    assert cfg.vlm is not None
    assert cfg.vlm.model == "vision-model"
    assert cfg.vlm.api_key == "sk-env"
    assert cfg.vlm.base_url == "https://env-gw/v1"
    assert cfg.vlm.top_p == 0.75
    assert cfg.vlm.frequency_penalty == 0.25
    assert cfg.vlm.presence_penalty == -0.25
    assert cfg.vlm.structured_output_mode == "json_object"
    assert cfg.vlm.detail is None


# ── 容器槽位 ────────────────────────────────────────────────────
def test_container_has_no_vlm_without_config() -> None:
    c = resources.build_container(_base_config())
    assert c.vlm is None


def test_require_vlm_fails_loud_when_unconfigured() -> None:
    c = resources.build_container(_base_config())
    with pytest.raises(ConfigError, match="VLM"):
        c.require_vlm()


def test_container_builds_vlm_adapter_when_configured() -> None:
    c = resources.build_container(
        _base_config(
            vlm=VLMConfig(
                model="qwen-vl",
                temperature=0.1,
                top_p=0.8,
                structured_output_mode="json_object",
            )
        )
    )
    assert isinstance(c.vlm, defaults.OpenAIVLMAdapter)
    assert c.require_vlm() is c.vlm
    assert c.vlm._model_config == {
        "model": "qwen-vl",
        "api_key": "sk-abc",
        "base_url": "https://gw/v1",
        "temperature": 0.1,
        "max_tokens": 8000,
        "top_p": 0.8,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "timeout": 600,
        "max_retries": 3,
        "provider": "openai",
        "enable_think": False,
        "structured_output_mode": "json_object",
        "data_inspection": True,
    }


def test_vlm_registered_in_adapter_registry() -> None:
    assert "openai" in registry.available_providers("vlm")
    assert isinstance(registry.create_vlm(), defaults.OpenAIVLMAdapter)


async def test_vlm_client_uses_vlm_settings_not_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_TOP_P", "0.2")
    monkeypatch.setenv("LLM_FREQUENCY_PENALTY", "1.0")
    monkeypatch.setenv("LLM_PRESENCE_PENALTY", "1.5")
    cfg = _base_config(
        vlm=VLMConfig(
            model="qwen-vl",
            temperature=0.1,
            top_p=0.8,
            frequency_penalty=0.25,
            presence_penalty=-0.25,
            timeout=42,
        )
    )
    adapter = registry.create_vlm(config=cfg.vlm)
    client = await adapter._get()
    assert client.config.model == "qwen-vl"
    assert client.config.temperature == 0.1
    assert client.config.top_p == 0.8
    assert client.config.frequency_penalty == 0.25
    assert client.config.presence_penalty == -0.25
    assert client.config.timeout == 42
    await adapter.close()


async def test_container_vlm_config_is_not_changed_by_another_engine() -> None:
    first = _base_config(
        vlm=VLMConfig(
            model="vision-a",
            api_key="sk-a",
            base_url="https://gateway-a/v1",
            temperature=0.1,
            top_p=0.7,
        )
    )
    container = resources.build_container(first)

    second = _base_config(
        vlm=VLMConfig(
            model="vision-b",
            api_key="sk-b",
            base_url="https://gateway-b/v1",
            temperature=0.9,
            top_p=0.2,
        )
    )
    resources.build_container(second)

    adapter = container.require_vlm()
    client = await adapter._get()  # type: ignore[attr-defined]
    assert client.config.model == "vision-a"
    assert client.config.api_key == "sk-a"
    assert client.config.base_url == "https://gateway-a/v1"
    assert client.config.temperature == 0.1
    assert client.config.top_p == 0.7
    await adapter.close()


async def test_vlm_adapter_close_releases_underlying_client() -> None:
    cfg = _base_config(vlm=VLMConfig(model="qwen-vl"))
    adapter = registry.create_vlm(config=cfg.vlm)
    retry_client = await adapter._get()
    base_client = retry_client.client
    assert isinstance(base_client, OpenAIClient)
    assert base_client.client.is_closed() is False

    await adapter.close()

    assert base_client.client.is_closed() is True
    assert adapter._client is None


async def test_resource_container_closes_ai_and_storage_resources() -> None:
    calls: list[str] = []

    class Closable:
        def __init__(self, name: str) -> None:
            self.name = name

        async def close(self) -> None:
            calls.append(self.name)

    container = resources.ResourceContainer(
        llm=Closable("llm"),  # type: ignore[arg-type]
        embedding=Closable("embedding"),  # type: ignore[arg-type]
        rerank=Closable("rerank"),  # type: ignore[arg-type]
        vector=Closable("vector"),  # type: ignore[arg-type]
        relational=Closable("relational"),  # type: ignore[arg-type]
        vlm=Closable("vlm"),  # type: ignore[arg-type]
    )

    await container.aclose()

    assert calls == ["vlm", "llm", "embedding", "rerank", "vector", "relational"]


# ── 消息类型放宽 ────────────────────────────────────────────────
def test_text_message_roundtrip_unchanged() -> None:
    """回归:传 str 的既有路径逐字节不变。"""
    msg = LLMMessage(role=LLMRole.USER, content="hello")
    assert msg.to_dict() == {"role": "user", "content": "hello"}


def test_message_accepts_multimodal_parts() -> None:
    parts = [
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA", "detail": "auto"}},
    ]
    assert LLMMessage(role=LLMRole.USER, content=parts).to_dict()["content"] == parts


# ── 日志防爆 ────────────────────────────────────────────────────
def test_preview_never_leaks_base64() -> None:
    blob = "A" * 5_000_000
    content = [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{blob}"}},
    ]
    out = _preview(content)
    assert "AAAA" not in out
    assert "<image" in out
    assert len(out) < 200


def test_preview_keeps_text_behaviour() -> None:
    assert _preview("short") == "short"
    assert _preview("B" * 50_000).endswith("...")


def test_preview_bounds_multimodal_output_and_handles_string_image_url() -> None:
    content = [{"type": "text", "text": "x" * 200} for _ in range(100)]
    content.append({"type": "image_url", "image_url": "data:image/png;base64,AAA"})
    out = _preview(content, limit=500)
    assert len(out) == 503
    assert out.endswith("...")


# ── 图片编码 ────────────────────────────────────────────────────
async def test_image_part_builds_data_uri(png: Path) -> None:
    part = await image_part_from_file(png)
    assert part["type"] == "image_url"
    assert part["image_url"]["url"].startswith("data:image/png;base64,")
    assert "detail" not in part["image_url"]


async def test_image_part_sends_explicit_detail(png: Path) -> None:
    part = await image_part_from_file(png, detail="high")
    assert part["image_url"]["detail"] == "high"


async def test_user_message_with_images_builds_text_then_images(png: Path) -> None:
    parts = [await image_part_from_file(png)]
    msg = user_message_with_images("describe", parts)
    assert msg.role is LLMRole.USER
    assert [p["type"] for p in msg.content] == ["text", "image_url"]


async def test_image_part_rejects_unsupported_suffix(tmp_path: Path) -> None:
    bad = tmp_path / "x.bin"
    bad.write_bytes(b"x")
    with pytest.raises(ConfigError, match="不支持的图片格式"):
        await image_part_from_file(bad)


async def test_image_part_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="不存在"):
        await image_part_from_file(tmp_path / "nope.png")


async def test_image_part_rejects_oversize(png: Path) -> None:
    with pytest.raises(ConfigError, match="超过上限"):
        await image_part_from_file(png, max_image_bytes=10)
