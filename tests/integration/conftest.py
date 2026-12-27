"""仅连接真实模型的用例需要密钥。离线测试可设置 PYTHON_DOTENV_DISABLED=1。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def _load_dotenv() -> None:
    """只读取本仓库的配置，保留进程已有的环境变量。"""
    path = Path(__file__).resolve().parents[2] / ".env"
    if os.getenv("PYTHON_DOTENV_DISABLED") == "1" or not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip():
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

_REQUIRED_ENV = ("OPENAI_API_KEY", "LLM_MODEL", "EMBEDDING_MODEL")


def pytest_collection_modifyitems(config, items) -> None:
    """Only live-model integration cases require external model credentials."""
    missing = [k for k in _REQUIRED_ENV if not os.getenv(k)]
    if not missing:
        return
    skip = pytest.mark.skip(reason=f"集成环境未配置,缺少: {', '.join(missing)}")
    for item in items:
        if "llm_config" in item.fixturenames or "embedding_config" in item.fixturenames:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def openai_transport():
    """Observe the transport used by the installed SDK, even if both packages exist."""
    import httpx
    import openai

    # Older SDKs used httpx directly. OpenAI 3 switched to httpx2.
    client = getattr(openai, "DefaultAsyncHttpxClient", httpx.AsyncClient)
    if issubclass(client, httpx.AsyncClient):
        return httpx.AsyncHTTPTransport

    import httpx2

    assert issubclass(client, httpx2.AsyncClient), "Unknown OpenAI transport"
    return httpx2.AsyncHTTPTransport


@pytest.fixture(scope="session")
def llm_config():
    from aimlab.sag.config import LLMConfig

    return LLMConfig(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL"),
        model=os.environ["LLM_MODEL"],
    )


@pytest.fixture(scope="session")
def embedding_config():
    from aimlab.sag.config import EmbeddingConfig

    return EmbeddingConfig(
        model=os.environ["EMBEDDING_MODEL"],
        base_url=os.getenv("EMBEDDING_BASE_URL"),
        api_key=os.getenv("EMBEDDING_API_KEY"),
        schema_dimensions=os.getenv("EMBEDDING_SCHEMA_DIMENSIONS") or None,
        request_dimensions=os.getenv("EMBEDDING_REQUEST_DIMENSIONS") or None,
    )
