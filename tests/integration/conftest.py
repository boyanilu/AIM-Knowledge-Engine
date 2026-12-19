"""集成测试共享夹具 —— 真机端到端(读 .env,按后端可达性自动 skip)。

集成测试硬性只需可用的 LLM/Embedding API(标准命名 ``OPENAI_API_KEY`` / ``LLM_MODEL`` /
``EMBEDDING_MODEL`` …)。存储后端在 ``test_backends.py`` 里逐个尝试:能连上就测,连不上就 skip
(默认连接信息对齐仓库根 ``docker-compose.yml``,一般 ``make up`` 后无需额外配置)。

用法::

    cp .env.example .env      # 填 OPENAI_API_KEY / LLM_MODEL / EMBEDDING_MODEL (及 embedding 端点)
    make up                   # 起 mysql / es / pgvector / oceanbase(可选,只测可达的)
    make test-integration     # 自动读根目录 .env,跑全部可达后端的 ingest→extract→search
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def _load_dotenv() -> None:
    """把仓库根 / 包目录下的 .env 载入 os.environ(已存在的不覆盖),便于 make test-integration。"""
    here = Path(__file__).resolve()
    candidates = [here.parents[4] / ".env", here.parents[2] / ".env"]  # repo root, packages/sag
    for path in candidates:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            if key and key not in os.environ:
                os.environ[key] = value.strip().strip('"').strip("'")
        break


_load_dotenv()

_REQUIRED_ENV = ("OPENAI_API_KEY", "LLM_MODEL", "EMBEDDING_MODEL")


def pytest_collection_modifyitems(config, items) -> None:
    """Only live-model integration cases require external model credentials."""
    missing = [k for k in _REQUIRED_ENV if not os.getenv(k)]
    if not missing:
        return
    skip = pytest.mark.skip(reason=f"集成环境未配置,缺少: {', '.join(missing)}(见 .env.example)")
    for item in items:
        if "llm_config" in item.fixturenames or "embedding_config" in item.fixturenames:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def llm_config():
    from zleap.sag.config import LLMConfig

    return LLMConfig(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.getenv("OPENAI_BASE_URL"),
        model=os.environ["LLM_MODEL"],
    )


@pytest.fixture(scope="session")
def embedding_config():
    from zleap.sag.config import EmbeddingConfig

    return EmbeddingConfig(
        model=os.environ["EMBEDDING_MODEL"],
        base_url=os.getenv("EMBEDDING_BASE_URL"),
        api_key=os.getenv("EMBEDDING_API_KEY"),
    )
