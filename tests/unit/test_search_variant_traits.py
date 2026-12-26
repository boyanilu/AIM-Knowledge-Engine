"""变体构造函数契约。"""

from unittest.mock import MagicMock

from aimlab.sag.modules.search.atomic import AtomicSearchExecutor
from aimlab.sag.modules.search.base import BaseGraphSearchExecutor
from aimlab.sag.modules.search.production import ProductionSearchExecutor


def _make_executor(cls: type) -> BaseGraphSearchExecutor:
    """构造最小可用实例，不触碰任何真实存储或 AI 服务。"""
    kwargs: dict[str, object] = {
        "repositories": MagicMock(),
        "embedding": MagicMock(),
        "llm": MagicMock(),
        "prompts": MagicMock(),
    }
    if cls is not AtomicSearchExecutor:
        kwargs["rerank"] = MagicMock()
    return cls(**kwargs)  # type: ignore[arg-type]


def test_atomic_does_not_accept_rerank() -> None:
    """AtomicSearchExecutor 不接受 rerank 参数，rerank 属性应为 None。"""
    executor = _make_executor(AtomicSearchExecutor)
    assert executor.rerank is None


def test_production_accepts_rerank() -> None:
    """ProductionSearchExecutor 接受 rerank 参数并持有它。"""
    rerank = MagicMock()
    executor = ProductionSearchExecutor(
        repositories=MagicMock(),
        embedding=MagicMock(),
        llm=MagicMock(),
        rerank=rerank,
        prompts=MagicMock(),
    )
    assert executor.rerank is rerank
