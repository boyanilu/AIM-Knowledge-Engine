"""存储、数据库和通用 I/O 重试工具。

AI provider 的错误分类与重试由 ``aimlab.sag.core.ai`` 自己负责；这里不解析
OpenAI/LiteLLM 异常或 HTTP 状态码，避免两套 AI 重试语义再次耦合。
"""

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from typing import TypeVar

from sqlalchemy import exc as sa

from aimlab.sag.exceptions import InvalidInputError, RetryableError, StateError

ResultT = TypeVar("ResultT")


def is_retryable_db_error(error: Exception) -> bool:
    """Classify the driver error without matching SQL text or bound parameters."""
    if isinstance(error, (sa.IntegrityError, sa.ProgrammingError, sa.DataError)):
        return False
    if isinstance(error, (sa.TimeoutError, sa.DisconnectionError)):
        return True
    if isinstance(error, sa.DBAPIError):
        if error.connection_invalidated:
            return True
        cause = error.orig
        if cause is None:
            return False
        state = getattr(cause, "sqlstate", None) or getattr(cause, "pgcode", None)
        if isinstance(state, str):
            return state.startswith("08") or state in {"40001", "40P01", "55P03", "57P01", "57P03"}
        if isinstance(cause, (ConnectionError, TimeoutError, BlockingIOError)):
            return True
        if isinstance(error, sa.OperationalError):
            if cause.args and cause.args[0] in (1205, 1213, 2003, 2006, 2013):
                return True
            # Some drivers supply only the original server diagnostic.
            if (
                str(cause)
                .lower()
                .startswith(("deadlock", "lock wait timeout", "lost connection", "can't connect"))
            ):
                return True
            if isinstance(cause, OSError) and cause.errno is None:
                return "database lock" in str(cause).lower()
    else:
        cause = error
    if isinstance(cause, sqlite3.OperationalError):
        code = getattr(cause, "sqlite_errorcode", 0) & 0xFF
        return code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or str(cause).startswith(
            ("database is locked", "database table is locked", "database schema is locked")
        )
    return False


def is_retryable_network_error(error: Exception) -> bool:
    """
    判断网络错误是否可重试

    Args:
        error: 异常对象

    Returns:
        True 表示可重试，False 表示不可重试
    """
    error_str = str(error).lower()

    # 连接超时、读取超时可重试
    if "timeout" in error_str or "timed out" in error_str:
        return True

    # 连接被拒绝、连接重置可重试
    if "connection refused" in error_str or "connection reset" in error_str:
        return True

    # 临时性网络错误可重试
    if "temporary failure" in error_str or "network unreachable" in error_str:
        return True

    return False


def is_retryable_error(error: Exception) -> bool:
    """
    判断异常是否可重试（统一入口）

    Args:
        error: 异常对象

    Returns:
        True 表示可重试，False 表示不可重试
    """
    # 自定义可重试异常
    if isinstance(error, RetryableError):
        return True

    # 数据库错误
    if isinstance(error, (sa.SQLAlchemyError, sqlite3.Error)):
        return is_retryable_db_error(error)

    # 网络错误
    if is_retryable_network_error(error):
        return True

    return False


async def retry_async(
    func: Callable[[], Awaitable[ResultT]],
    max_retries: int = 3,
    base_delay: float = 0.1,
    max_delay: float = 10.0,
    exponential_base: float = 2.0,
    retryable_exceptions: tuple[type[Exception], ...] | None = None,
) -> ResultT:
    """
    异步重试装饰器

    Args:
        func: 异步函数
        max_retries: 最大重试次数
        base_delay: 基础延迟（秒）
        max_delay: 最大延迟（秒）
        exponential_base: 指数退避基数
        retryable_exceptions: 可重试的异常类型（如果为None，使用is_retryable_error判断）

    Returns:
        函数执行结果

    Raises:
        最后一次重试的异常
    """
    if max_retries < 0:
        raise InvalidInputError("max_retries 不能小于 0")

    for attempt in range(max_retries + 1):
        try:
            return await func()
        except Exception as e:
            # 判断是否可重试
            if retryable_exceptions:
                is_retryable = isinstance(e, retryable_exceptions)
            else:
                is_retryable = is_retryable_error(e)

            # 不可重试或已达最大重试次数
            if not is_retryable or attempt >= max_retries:
                raise

            # 计算延迟时间（指数退避）
            delay = min(base_delay * (exponential_base**attempt), max_delay)
            await asyncio.sleep(delay)

    raise StateError("重试循环异常退出")  # pragma: no cover
