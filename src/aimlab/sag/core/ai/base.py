"""
LLM客户端基类

定义LLM客户端的统一接口
"""

import asyncio
import random
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from aimlab.sag._safe_error import safe_error_type
from aimlab.sag.core.adapters.models import ModelReuseIdentity
from aimlab.sag.core.ai.models import LLMMessage, LLMResponse, ModelConfig
from aimlab.sag.core.ai.retry_policy import should_retry_ai_error
from aimlab.sag.core.ai.structured import get_formatter
from aimlab.sag.exceptions import LLMStructuredOutputError
from aimlab.sag.utils import get_logger

logger = get_logger("ai.llm")


class BaseLLMClient(ABC):
    """LLM客户端基类"""

    @property
    def supports_provider_response_schema(self) -> bool:
        """仅默认结构化实现自动支持；自定义实现可显式声明支持。"""
        return (
            getattr(self.chat_with_schema, "__func__", None) is BaseLLMClient.chat_with_schema
            and getattr(self.chat_with_schema_once, "__func__", None)
            is BaseLLMClient.chat_with_schema_once
        )

    def __init__(self, config: ModelConfig) -> None:
        """
        初始化LLM客户端

        Args:
            config: LLM配置
        """
        self.config = config
        logger.info(
            "初始化%s客户端",
            config.provider.value,
            extra={"model": config.model},
        )

    def reuse_identity(self) -> ModelReuseIdentity | None:
        """Custom client semantics are unknown unless the client opts in."""
        return None

    @abstractmethod
    async def chat(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """
        聊天补全

        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大输出token数
            **kwargs: 其他参数

        Returns:
            LLM响应

        Raises:
            LLMError: LLM调用失败
            LLMTimeoutError: 调用超时
        """
        ...

    @abstractmethod
    def chat_stream(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        include_reasoning: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[tuple[str, str | None]]:
        """
        流式聊天补全

        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大输出token数
            include_reasoning: 是否返回推理内容（reasoning_content）
            **kwargs: 其他参数

        Yields:
            元组 (content, reasoning) - content为内容片段，reasoning为推理片段（如果有）

        Raises:
            LLMError: LLM调用失败
            LLMTimeoutError: 调用超时
        """
        ...

    async def chat_with_schema(
        self,
        messages: list[LLMMessage],
        response_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        structured_output_mode: str | None = None,
        *,
        provider_response_schema: dict[str, Any] | None = None,
        validate_response_schema: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        结构化输出（JSON Schema）

        注意：不自动注入提示词，调用方需在 messages 中自行定义输出格式要求。
        本方法只负责：1. 调用 LLM  2. 解析 JSON  3. Schema 校验（如果提供）

        Args:
            messages: 消息列表（应包含 SYSTEM 定义的输出格式）
            response_schema: JSON Schema定义（用于校验，可选）
            provider_response_schema: 仅用于 provider 请求；未提供时复用 response_schema。
            validate_response_schema: False 时由调用方校验已解析的响应；仍向 provider 发送完整 Schema。
            temperature: 温度参数
            max_tokens: 最大输出token数
            **kwargs: 其他参数

        Returns:
            解析后的JSON对象

        Raises:
            LLMError: LLM调用失败或JSON格式无效
            ValidationError: 响应不符合Schema（仅当提供schema时）
        """
        import json

        api_kwargs = dict(kwargs)
        mode = structured_output_mode or self.config.structured_output_mode
        formatter = get_formatter(mode)
        formatter.validate_messages(messages)
        response_format = formatter.build(
            provider_response_schema if provider_response_schema is not None else response_schema
        )
        if response_format is not None:
            api_kwargs["response_format"] = response_format

        # 直接调用 LLM，不注入额外提示词
        from aimlab.sag.core.ai.usage import record_llm_usage

        try:
            response = await self.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **api_kwargs,
            )
        except BaseException:
            await record_llm_usage(None)
            raise
        await record_llm_usage(response)

        # 解析JSON响应
        try:
            import re

            # 提取JSON内容（可能被markdown代码块包裹）
            content = response.content.strip()

            # 使用正则表达式提取 ```json 或 ``` 代码块
            json_block_match = re.search(
                r"```(?:json)?\s*\n(.*?)\n```",
                content,
                re.DOTALL | re.IGNORECASE,
            )
            if json_block_match:
                content = json_block_match.group(1).strip()
                logger.debug("从 markdown 代码块中提取 JSON")
            else:
                logger.debug("直接解析 JSON（无代码块）")

            # 解析：先 json.loads，失败则用 json_repair 兜底（尾逗号、多余文字等）
            try:
                result = json.loads(content)
            except json.JSONDecodeError as parse_err:
                try:
                    import json_repair

                    result = json_repair.loads(content)
                    logger.info("LLM 返回的 JSON 经 json_repair 修复后解析成功")
                except Exception as repair_err:
                    raise parse_err from repair_err

            # 某些模型会返回“JSON字符串包裹JSON对象”，这里做一次解包。
            if isinstance(result, str):
                nested_content = result.strip()
                if nested_content.startswith(("{", "[")):
                    try:
                        result = json.loads(nested_content)
                    except json.JSONDecodeError:
                        try:
                            import json_repair

                            result = json_repair.loads(nested_content)
                            logger.info("LLM 返回了嵌套 JSON 字符串，已二次解析成功")
                        except Exception:
                            pass

            # 如果提供了schema，进行验证
            if response_schema and validate_response_schema:
                expected_type = response_schema.get("type")
                if expected_type == "object" and not isinstance(result, dict):
                    raise LLMStructuredOutputError(
                        code="schema_type",
                        expected="object",
                        actual=type(result).__name__,
                    )
                if expected_type == "array" and not isinstance(result, list):
                    raise LLMStructuredOutputError(
                        code="schema_type",
                        expected="array",
                        actual=type(result).__name__,
                    )

                # 尝试使用jsonschema进行严格验证
                try:
                    import jsonschema

                    jsonschema.validate(instance=result, schema=response_schema)
                    logger.debug("JSON schema validation passed")
                except ImportError:
                    # jsonschema未安装，使用简单验证（仅当根为 dict 时检查 required）
                    if isinstance(result, dict) and "properties" in response_schema:
                        required = response_schema.get("required", [])
                        for field in required:
                            if field not in result:
                                raise LLMStructuredOutputError(
                                    code="schema_required",
                                    path=f"$.{field}",
                                    expected="required",
                                    actual="missing",
                                ) from None
                    logger.debug("JSON simple validation passed")
                except Exception as e:
                    # jsonschema验证失败
                    if type(e).__name__ == "ValidationError":
                        logger.error(
                            "JSON schema validation failed",
                            extra={"error_type": safe_error_type(e)},
                        )
                        raise self._structured_validation_error(e) from e
                    raise
            else:
                # 没有schema，只验证JSON格式（已通过json.loads）
                logger.debug("JSON format validation passed (no schema provided)")

            return result

        except json.JSONDecodeError as e:
            logger.error("JSON解析失败", extra={"error_type": safe_error_type(e)})
            raise LLMStructuredOutputError(code="invalid_json") from e
        except LLMStructuredOutputError:
            raise
        except ValueError as e:
            logger.error("Schema验证失败", extra={"error_type": safe_error_type(e)})
            raise LLMStructuredOutputError(code="schema_validation") from e

    @staticmethod
    def _structured_validation_error(error: Any) -> LLMStructuredOutputError:
        """Keep only bounded schema diagnostics; never copy model text into errors."""
        path = "$"
        for part in getattr(error, "absolute_path", ()):
            path += f"[{part}]" if isinstance(part, int) else f".{part}"
        validator = str(getattr(error, "validator", None) or "validation")
        expected: object = None
        actual: object = None
        validator_value = getattr(error, "validator_value", None)
        instance = getattr(error, "instance", None)
        if validator in {"minimum", "maximum", "minItems", "maxItems", "minLength", "maxLength"}:
            if isinstance(validator_value, int | float) and not isinstance(validator_value, bool):
                expected = validator_value
            if isinstance(instance, int | float | bool) or instance is None:
                actual = instance
            elif validator in {"minItems", "maxItems", "minLength", "maxLength"}:
                try:
                    actual = len(instance)
                except TypeError:
                    actual = type(instance).__name__
        elif validator == "type":
            expected = validator_value if isinstance(validator_value, str) else None
            actual = type(instance).__name__
        elif validator == "required":
            expected = "required property"
        elif validator == "uniqueItems":
            expected = "unique items"
            actual = len(instance) if isinstance(instance, list) else type(instance).__name__
        return LLMStructuredOutputError(
            code=f"schema_{validator}",
            path=path,
            expected=expected,
            actual=actual,
        )

    async def chat_with_schema_once(
        self,
        messages: list[LLMMessage],
        response_schema: dict[str, Any] | None = None,
        structured_output_mode: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute one structured generation on this base client."""
        return await self.chat_with_schema(
            messages,
            response_schema=response_schema,
            structured_output_mode=structured_output_mode,
            **kwargs,
        )

    def _prepare_messages(
        self,
        messages: list[LLMMessage],
    ) -> list[dict[str, Any]]:
        """
        准备消息列表（转换为API格式）

        Args:
            messages: 消息列表

        Returns:
            API格式的消息列表
        """
        return [msg.to_dict() for msg in messages]

    async def close(self) -> None:
        """
        关闭客户端，释放资源

        子类如果有需要关闭的资源（如HTTP连接），应该重写此方法
        """
        return None


class LLMRetryClient(BaseLLMClient):
    """带重试机制的LLM客户端包装器"""

    @property
    def supports_provider_response_schema(self) -> bool:
        return (
            getattr(self.chat_with_schema, "__func__", None) is LLMRetryClient.chat_with_schema
            and getattr(self.chat_with_schema_once, "__func__", None)
            is LLMRetryClient.chat_with_schema_once
            and getattr(self.client, "supports_provider_response_schema", False) is True
        )

    def __init__(
        self,
        client: BaseLLMClient,
        max_retries: int | None = None,
        retry_delay: float = 4.0,
        backoff_factor: float = 2.0,
    ) -> None:
        """
        初始化重试客户端

        Args:
            client: 基础LLM客户端
            max_retries: 最大重试次数（None则使用client配置）
            retry_delay: 初始重试延迟（秒）
            backoff_factor: 退避因子
        """
        self.client = client
        self.config = client.config
        self.max_retries = client.config.max_retries if max_retries is None else max_retries
        self.retry_delay = retry_delay
        self.backoff_factor = backoff_factor

    def reuse_identity(self) -> ModelReuseIdentity | None:
        return self.client.reuse_identity()

    def _should_retry(self, error: Exception) -> bool:
        """只消费 provider 边界写入 ``SagError.retryable`` 的决策。"""

        return should_retry_ai_error(error)

    def _compute_delay(self, attempt: int) -> float:
        """
        计算指数退避延迟（含随机抖动）

        delay = retry_delay × backoff_factor^attempt × (0.5 ~ 1.0 jitter)

        示例 (retry_delay=4, backoff_factor=2):
          attempt 0: 4 × 1  × jitter = 2.0~4.0s
          attempt 1: 4 × 2  × jitter = 4.0~8.0s
          attempt 2: 4 × 4  × jitter = 8.0~16.0s
          attempt 3: 4 × 8  × jitter = 16.0~32.0s
          attempt 4: 4 × 16 × jitter = 32.0~64.0s
        """
        base_delay = self.retry_delay * (self.backoff_factor**attempt)
        jitter = 0.5 + random.random() * 0.5
        return base_delay * jitter

    async def chat(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """
        带重试的聊天补全

        实现指数退避重试策略（含随机抖动，避免多 worker 同时重试）

        Provider 边界先把异常归一化为 SagError；这里只读取其 retryable 合同。
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                return await self.client.chat(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
            except Exception as e:
                last_error = e

                # 判断是否应该重试
                if not self._should_retry(e):
                    logger.error(
                        "遇到不可重试错误",
                        extra={"error_type": safe_error_type(e)},
                    )
                    raise

                if attempt < self.max_retries:
                    delay = self._compute_delay(attempt)
                    logger.warning(
                        "LLM调用失败，%.1fs后重试 (尝试 %d/%d)",
                        delay,
                        attempt + 1,
                        self.max_retries,
                        extra={"error_type": safe_error_type(e)},
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        "LLM调用失败，已重试%d次",
                        self.max_retries,
                        extra={"error_type": safe_error_type(e)},
                    )

        from aimlab.sag.exceptions import LLMRetryExhaustedError

        assert last_error is not None
        raise LLMRetryExhaustedError(
            attempts=self.max_retries + 1,
            last_error_type=safe_error_type(last_error),
        ) from last_error

    async def chat_stream(
        self,
        messages: list[LLMMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        include_reasoning: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[tuple[str, str | None]]:
        """
        流式调用（不重试）

        流式调用失败时无法重试，直接抛出异常

        Yields:
            元组 (content, reasoning) - content为内容片段，reasoning为推理片段（如果有）
        """
        async for chunk in self.client.chat_stream(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            include_reasoning=include_reasoning,
            **kwargs,
        ):
            yield chunk

    async def chat_with_schema(
        self,
        messages: list[LLMMessage],
        response_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        structured_output_mode: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        带重试的结构化输出

        根据错误类型智能决定是否重试
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                return await self.client.chat_with_schema(
                    messages,
                    response_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    structured_output_mode=structured_output_mode,
                    **kwargs,
                )
            except Exception as e:
                last_error = e

                # 判断是否应该重试
                if not self._should_retry(e):
                    logger.error(
                        "遇到不可重试错误",
                        extra={"error_type": safe_error_type(e)},
                    )
                    raise

                if attempt < self.max_retries:
                    delay = self._compute_delay(attempt)
                    logger.warning(
                        "结构化输出调用失败，%.1fs后重试 (尝试 %d/%d)",
                        delay,
                        attempt + 1,
                        self.max_retries,
                        extra={"error_type": safe_error_type(e)},
                    )
                    await asyncio.sleep(delay)

        from aimlab.sag.exceptions import LLMRetryExhaustedError

        assert last_error is not None
        raise LLMRetryExhaustedError(
            attempts=self.max_retries + 1,
            last_error_type=safe_error_type(last_error),
        ) from last_error

    async def chat_with_schema_once(
        self,
        messages: list[LLMMessage],
        response_schema: dict[str, Any] | None = None,
        structured_output_mode: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Use transport-retrying ``chat`` but parse/validate one model response once."""
        return await BaseLLMClient.chat_with_schema(
            self,
            messages,
            response_schema=response_schema,
            structured_output_mode=structured_output_mode,
            **kwargs,
        )

    async def close(self) -> None:
        await self.client.close()
