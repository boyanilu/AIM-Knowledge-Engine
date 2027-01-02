"""实例级资源容器(DI 单一事实来源)。

`ResourceContainer` 持有一个引擎所需的全部后端适配器(llm/embedding/rerank/
vector/relational),由 `EngineConfig` 经 registry 构建。业务组件只接收显式依赖，
不再通过进程全局或 ContextVar 解析资源。
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from aimlab.sag.core.adapters import registry
from aimlab.sag.exceptions import SagError

if TYPE_CHECKING:
    from aimlab.sag.core.adapters import (
        EmbeddingAdapter,
        LLMAdapter,
        RelationalStore,
        RerankAdapter,
        VectorStore,
    )
    from aimlab.sag.core.ai.jev import JevClient


# Only these adapters bind their physical lexical analyzer to a language.
LANGUAGE_AWARE_INDEXES = frozenset({"paradedb", "milvus", "infinity"})


async def close_model(adapter: Any) -> None:
    """Release a model adapter if it provides a sync or async close hook."""
    close = getattr(adapter, "close", None) or getattr(adapter, "aclose", None)
    if close is not None:
        result = close()
        if inspect.isawaitable(result):
            await result


@dataclass(frozen=True)
class StorageResources:
    """关系与向量资源的独立所有权边界。"""

    relational: RelationalStore
    vector: VectorStore

    async def aclose(self) -> None:
        """按向量、关系顺序关闭两类实例级资源。"""
        first_error: BaseException | None = None
        try:
            await self.vector.close()
        except BaseException as exc:  # noqa: BLE001 - 仍需关闭关系资源
            first_error = exc
        try:
            await self.relational.close()
        except BaseException as exc:  # noqa: BLE001 - 保留首个关闭错误
            first_error = first_error or exc
        if first_error is not None:
            raise SagError.wrap(first_error, operation="aclose")


@dataclass(frozen=True)
class ResourceContainer:
    """一个引擎/一次执行所需的全部后端适配器。"""

    llm: LLMAdapter
    embedding: EmbeddingAdapter
    rerank: RerankAdapter | None
    vector: VectorStore
    relational: RelationalStore
    vlm: LLMAdapter | None = None
    jev: JevClient | None = None
    prompts: Any = None

    async def aclose(self) -> None:
        """关闭当前实例拥有的 AI 客户端与存储资源。"""
        first_error: BaseException | None = None
        for adapter in (self.vlm, self.llm, self.embedding, self.rerank, self.jev):
            try:
                await close_model(adapter)
            except BaseException as exc:  # noqa: BLE001 - close all owned resources
                first_error = first_error or exc
        try:
            await self.storage.aclose()
        except BaseException as exc:  # noqa: BLE001 - close all owned resources
            first_error = first_error or exc
        if first_error is not None:
            raise first_error

    def require_vlm(self) -> LLMAdapter:
        """返回多模态适配器；未配置时明确报错，不回退到文本模型。"""
        if self.vlm is None:
            from aimlab.sag.exceptions import ConfigError

            raise ConfigError(
                "该功能需要多模态模型，但当前未配置 VLM。"
                "请设置 EngineConfig(vlm=VLMConfig(model=...)) 或环境变量 VLM_MODEL。"
            )
        return self.vlm

    @property
    def storage(self) -> StorageResources:
        """公开关系/向量资源分组；保留平铺属性供现有调用迁移。"""
        return StorageResources(relational=self.relational, vector=self.vector)


def _provider(config: Any, kind: str) -> str | None:
    """读取某存储类别的 provider 名(仅 relational/vector;AI 侧始终用默认适配器)。

    注:``config.llm.provider``(openai/litellm)是**客户端实现**的选择,由 factory 经
    ``LLM_PROVIDER`` 环境变量处理,不是适配器 provider——故此处不读取 AI 侧的 provider。
    """
    if kind not in ("relational", "vector"):
        return None
    if kind == "vector":
        section = getattr(config, "vector", None)
        provider = getattr(section, "provider", None)
        if provider == "elasticsearch":
            return "es"
        if provider:
            return str(provider)
    section = getattr(config, kind, None)
    return getattr(section, "provider", None)


def build_storage(
    config: Any, *, adapters: registry.AdapterRegistry | None = None
) -> StorageResources:
    """只构建关系/向量资源；适合宿主应用在组合根中复用。"""
    factories = adapters or registry
    storage_mode = getattr(config, "storage_mode", "normal")
    embedding = getattr(config, "embedding", None)
    dimensions = getattr(embedding, "schema_dimensions", None)
    vector_config = getattr(config, "vector", None)
    relational_config = getattr(config, "relational", None)
    vector_kwargs: dict[str, Any] = {
        "config": vector_config,
        "storage_mode": storage_mode,
        "embedding_dimensions": dimensions,
    }
    if getattr(vector_config, "provider", None) in LANGUAGE_AWARE_INDEXES:
        vector_kwargs["language"] = getattr(vector_config, "index_language", None) or getattr(
            config, "language", "en"
        )
    return StorageResources(
        vector=factories.create_vector_store(_provider(config, "vector"), **vector_kwargs),
        relational=factories.create_relational_store(
            _provider(config, "relational"), config=relational_config
        ),
    )


def _build_rerank(
    config: Any, prompts: Any, governor: Any, adapters: registry.AdapterRegistry | None
) -> Any:
    if getattr(config, "rerank", None) is None:
        return None
    from aimlab.sag.core.adapters.limited import LimitedRerankAdapter

    rerank = (adapters or registry).create_rerank(
        _provider(config, "rerank"), config=config.rerank, prompt_manager=prompts
    )
    return LimitedRerankAdapter(rerank, governor) if governor is not None else rerank


def build_container(
    config: Any, *, governor: Any = None, adapters: registry.AdapterRegistry | None = None
) -> ResourceContainer:
    """按完整配置构建实例级资源容器；构造阶段不建立网络连接。"""
    from aimlab.sag.core.ai.jev import JevClient

    factories = adapters or registry
    storage = build_storage(config, adapters=adapters)
    from aimlab.sag.core.prompt.manager import PromptManager

    prompt_manager = PromptManager(language=getattr(config, "language", "zh"))
    llm = factories.create_llm(_provider(config, "llm"), config=getattr(config, "llm", None))
    embedding_config = getattr(config, "embedding", None)
    embedding = factories.create_embedding(_provider(config, "embedding"), config=embedding_config)
    rerank = _build_rerank(config, prompt_manager, governor, adapters)
    vlm_config = getattr(config, "vlm", None)
    vlm = (
        factories.create_vlm(_provider(config, "vlm"), config=vlm_config)
        if vlm_config is not None
        else None
    )
    # Jev 打分客户端直接实例化(不经 adapter registry;批级并发上限是它唯一的限流)
    jev_config = getattr(config, "jev", None)
    jev = (
        JevClient(
            model=jev_config.model,
            endpoint=jev_config.endpoint,
            api_key=jev_config.api_key or "",
            max_content_len=jev_config.max_content_len,
            timeout=jev_config.timeout,
            max_retries=jev_config.max_retries,
        )
        if jev_config is not None
        else None
    )
    vector = storage.vector
    if governor is not None:
        from aimlab.sag.core.adapters.limited import (
            LimitedEmbeddingAdapter,
            LimitedLLMAdapter,
            LimitedVectorStore,
        )

        llm = LimitedLLMAdapter(llm, governor)
        if vlm is not None:
            vlm = LimitedLLMAdapter(vlm, governor)
        embedding = LimitedEmbeddingAdapter(
            embedding,
            governor,
            schema_dimensions=getattr(embedding_config, "schema_dimensions", None),
        )
        vector = LimitedVectorStore(vector, governor)
    return ResourceContainer(
        llm=llm,
        embedding=embedding,
        rerank=rerank,
        vector=vector,
        relational=storage.relational,
        vlm=vlm,
        jev=jev,
        prompts=prompt_manager,
    )
