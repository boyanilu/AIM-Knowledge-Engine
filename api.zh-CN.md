# aimlab-sag API 参考（中文版）

> 发行名 `aimlab-sag` · import `aimlab.sag` · 需要 Python ≥ 3.11 · MIT

这是 `aimlab-sag` 的完整接口参考（中文版，与 [`api.md`](api.md) 英文版内容一致）。
入门指南、配置概览与逐库部署见 [`README.md`](README.md)；可运行的端到端脚本见
[`examples/`](examples/)。

## 目录

1. [概览](#1-概览)
2. [快速开始](#2-快速开始)
3. [DataEngine 方法参考](#3-dataengine-方法参考)
4. [配置参考（aimlab.sag.config）](#4-配置参考aimlabsagconfig)
5. [存储组合入口（aimlab.sag.storage）](#5-存储组合入口aimlabsagstorage)
6. [五阶段选项（aimlab.sag.pipeline.options）](#6-五阶段选项aimlabsagpipelineoptions)
7. [契约与返回对象（aimlab.sag.pipeline.contracts）](#7-契约与返回对象aimlabsagpipelinecontracts)
8. [异常层次（aimlab.sag.exceptions）](#8-异常层次aimlabsagexceptions)
9. [外部组件模式（aimlab.sag.pipeline.ports）](#9-外部组件模式aimlabsagpipelineports)
10. [完整调用示例](#10-完整调用示例)

---

## 1. 概览

### 顶层导出

```python
from aimlab.sag import (
    DataEngine,
    EngineCapabilities,
    EngineConfig,
    EngineHealth,
    MaintenancePolicy,
    SagError,
    SchemaStatus,
    __version__,
)
```

| 符号 | 说明 |
| --- | --- |
| `DataEngine` | 引擎唯一入口（async context manager） |
| `EngineConfig` | 注入式总配置 |
| `SagError` | 所有引擎异常的基类，边界处统一捕获它 |
| `__version__` | 包版本号 |
| `EngineCapabilities` / `EngineHealth` / `SchemaStatus` | 机器可读的生产能力与就绪状态合同 |
| `MaintenancePolicy` / `MaintenanceResult` | 有界维护输入输出 |
| Observer 类型 | 低基数 operation/search 事件；遥测失败不改变业务结果 |

细节按需从子模块导入（保持顶层精简）：

| 模块 | 内容 |
| --- | --- |
| `aimlab.sag.config` | 全部配置子模型（`LLMConfig` / `EmbeddingConfig` / 存储配置等） |
| `aimlab.sag.operations` | 持久处理/删除请求、操作身份、状态、checkpoint 和结果 |
| `aimlab.sag.queries` | 稳定分页搜索请求和结果合同 |
| `aimlab.sag.records` | 可移植的 source/chunk/evidence/outline/graph 读取合同 |
| `aimlab.sag.maintenance` | 有界清理和保留合同 |
| `aimlab.sag.status` | capabilities、schema 状态和健康合同 |
| `aimlab.sag.observability` | Engine operation/search observer 事件 |
| `aimlab.sag.pipeline` | 显式五阶段流水线的选项、契约与 stage（`SearchRequest` / `ChunkSetRef` / `EventSetRef` / `ExtractionOptions` 等） |
| `aimlab.sag.guard` | 内容审核协议、归一化判定、策略、配置与 provider 注册表 |
| `aimlab.sag.storage` | 存储组合入口（`build_storage` / `StorageResources`）与向量适配器类型 |
| `aimlab.sag.exceptions` | 异常层级（均继承 `SagError`） |

### 五阶段流水线

引擎对外暴露五个独立的显式阶段，每阶段的输入输出都是强类型、可 JSON 序列化的合同对象，
**不依赖引擎内部“上一次运行”的状态**：

```
parse(source) → ParsedSource
chunk(parsed) → ChunkSet
index(chunks, descriptor) → ChunkSetRef
extract(target) → EventSetRef          # target: ChunkSetRef | PersistedChunkSelector
load_events(event_ref) → EventDetail[]
search(request) → SearchResult
```

`ingest()` 是 Parse → Chunk → Index 的便捷封装。直接搜索使用
`search(SearchRequest(...))`；持久分页使用 `search_page(SearchPageRequest(...))`。

生产写入使用独立的持久生命周期：

```text
process_source / delete_source / delete_data_source
    → fence + lease + checkpoint + generation 可见性
    → OperationResult + get_operation_status
```

### 版本约定

所有合同对象带有 `contract_version` 字段：

- `ContractModel` —— 版本 `"1.0"`（parse / chunk / index / extract 阶段）
- `SearchContractModel` —— 版本 `"2.0"`（search 阶段，第 5 阶段引入的破坏性契约）

---

## 2. 快速开始

零基础设施（SQLite + LanceDB，无需任何服务）：

```python
import asyncio
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import LLMConfig, EmbeddingConfig
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope


async def main():
    config = EngineConfig(
        storage_mode="normal",  # 必填：normal | lite
        llm=LLMConfig(api_key="sk-...", base_url="https://your-gateway/v1", model="qwen3.6-flash"),
        embedding=EmbeddingConfig(model="bge-large-en-v1.5"),
    )
    async with DataEngine(config) as engine:  # start() 自动建本地库表
        chunk_ref = await engine.ingest("your_document.md")
        event_ref = await engine.extract(chunk_ref)
        result = await engine.search(
            SearchRequest(
                query="Who founded Acme?",
                scope=SearchScope(data_source_ids=(event_ref.data_source_id,)),
                options=SearchOptions(strategy="full_expand", top_k=5, return_type="event"),
            )
        )
        for event in result.events:
            print(event.content[:200])


asyncio.run(main())
```

也可以用环境变量构造配置（见 [`EngineConfig.from_env`](#engineconfig)）。

---

## 3. DataEngine 方法参考

`DataEngine` 是引擎的唯一入口。**始终作为 async context manager 使用**：
`async with DataEngine(config) as engine` 进入时执行 `start()`，退出时执行 `aclose()`。

```python
class DataEngine:
    def __init__(
        self,
        config: EngineConfig,
        data_source_id: str | None = None,
        *,
        health_check: bool = True,
        _components: PipelineComponents | None = None,
    ) -> None
```

| 参数 | 说明 |
| --- | --- |
| `config` | 注入式总配置（必填） |
| `data_source_id` | 预绑定的数据源 ID；不传则由 `ingest()` 首次调用时惰性创建并绑定 |
| `health_check` | 启动时是否对关系库/向量库做连通性 ping（默认 `True`） |
| `_components` | 内部参数；外部组件模式请用 `from_components()` |

> 一个 `DataEngine` 实例 == 一个数据源。多实例可在同一进程共存，各自持有独立的关系/
> 向量资源；关闭一个不影响其他实例。

### 3.1 生命周期

#### `async start() -> None`

启动引擎：桥接配置到核心、预热 prompt、惰性构建存储资源与各 stage 适配器、自动初始化
本地（SQLite + LanceDB）schema。幂等，重复调用直接返回。

#### `async aclose() -> None`

释放本实例的关系库连接池与向量客户端。`async with` 退出时自动调用。

#### `async init_schema() -> None`

**生产后端（MySQL/PostgreSQL/OceanBase + ES/pgvector/OceanBase Vector）首次使用前必须
显式调用一次**（本地 SQLite 由 `start()` 自动完成）。只创建完全缺失的表，绝不改动或
迁移已存在的表。

首次建库时，通过 `EmbeddingConfig.schema_dimensions` 或 `EMBEDDING_SCHEMA_DIMENSIONS` 指定模型实际输出的向量维度，供引擎创建向量表。pgvector 对 2,000 维以内的 `vector` 列使用余弦 HNSW 索引，更高维度使用保留原精度的精确检索。示例见 [生产后端](examples/02_production_backends.py)。

```python
engine = DataEngine(config)
await engine.init_schema()  # 生产后端：start() 之前调一次
async with engine:
    ...
```

#### 属性

| 属性 | 类型 | 说明 |
| --- | --- | --- |
| `resources` | `ResourceContainer` | 当前实例的后端适配器容器（字段见 [§5.2](#52-resourcecontainer)） |
| `data_source_id` | `str \| None` | 本实例绑定的数据源 ID，未绑定前为 `None` |
| `storage_mode` | `str` | 本实例的 `normal` / `lite` schema 合同 |

### 3.2 五阶段方法

#### `async parse(source: SourceInput, options: ParseOptions | None = None, *, observer=None, cancellation=None) -> ParsedSource`

读取并归一化一个源，**不写任何存储**。`source` 为 `SourceInput` 联合类型下的任一变体：
`TextSource` / `FileSource` / `ArticleSource` / `ConversationSource` / `RecordingSource` /
`ExternalSource`（见 [契约与返回对象](#7-契约与返回对象aimlabsagpipelinecontracts)）。

核心安装支持 Markdown、HTML 和纯文本。安装 `aimlab-sag[tables]` 后，`.csv`、`.xlsx`
会自动通过 MarkItDown 归一化为 Markdown；`ParsedDocument.metadata` 记录
`original_format`、`normalized_format`、`converter` 和 `converter_version`。显式指定的
非内建 `ParseOptions.converter` 仍通过注入的 `SourceReaderRegistry` 解析。转换不访问存储，
也不要求提前执行 `engine.start()`。

#### `async chunk(parsed: ParsedSource, options: ChunkOptions | None = None, *, observer=None, cancellation=None) -> ChunkSet`

对显式的 `ParsedSource` 做确定性切块，纯内存、无存储 I/O。

在 `standard` / `overlap` 模式中，Markdown 表格会成为 `TABLE` Block，并生成一个可复用的
表头 Section 与逐行 Section。Assembler 保证表格不与正文或其他表格混合；超过 token 上限时
按完整行拆分并为每块重复表头，无法再拆的超长单行通过 `metadata["oversized_row"]` 标记。
`overlap` 不跨越表格边界；`heading_strict` 继续保持原来的标题块整体切分语义。

```python
from aimlab.sag.pipeline import ChunkOptions, TextSource, SourceDescriptor, SourceType

parsed = await engine.parse(
    TextSource(text="...", descriptor=SourceDescriptor(source_type=SourceType.TEXT))
)
chunks = await engine.chunk(parsed, ChunkOptions(strategy="heading_strict", max_tokens=800))
print(chunks.chunk_count)  # 0 个块，0 写入
```

#### `async chunk_text(text: str, descriptor: SourceDescriptor, options: ChunkOptions | None = None) -> ChunkSet`

Parse + Chunk 的便捷封装，直接对已有文本切块。

#### `async index(chunks: ChunkSet, descriptor: SourceDescriptor, options: IndexOptions | None = None, *, observer=None, cancellation=None) -> ChunkSetRef`

持久化源/块关系，然后独立 upsert 块向量。需要已 `start()`。

#### `async extract(target: ChunkSetRef | PersistedChunkSelector, options: ExtractionOptions | None = None, *, observer=None, cancellation=None) -> EventSetRef`

对**显式的**已持久化引用做 LLM 抽取 → 事件 + 实体。没有"最后一次 ingest"的隐式状态。
`target` 可以是 `ingest()` 的返回值，也可以是 `PersistedChunkSelector`（按 `source_ids` /
`chunk_ids` 选择已持久化块）。失败时抛出 `ExtractionBatchFailure`（见
[异常](#8-异常层次aimlabsagexceptions)）。

#### `async load_events(event_ref: EventSetRef) -> tuple[EventDetail, ...]`

把一个 `EventSetRef` 重载为可移植的 `EventDetail` 列表（纯 DTO，不暴露 ORM 状态）。
可用于跨进程把事件序列化保存后再次读取。

### 3.3 便捷方法

#### `async ingest(source: str | Path | SourceInput, *, descriptor=None, parse_options=None, chunk_options=None, index_options=None, max_tokens=None, chunk_mode=None, background=None) -> ChunkSetRef`

Parse → Chunk → Index 的便捷封装。返回值是 `ChunkSetRef`，**不会把结果保存在引擎
实例上**。

| 参数 | 说明 |
| --- | --- |
| `source` | 文件路径字符串 / `Path` / `SourceInput` 对象 |
| `descriptor` | 源描述符；未给 `data_source_id` 时自动创建并绑定 |
| `parse_options` | 解析选项 |
| `chunk_options` | 切块选项 |
| `index_options` | 索引选项 |
| `max_tokens` | 便捷设置切块 `max_tokens` |
| `chunk_mode` | 便捷设置切块 `strategy` |
| `background` | 背景上下文，写入源的 `metadata["background"]` |

```python
chunk_ref = await engine.ingest(
    "docs/report.md",
    chunk_options=ChunkOptions(strategy="heading_strict", max_tokens=800),
    background="Keep monetary values in original currency.",
)
print(chunk_ref.chunk_count, chunk_ref.data_source_id, chunk_ref.source_id)
```

### 3.4 搜索方法

#### `async search(request: SearchRequest, *, observer=None, cancellation=None) -> SearchResult`

只读搜索，作用域必须显式、非空。`SearchRequest` 由 `query` + `scope` + `options` 组成
（见 [SearchRequest / SearchScope / SearchHit / SearchResult](#searchrequest--searchscope--searchhit--searchresult)）。

```python
result = await engine.search(
    SearchRequest(
        query="Who led Acme's seed round?",
        scope=SearchScope(
            data_source_ids=(event_ref.data_source_id,),
            source_ids=(event_ref.source_id,),  # 可选
        ),
        options=SearchOptions(strategy="full_expand", top_k=5, return_type="event"),
    )
)
```

`SearchOptions.strategy` 必填；可用内置策略见
[BuiltinSearchStrategy](#builtinsearchstrategy--searchoptions)。不支持的策略或缺失能力
（如 `pruned_expand_*` 需要真实 BM25 后端）会显式报错，除非提供有效的 `fallback_strategy`。

### 3.5 生产持久生命周期

生产 Worker 必须使用下列持久 API，不能把五阶段方法当成跨进程事务：

| 方法 | 公开合同 | 保证 |
| --- | --- | --- |
| `process_source(request)` | `aimlab.sag.operations.ProcessSourceRequest` | fence、lease、checkpoint、generation 切换和精确重放 |
| `get_operation_status(operation_id)` | `OperationResult \| None` | 响应不确定后读取持久的执行中/终态结果 |
| `delete_source(request)` | `DeleteSourceRequest` | 先隐藏，再用同一 operation 可续跑地清理向量和关系 |
| `delete_data_source(request)` | `DeleteDataSourceRequest` | namespace 全量隐藏和可续跑删除，同时保留 fence 账本 |
| `search_page(query)` | `aimlab.sag.queries.SearchPageRequest` | 签名 cursor、完整请求绑定、TTL、稳定快照和 revision 失效 |
| `maintain(policy)` | `aimlab.sag.maintenance.MaintenancePolicy` | 一次有界、可重复的清理和保留任务 |

`OperationContext` 由调用方提供稳定的 operation/idempotency ID、规范请求摘要、namespace fence
scope/token、owner、lease 和可选 deadline。`process_source` 只接受带调用方 data-source/source ID 的
可重放内联内容。业务失败以终态 `OperationResult` 返回；只有 `retryable=True` 才能用完全相同的身份和
payload 重试。身份或内容变化会明确冲突，不会静默重做。

可移植读取 API 为 `source_state`、`read_chunk`、`read_evidence`、`read_outline` 和 `read_graph`，其 DTO
位于 `aimlab.sag.records`。`capabilities`、`schema_status` 和 `health(deep=True)` 提供不泄漏 provider
对象的机器可读状态。用户、权限、Job 和原文仍由宿主管理；SAG 只拥有派生状态和 operation 账本。

### 3.6 高级方法

#### `register_search_algorithm(spec: SearchExecutorSpec, *, profiles=(), replace=False) -> None`

注册一个完整的、带版本契约的搜索算法及其公开 profile。**必须在 `start()` 之前调用**；
启动后算法目录被冻结。缺失能力或 executor 时显式失败，除非请求声明了有效
`fallback_strategy`。

#### `async run(plan: PipelinePlan, *, observer=None, cancellation=None) -> PipelineRunResult`

按显式 `PipelinePlan` 执行流水线 runner（高级用法，阶段可组合/可观测）。

#### 类方法：`from_components(*, config: EngineConfig, components: PipelineComponents) -> DataEngine`

外部组件模式入口——由宿主提供 `IndexAdapter` / `ExtractAdapter` / `SearchAdapter` 等
实现（见 [外部组件模式](#9-外部组件模式aimlabsagpipelineports)）。需要
`components.validate_contract` 非空。

---

## 4. 配置参考（`aimlab.sag.config`）

所有配置子模型都是 pydantic `BaseModel`。`EngineConfig` 是唯一总配置；存储与 AI 配置
以其字段的形式注入。

### `EngineConfig`

```python
class EngineConfig(BaseModel):
    storage_mode: Literal["normal", "lite"]  # 必填
    relational: RelationalConfig | None = None
    vector: VectorConfig | None = None  # 见 VectorConfig
    data_dir: str = "./.zleap"
    llm: LLMConfig  # 必填
    embedding: EmbeddingConfig  # 必填
    rerank: RerankConfig | None = None
    jev: JevConfig | None = None  # 省略即关闭
    guard: GuardConfig | None = None  # 省略即关闭
    entity_types: list[EntityTypeConfig] | None = None
    entity_types_mode: Literal["append", "replace"] = "append"
    language: Literal["zh", "en"] = "en"
    benchmark: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
```

| 字段 | 说明 |
| --- | --- |
| `storage_mode` | 物理向量/索引 schema，**必填**：`normal`（完整生产向量索引）、`lite`（精简向量索引）。它与 `ExtractionOptions.contract` 相互独立，只选择 schema，不改写 `data_dir`。`lite` 还会约束检索行为，见 [BuiltinSearchStrategy](#builtinsearchstrategy--searchoptions) |
| `relational` | 关系库配置；留空默认本地 SQLite（`{data_dir}/sag.db`） |
| `vector` | 向量库配置（判别联合，见下）；留空默认 `data_dir/lancedb` |
| `data_dir` | 本地数据目录（SQLite + LanceDB 落盘位置），不随 `storage_mode` 变化 |
| `llm` / `embedding` | AI 配置，两者都必填；embedding 的 `api_key`/`base_url` 留空时自动回退复用 LLM 的 |
| `rerank` | 可选重排配置；`pruned_expand_rerank` 等 profile 需要 |
| `jev` | 可选 JEV 打分配置；`pruned_expand_jev` 需要。省略即关闭（此时 `ResourceContainer.jev` 为 `None`） |
| `guard` | 可选内容审核插件配置；省略时完全关闭，`GuardConfig()` 启用内置 ToolGood.Words provider |
| `entity_types` | 自定义实体类型，schema 初始化时幂等播种（只加新的）；可传字符串或 `EntityTypeConfig` |
| `entity_types_mode` | `append`（保留已有类型，只加新）/ `replace`（先清空全局类型再精确播种，用于复现基准） |

未知配置字段会被拒绝。请直接使用 `relational=RelationalConfig(...)` 和强类型
`vector=...` 联合配置。

#### `EngineConfig.from_env(cls, env_file: str | None = None) -> EngineConfig`

从进程环境变量（或 `.env` 文件）读取配置。**`SAG_` 前缀变量优先，无前缀变量回退**。

| 环境变量（`SAG_` 前缀 / 无前缀） | 用途 |
| --- | --- |
| `SAG_STORAGE_MODE` / `STORAGE_MODE` | **必填**，`normal` \| `lite` |
| `SAG_DATA_DIR` / `DATA_DIR` | 数据目录，默认 `./.zleap` |
| `SAG_RELATIONAL_PROVIDER` / `RELATIONAL_PROVIDER` | `sqlite`(默认) \| `mysql` \| `postgres` \| `oceanbase` |
| `SAG_RELATIONAL_HOST` / `DB_HOST`、`SAG_RELATIONAL_PORT` / `DB_PORT`、`SAG_RELATIONAL_USER` / `DB_USER`、`SAG_RELATIONAL_PASSWORD` / `DB_PASSWORD`、`SAG_RELATIONAL_DATABASE` / `DB_NAME` | 关系库连接 |
| `SAG_VECTOR_PROVIDER` / `VECTOR_PROVIDER` | `lancedb`(默认) \| `elasticsearch` \| `pgvector` \| `oceanbase` |
| `SAG_VECTOR_ES_HOSTS` / `ES_HOSTS` | ES 节点（逗号分隔） |
| `SAG_VECTOR_LANCEDB_PATH` / `LANCEDB_PATH` | LanceDB 目录 |
| `SAG_VECTOR_PG_HOST` / `PGVECTOR_HOST` 等 | pgvector 独立连接 |
| `SAG_VECTOR_OB_HOST` / `OCEANBASE_VECTOR_HOST` 等 | OceanBase Vector 连接 |
| `OPENAI_API_KEY`、`OPENAI_BASE_URL` | LLM 密钥/端点（embedding 留空时回退复用） |
| `LLM_MODEL`、`EMBEDDING_MODEL` | 模型名 |
| `EMBEDDING_SCHEMA_DIMENSIONS` | 向量表维度和响应校验维度 |
| `EMBEDDING_REQUEST_DIMENSIONS` | 可选，仅在模型支持指定输出维度时传入 |
| `LLM_STRUCTURED_OUTPUT_MODE` | LLM 结构化输出模式，`json_schema`(默认) \| `json_object` \| `prompt_only` |
| `EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL` | embedding 独立网关（可选） |

完整变量表见仓库根 [`.env.example`](../../.env.example)。

`EngineConfig.guard` **不从环境变量读取** —— 它承载 provider 实例或进程内注册名，只能显式
注入：`EngineConfig.from_env().model_copy(update={"guard": GuardConfig()})`。

```python
config = EngineConfig.from_env()  # 读进程环境
# 或
config = EngineConfig.from_env(env_file=".env")  # os.environ 优先于文件
```

> 注意：`from_env()` 与参数注入是**二选一**，不会叠加。普通 `EngineConfig(...)` 从不
> 读取环境变量。

### 内容审核插件（`aimlab.sag.guard`）

guard 默认关闭。显式启用包内 ToolGood.Words provider：

```python
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.guard import GuardConfig, GuardPolicy

config = EngineConfig(
    storage_mode="normal",
    llm=LLMConfig(api_key="...", model="..."),
    embedding=EmbeddingConfig(model="..."),
    guard=GuardConfig(
        # words_file=None 时使用包内 BannedWords.txt
        policy=GuardPolicy(
            on_review="pass",
            on_failure="fail_open",
            timeout_seconds=3.0,
        ),
    ),
)
```

`GuardConfig` 字段：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `True` | 引擎级开关 |
| `provider` | `"toolgood"` | 已注册 provider 名，或一个 `ContentGuard` 实例 |
| `words_file` | `None` | 自定义 ToolGood.Words 词库；省略时使用包内词库 |
| `policy` | `GuardPolicy()` | REVIEW、分数/类别、超时与失败策略 |
| `options` | `{}` | 透传给具名自定义 provider 工厂的私有参数 |

#### 两条接入路径：内置词库 / 外部 provider

| | 内置 ToolGood.Words | 外部 provider（云审核 / LLM / 自研） |
| --- | --- | --- |
| 适用 | 本地词库过滤就够用 | 需要三态、评分、类别，或远程服务 |
| 要写代码 | 不用，纯配置 | 实现一个 `ContentGuard` 类 |
| 接入方式 | `GuardConfig()` | 传实例 或 `guard.register()` 注册名字 |

```python
# 内置：零代码，只配词库和策略
guard = GuardConfig(
    words_file="banned.txt",  # 省略则用包内 BannedWords.txt
    policy=GuardPolicy(on_review="block"),
)


# 外部：实现协议，框架只认 GuardVerdict（详见下文 ContentGuard 示例）
class MyGuard:
    name = "my_guard"
    capabilities = frozenset({GuardCapability.BATCH, GuardCapability.SCORING})

    async def warmup(self) -> None: ...
    async def inspect(self, texts): ...  # 进 N 条出 N 条，一一对应


guard = GuardConfig(provider=MyGuard(endpoint="...", key="..."))
```

内置方案就是 `provider` 默认值 `"toolgood"` + `words_file`；外部方案写一个类即可，不用改 sag 代码。两条路共用同一套 `GuardPolicy` / `SearchOptions.guard`。

`GuardPolicy` 把归一化判定转换为是否过滤：

```python
class GuardPolicy(BaseModel):
    on_review: Literal["pass", "block"] = "pass"
    min_score: float | None = None
    block_categories: tuple[str, ...] = ()
    on_failure: Literal["fail_open", "fail_closed"] = "fail_open"
    timeout_seconds: float = 3.0
```

启用后，装饰器先在检索前检查 query，再批量检查 event/chunk 的 `title + content`，以及
graph 中 event 类型节点的文本。query 被拒绝时不执行召回，返回正常的空
`SearchResult`；命中的结果及其图和路径引用会被删除。`stats.guard` 包含
`query_blocked`、过滤的 `events`、过滤的 `chunks` 和 provider 批次 `errors` 计数。
单次请求可用 `SearchOptions(guard=False, ...)` 跳过；该开关只能关闭，不能在引擎级未
启用时打开 guard。

provider 边界是 `ContentGuard`：

```python
from collections.abc import Sequence
from aimlab.sag.guard import (
    GuardCapability,
    GuardLevel,
    GuardText,
    GuardVerdict,
)


class MyModerationGuard:
    name = "my_moderation"
    capabilities = frozenset(
        {
            GuardCapability.BATCH,
            GuardCapability.SCORING,
            GuardCapability.CATEGORIES,
            GuardCapability.TRISTATE,
        }
    )

    async def warmup(self) -> None: ...

    async def inspect(self, texts: Sequence[GuardText]) -> Sequence[GuardVerdict]:
        # 按原顺序为每个入参返回且只返回一个 verdict。
        ...
```

`GuardText.text` 可以是 `None`，provider 必须把它当空串。`inspect()` 必须按原顺序返回
与输入等长的 `GuardVerdict`；内容命中使用 `BLOCK`/`REVIEW` 表达，不能抛异常。异常只
表示 provider 故障，由 `on_failure` 处理。`score`、`categories`、`words`、`masked`
和 `raw` 均为可选归一化字段。搜索装饰器仍然整条删除被拒绝结果；`masked` 保留为
provider 输出，供调用方或其他组合方式使用。

推荐直接传 provider 实例：

```python
config = EngineConfig(
    ...,
    guard=GuardConfig(provider=MyModerationGuard()),
)
```

只有需要在宿主自己的配置层用字符串选择 provider 时才注册名字：

```python
from aimlab.sag import guard

guard.register("my_moderation", lambda cfg: MyModerationGuard(cfg.options))
config = EngineConfig(..., guard=GuardConfig(provider="my_moderation"))
```

注册必须早于 `DataEngine.start()`。外部 `PipelineComponents` 组合可调用
`aimlab.sag.guard.build()`；`DataEngine.from_components()` 不会自动包装宿主提供的搜索
adapter。

内置 ToolGood.Words provider 在 `DataEngine.start()` 期间加载词库。固定词库不按用户或
数据源隔离，匹配区分大小写，不做繁简、拼音或符号归一化，也不支持热更新；修改词库后
需要重启引擎。

#### 开关速查

| 需求 | 写法 |
| --- | --- |
| 不用 | `EngineConfig(...)` 不传 `guard` 字段 |
| 启用内置词库 | `EngineConfig(..., guard=GuardConfig())` |
| 自定义词库/策略 | `GuardConfig(words_file=..., policy=GuardPolicy(...))` |
| 自定义 provider | `GuardConfig(provider=MyGuard(...))` |
| 关闭已配置 | `config.model_copy(update={"guard": None})` |
| 单次请求跳过 | `SearchOptions(guard=False)`（只能关，不能开） |

guard 不从环境变量读取；要和 `from_env()` 一起用就注入：

```python
config = EngineConfig.from_env().model_copy(update={"guard": GuardConfig()})
# 部署环境切换"用/不用"，在宿主配置层判断：
config = EngineConfig.from_env().model_copy(update={"guard": guard})
```

### 关系库配置

```python
class RelationalConfig(BaseModel):
    provider: Literal["mysql", "postgres", "sqlite", "oceanbase"] = "mysql"
    host: str = "localhost"
    port: int = 3306  # postgres→5432, oceanbase→2881（未显式给时自动选默认）
    user: str = "sag2"
    password: str = "sag2"
    database: str = "sag2"
    path: str = ""  # sqlite 文件路径
    pool_size: int = 100
    max_overflow: int = 200
    pool_recycle: int = 3600
```

### 向量库配置（`VectorConfig` 判别联合）

`VectorConfig = LanceDBVectorConfig | ElasticsearchVectorConfig | PgVectorConfig | OceanBaseVectorConfig`
（按 `provider` 字段判别）。

```python
class LanceDBVectorConfig(BaseModel):
    provider: Literal["lancedb"] = "lancedb"
    path: str = ""  # 留空则由 data_dir 派生 {data_dir}/lancedb


class ElasticsearchVectorConfig(BaseModel):
    provider: Literal["elasticsearch"] = "elasticsearch"
    # hosts / username / password / timeout / max_connections / max_retries /
    # verify_certs / ca_certs / client_cert / client_key


class PgVectorConfig(BaseModel):
    provider: Literal["pgvector"] = "pgvector"
    connection: PostgresConnectionConfig


class OceanBaseVectorConfig(BaseModel):
    provider: Literal["oceanbase"] = "oceanbase"
    connection: OceanBaseConnectionConfig
```

连接子配置：

```python
class PostgresConnectionConfig(BaseModel):
    provider: Literal["postgres"] = "postgres"
    host: str = "localhost"
    port: int = 5432
    user: str
    password: str
    database: str
    pool_size: int = 5
    max_overflow: int = 5
    pool_recycle: int = 3600


class OceanBaseConnectionConfig(BaseModel):
    provider: Literal["oceanbase"] = "oceanbase"
    host: str = "localhost"
    port: int = 2881
    user: str
    password: str
    database: str
    pool_size: int = 5
    max_overflow: int = 5
    pool_recycle: int = 3600
```

### AI 配置

```python
class LLMConfig(BaseModel):
    api_key: str
    model: str
    provider: Literal["openai", "litellm"] = "openai"
    base_url: str | None = None
    temperature: float = 0.7
    max_tokens: int = 30_000
    timeout: int = 300
    max_retries: int = 5
    enable_think: bool = False
    structured_output_mode: str = (
        "json_schema"  # json_schema | json_object | prompt_only，或注册扩展名
    )


class VLMConfig(BaseModel):
    model: str
    api_key: str | None = None  # 留空回退 LLM 的 key
    base_url: str | None = None  # 留空回退 LLM 的 url
    temperature: float = 0.3
    max_tokens: int = 8_000
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    timeout: int = 600
    max_retries: int = 3
    detail: Literal["low", "high", "auto"] | None = None
    max_image_bytes: int = 10 * 1024 * 1024
    structured_output_mode: str = "json_schema"


class ImageProcessingConfig(BaseModel):
    max_concurrency: int = 4
    min_short_edge: int = 32


class EmbeddingConfig(BaseModel):
    model: str
    schema_dimensions: int | None = None  # 用于 schema 和返回维度校验
    request_dimensions: int | None = None  # 未传或 None 不发送 API dimensions
    max_tokens: int = 512
    api_key: str | None = None  # 留空回退 LLM 的 key
    base_url: str | None = None  # 留空回退 LLM 的 url
    timeout: int = 60
    max_retries: int = 3


class RerankConfig(BaseModel):
    model: str
    api_key: str | None = None
    base_url: str | None = None
    endpoint: str = "/rerank"


class JevConfig(BaseModel):
    model: str = "jev-latest"
    api_key: str | None = None
    endpoint: str  # 必填：完整服务 URL
    max_content_len: int = 2000
    timeout: float = 300.0
    max_retries: int = 1


class EntityTypeConfig(BaseModel):
    type: str  # 小写标识，如 "contract" / "invoice"
    name: str | None = None  # 显示名；缺省用 type 首字母大写
    description: str = ""
```

`LLMConfig.structured_output_mode` 决定 LLM 请求如何被约束输出结构化 JSON（**客户端构造时
快照**，不支持运行中热改）：

| 模式 | 发给服务端的 `response_format` | 典型场景 |
| --- | --- | --- |
| `json_schema`（默认） | `{"type":"json_schema","json_schema":{...schema...}}` | 支持 JSON Schema 模式的 OpenAI 兼容网关 |
| `json_object` | `{"type":"json_object"}` | DeepSeek 等 API；不发 schema，靠 prompt 约束 JSON 形状 |
| `prompt_only` | 不发（仅提示词约束） | 不支持 `response_format` 的供应商——退路 |

本地解析（`json_repair`）+ jsonschema 校验**无论何种模式都照常执行**；未知模式
fail loud 而不是静默降级。按次覆盖：**搜索**可用 `SearchOptions.structured_output_mode`
（见 §6），**提取**始终用引擎默认（example CLI 对两者都暴露 `--structured-output`）。

`JevConfig.endpoint` **必填，且是完整服务 URL**——客户端原样 POST 到它、从不追加路径，
所以同一个客户端既能打官方 TypeSafe 服务，也能打任何代理它的网关。两者只有 URL 和 key
不同，协议完全一样（`noul_single`，`Authorization: Bearer <key>`，请求体
`{model, state, questions}`）：

| | URL |
| --- | --- |
| 官方 TypeSafe | `https://api.typesafe.ai/v1/systemone` |
| 代理它的网关 | 形如 `https://<网关主机>/<前缀>/v1/systemone` |

**没有默认端点**：不配 `JEV_ENDPOINT` 时 `EngineConfig.jev` 保持 `None`，该策略直接不可用，
而不是悄悄指向某个地方。这是刻意的——每次请求都会把候选标题与正文（截断到
`max_content_len` 个字符）发给所配置的主机，所以对端必须是显式选择。注意环境变量名是
`JEV_ENDPOINT` / `JEV_API_KEY` / `JEV_MODEL`，不是上游库的 `TYPESAFE_ENDPOINT` /
`TYPESAFE_API_KEY`。

`timeout` 约束的是**单次 HTTP 请求**，不是整次排序；`max_retries` 只对传输层错误与
429/5xx 生效。要给整次排序封顶，用 `RankingOptions.timeout_seconds`（`pruned_expand_jev`
profile 默认 `30.0`）。
该 profile 默认 `ranking.on_timeout="error"`：整次排序超时，或单次 HTTP 超时且重试耗尽时，
均向调用方抛出异常。

配置 `EngineConfig.vlm`（或环境变量 `VLM_MODEL`）后，本地 Markdown 图片 enrichment
自动启用；未配置时图片 block 不做语义增强。第一版只读取本地图片路径，不下载 URL 图片。
`detail` 默认不随请求发送，只有用户显式配置时才携带，以兼容不实现该扩展参数的服务。

---

## 5. 存储组合入口（`aimlab.sag.storage`）

宿主应用可以在自己的组合根中**构建一次** `StorageResources`，显式管理关系库与向量库的
生命周期（相同连接参数只代表物理单库，两侧 runtime/连接池仍独立）。

```python
from aimlab.sag import EngineConfig
from aimlab.sag.storage import build_storage, StorageResources

config = EngineConfig(storage_mode="normal", llm=..., embedding=...)
resources: StorageResources = build_storage(config)  # 从 config 读取 relational/vector
await resources.aclose()  # 先关向量，再关关系
```

### 5.1 `StorageResources`

`build_storage()` 返回的 frozen dataclass，独立持有关系与向量资源：

| 成员 | 类型 | 说明 |
| --- | --- | --- |
| `relational` | `RelationalStore` | 关系库适配器 |
| `vector` | `VectorStore` | 向量库适配器 |
| `aclose()` | `async` | 先关向量，再关关系资源 |

### 5.2 `ResourceContainer`

`DataEngine.resources` 的返回类型——一个引擎所需的全部后端适配器容器：

| 成员 | 类型 | 说明 |
| --- | --- | --- |
| `llm` | `LLMAdapter` | LLM 适配器 |
| `embedding` | `EmbeddingAdapter` | Embedding 适配器 |
| `rerank` | `RerankAdapter` | Rerank 适配器 |
| `jev` | `JevClient \| None` | JEV 打分客户端；`EngineConfig.jev` 省略时为 `None` |
| `vector` | `VectorStore` | 向量库适配器 |
| `relational` | `RelationalStore` | 关系库适配器 |
| `storage` | `StorageResources` | property，组合 `relational` + `vector` |
| `aclose()` | `async` | 关闭存储资源 |

### 5.3 存储适配器接口（Protocol）

适配器是 `typing.Protocol`（定义于 `aimlab.sag.core.adapters`）；后端只要方法面匹配即
满足。

`VectorStore`：

| 成员 | 说明 |
| --- | --- |
| `provider`, `capabilities` | 后端标识与声明的能力 |
| `async upsert(collection, records) -> BulkResult` | 幂等写入（`ON CONFLICT` / `ON DUPLICATE KEY`） |
| `async get_many(collection, ids) -> list[VectorRecord]` | 按 id 读取记录 |
| `async query(collection, request: VectorQuery) -> list[VectorHit]` | 向量 / 词法 / 过滤查询 |
| `async delete(collection, ids) -> BulkResult` | 删除记录 |
| `schema_object_names()` / `validate_schema_object(name, dims)` / `create_schema_object(name, dims)` | schema 管理 |
| `async optimize() -> bool` | 写入后压实 + 建索引 |
| `async ping(timeout)` / `async close()` | 连通性检查 / 释放客户端 |

`RelationalStore`：

| 成员 | 说明 |
| --- | --- |
| `provider`, `capabilities` | 后端标识与声明的能力 |
| `session()` / `session_factory()` / `engine()` | session / `async_sessionmaker` / SQLAlchemy engine |
| `async ping(timeout)` / `async close()` | 连通性检查 / 释放连接池 |

### 5.4 `Capability` 能力标志

后端声明支持的能力；引擎在启动时校验"策略 × 后端"兼容性。

| 标志 | 含义 |
| --- | --- |
| `VECTOR_KNN` | 向量近邻检索 |
| `FILTERED_KNN` | 带过滤条件的向量检索 |
| `LEXICAL_SEARCH` | 词法 / BM25 检索 |
| `GRAPH_RELATION_LOOKUP` | Event/Entity 双向关系查询 |
| `RERANK` | 模型重排 |
| `JEV` | 外部 LLM-as-scorer 候选打分 |
| `LLM_STRUCTURED_OUTPUT` | 结构化 LLM 输出 |
| `SCOPE_RESOLUTION` | 宿主业务范围解析 |
| `UPSERT` | 幂等写入 |

### 5.5 向量值对象

provider 无关的向量读写记录，供自研向量后端实现：

| 类型 | 字段 |
| --- | --- |
| `VectorRecord` | `id`, `payload: dict`, `vectors: dict[str, list[float]]` |
| `VectorQuery` | `vector`, `vector_field`, `text`, `text_fields`, `filters: Filter`, `limit`, `include_vectors`, `sort`, `distinct_field` |
| `VectorHit` | `id`, `score`, `payload`, `vectors` |
| `Filter` | `operator`（`eq`/`in`/`range`/`exists`/`and`/`or`/`not`）、`field`、`value`、`exact`、`children`；构造方法 `eq`/`one_of`/`range`/`exists`/`all`/`any`/`negate` |
| `BulkResult` | `succeeded_ids`, `failed_items: tuple[FailedItem, ...]`；`success_count`/`failure_count` |
| `FailedItem` | `id`, `error` |

---

## 6. 五阶段选项（`aimlab.sag.pipeline.options`）

所有选项都是不可变 pydantic 模型（`frozen=True, extra="forbid"`）。以下只列字段；
默认值与取值范围均标注。

### `ParseOptions`

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `encoding` | `"utf-8"` | 文本编码 |
| `format_hint` | `None` | 格式提示（交给 reader/converter） |
| `max_chars` | `None` | 最大读取字符数 |
| `converter` | `None` | 转换器名称；CSV/XLSX 默认使用内建 `markitdown`，其他名称由宿主 registry 解析 |
| `reader` | `None` | 源读取器 |
| `preserve_raw` | `True` | 是否保留原始内容 |
| `error_policy` | `"raise"` | `"raise"` \| `"truncate"` |

### `ChunkOptions`

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `strategy` | `"standard"` | `"standard"` \| `"heading_strict"` \| `"overlap"` \| `"time_window"` \| `"token_window"`。`heading_strict`：每个非空标题块一个 chunk，块内不再切分 |
| `max_tokens` | `800` | 单块最大 token（32–100_000） |
| `overlap_tokens` | `0` | overlap 策略的块间重叠 token（必须小于 `max_tokens`） |
| `min_content_length` | `0` | 最小内容长度 |
| `time_window_seconds` | `300` | `time_window` 策略的时间窗（秒） |
| `empty_policy` | `ERROR` | `EmptyPolicy.ERROR` \| `EmptyPolicy.RETURN_EMPTY` |

### `IndexOptions`

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `replace_policy` | `REUSE_IF_SAME` | `ReplacePolicy.CREATE_ONLY` \| `REUSE_IF_SAME` \| `REPLACE_CURRENT` |
| `vector_policy` | `ENABLED` | `VectorPolicy.ENABLED` \| `DISABLED` |
| `embedding_batch_size` | `10` | embedding 批大小 |
| `vector_batch_size` | `50` | 向量写入批大小 |
| `refresh` | `False` | 写入后是否 refresh |

### `ExtractionOptions` 及其子选项

```python
class ExtractionOptions(BaseModel):
    strategy: Literal["sag_extract"] = "sag_extract"  # 唯一公开抽取策略
    source_type: Literal["text", "article", "chat", "recording"] | None = None
    custom_prompt: str | None = None  # 附加抽取指令
    background: str | None = None  # 背景上下文
    guidance_rules: tuple[str, ...] = ()  # 指导规则
    verbatim_prompt: bool = False  # 逐字复刻：system prompt 仅用 custom_prompt
    contract: Literal["minimal", "rich"] = "rich"  # LLM 输出合同，不是 storage_mode
    custom_examples: tuple[tuple[str, str], ...] = ()  # few-shot 示例
    limits: ExtractionLimits = ExtractionLimits()
    max_retries: int = 5  # 每个 chunk 最多验证-修复代数
    timezone: str = "Asia/Shanghai"
    enable_article_summary: bool = False  # 需 aimlab-sag[summary]，仅 text/article
    enable_parent_summary: bool = False
    parent_summary_token_budget: int = 18_000
    related_events: RelatedEventContextOptions = RelatedEventContextOptions()
    execution: ExtractionExecutionOptions = ExtractionExecutionOptions()
```

`ExtractionLimits`：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `max_events_per_chunk` | `20` | 每块最大事件数（1–200） |
| `min_entities_per_event` | `1` | 每事件最少实体（0–100） |
| `max_entities_per_event` | `20` | 每事件最多实体（1–100） |

`ExtractionExecutionOptions`：`max_concurrency`（5）、`embedding_batch_size`（10）、
`vector_batch_size`（50）、`write_event_entity_vectors`（`True`，`full_expand` 系策略
不读该向量，可关闭提速）。

`RelatedEventContextOptions`：`enabled`（`True`）、`top_k`（3）、`threshold`（0.7）。

> 原子提交：内置抽取适配器按 source 原子提交——任一 chunk 耗尽重试、或启用的父级
> 摘要失败，则不写任何新事件/向量，之前的 source 快照保持有效。失败详情见
> `ExtractionBatchFailure.failures`。

**结构化输出模式。** 提取**没有按次覆盖**——每个 chunk 的 LLM 调用都用引擎级
`LLMConfig.structured_output_mode`（env `LLM_STRUCTURED_OUTPUT_MODE`，默认 `json_schema`）。example
CLI 通过 `--structured-output {json_schema,json_object,prompt_only}` 覆盖。

### 搜索选项族

```python
class SearchOptions(BaseModel):
    strategy: str  # 必填，见 BuiltinSearchStrategy
    fallback_strategy: str | None = None  # 能力缺失时的回退策略（≠strategy）
    top_k: int = 10  # 1–1000
    return_type: Literal["event", "chunk"] = "event"
    guard: bool = True  # False 时本次请求跳过
    structured_output_mode: str | None = None  # 本次请求的结构化输出模式覆盖
    query: QueryProcessingOptions = QueryProcessingOptions()
    recall: RecallOptions = RecallOptions()
    graph: GraphSearchOptions = GraphSearchOptions()
    ranking: RankingOptions = RankingOptions()
    selection: SelectionOptions = SelectionOptions()
    output: SearchOutputOptions = SearchOutputOptions()
```

`structured_output_mode` 覆盖引擎级 `LLMConfig.structured_output_mode`，作用于本次请求的
LLM 调用（查询改写、实体抽取、LLM 精排）。`None`（默认）回落引擎配置；其他取值必须是
已注册模式（`json_schema`、`json_object`、`prompt_only`），非法值在构造时直接报错。

#### `BuiltinSearchStrategy`

| 值 | 说明 |
| --- | --- |
| `vector` | 纯向量检索，无图展开，向量得分排序 |
| `atomic` | 一跳图，向量粗排 + LLM 选择 |
| `full_expand` | 一跳图，benchmark 粗排 + LLM 选择（基准默认） |
| `pruned_expand_llm` | 默认 LLM 查询实体抽取，图展开（`max_hops=1`），100 条候选 + LLM 排序 |
| `pruned_expand_rerank` | 与 `pruned_expand_llm` 同一条流水线，排序换成 rerank 模型；需要 Rerank |
| `pruned_expand_rff` | 低延迟路径：默认关闭查询实体抽取，召回阶段即用 RRF 融合，图展开（`max_hops=1`），20 条候选 + RRF 排序；需要真实 BM25 后端，LLM 选择不可开启 |
| `pruned_expand_jev` | 图流水线与 `pruned_expand_rff` 相同（关闭实体抽取、`graph.event_threshold=0.65`），排序换成外部 JEV 打分服务（`ranking.method="jev"`），候选数 100 而非 20；需要 JEV。默认超时报错（`ranking.on_timeout="error"`），LLM 选择不可开启 |

表列的是各 profile 的**默认值**。除 `vector`（policy 锁定
`allowed_entity_extraction={"disabled"}`）外，请求均可通过
`query=QueryProcessingOptions(entity_extraction=...)` 覆盖。

实体召回二选一，判据是运行时手上有无实体，与策略名无关：未启用 LLM 抽取（`"disabled"` /
`"lexical"`）或抽取结果为空，走整条 query 的 BM25；抽到实体，走实体名向量召回。

`pruned_expand_llm` 与 `pruned_expand_rerank` 只差 `ranking.method`（及其附属参数），
查询处理、召回、图展开、选择的配置完全相同。`pruned_expand_rff` **不是**第三种排序方法：
它同时关闭 LLM 查询实体抽取（`query.entity_extraction="disabled"`）、在召回阶段就用 RRF
融合通道（`recall.merge="rrf"`）、展开时剪枝更狠（`graph.event_threshold=0.65`，另两个是
`0.4`）、排序候选上限 20 而非 100，并禁止 LLM 选择。

BM25 的要求比能力声明看起来更微妙。只有 `pruned_expand_rff` 声明了
`Capability.LEXICAL_SEARCH`，因为它关闭了实体抽取，实体召回必然走 BM25 分支。
`pruned_expand_llm` 与 `pruned_expand_rerank` 通常走实体名向量召回，但只要 LLM 实体抽取
返回空，就会回落到同一个 BM25 分支——所以在没有 lexical 能力的后端（pgvector）上它们
一般可用，却可能在该回落路径上运行时报错。能力预检读的是 profile 声明，无法提前拦住。

**`storage_mode="lite"` 会改写上述行为。** lite 不写 `entity.vector`
（`ExtractionWritePlan.write_entity_vectors=False`，实体行照常入库，只是没有 embedding），
实体名向量召回无从可查。每次 `search()` 编排层都会改写计划：若实体召回开启且
`query.entity_extraction` 不是 `"disabled"`，则强制改为 `"disabled"`，记
`fallback_reason=entity_vector_recall_unavailable_in_storage_mode` 并打 warning
（`recall.entity.top_k` 保持不变）。lite 下的后果：

- `pruned_expand_llm` / `pruned_expand_rerank` 不再执行 LLM 查询实体抽取，无论 profile 怎么写。
  省掉一次 LLM 调用，但实体召回的语义从"向量匹配抽出的实体名"变为"整条 query 打 BM25"。
- 因此这两个策略**每次请求**都会走 BM25 分支，而不只是在抽取返空的回落路径上。在没有
  lexical 能力的后端（pgvector）上会稳定失败，而非偶发。
- `vector` 策略不可用：lite 不写 chunk embedding，该策略会被拒绝
  （`search_strategy_unavailable_in_storage_mode`），除非请求声明了有效的 `fallback_strategy`。

多跳展开通过同策略上的 `graph=GraphSearchOptions(max_hops=2)` 调整，没有单独的
multi-hop 策略名。

```python
class BuiltinSearchStrategy(StrEnum):
    VECTOR = "vector"
    ATOMIC = "atomic"
    FULL_EXPAND = "full_expand"
    PRUNED_EXPAND_LLM = "pruned_expand_llm"
    PRUNED_EXPAND_RERANK = "pruned_expand_rerank"
    PRUNED_EXPAND_RFF = "pruned_expand_rff"
    PRUNED_EXPAND_JEV = "pruned_expand_jev"
```

#### `QueryProcessingOptions`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `rewrite` | `bool \| None` | 是否重写查询 |
| `entity_extraction` | `"disabled" \| "rewrite" \| "llm" \| "lexical" \| None` | 查询实体抽取方式 |
| `normalization` | `bool \| None` | 是否归一化 |
| `max_rewrites` | `int \| None` | 最大重写次数（0–2） |

#### 召回选项

```python
class EntityRecallOptions(BaseModel):
    enabled: bool | None = None
    top_k: int | None = None  # 1–1000
    vector_threshold: float | None = None  # 0–1
    max_events_per_entity: int | None = None


class EventRecallOptions(BaseModel):
    vector_top_k: int | None = None  # 1–2000
    vector_threshold: float | None = None
    lexical_top_k: int | None = None  # 1–2000


class RecallOptions(BaseModel):
    entity: EntityRecallOptions = EntityRecallOptions()
    event: EventRecallOptions = EventRecallOptions()
    merge: Literal["union", "weighted", "rrf"] | None = None
    candidate_pool_size: int | None = None  # 0/None 或 200–2000，见下
```

#### 候选池（`recall.candidate_pool_size`）

开池时，召回阶段先做一次 `query→event` 向量检索（k = 池大小）建内存候选池，随后的
`entity→event` 与 `key→event` 都改读内存反向索引，不再回向量库（事件行自带 `entity_ids`
用于拼反向索引）。三个 `pruned_expand_*` profile 默认都是 `500`；`vector` / `atomic` /
`full_expand` 不开池。

| 取值 | 行为 |
| --- | --- |
| `None`（默认，继承 profile） | 生产策略取 profile 的 `500`；其余策略不开池 |
| `0` | 显式关池，回落 `VectorCandidateSource`——每次 entity/key→event 都真查向量库，行为与池化前一致 |
| `200`–`2000` | 开池，池大小即该值 |

几条容易踩的约束：

- **取值不连续。** 只接受 `0`/`None` 或 `200..2000`；`candidate_pool_size=150` 会被 pydantic
  直接拒掉（`candidate_pool_size 必须为 0/None 或 200..2000`）。
- **`ranking.candidate_limit` 不得超过 `candidate_pool_size`**，否则规划期抛 `SearchPlanError`
  （`code="invalid_search_plan"`）。这是调大候选数时最常见的失败：`candidate_limit` 自身上限
  是 5000，但生产 profile 的池只有 500，所以想把 `candidate_limit` 调到 500 以上必须同时调大
  `candidate_pool_size`。
- **`vector` / `atomic` / `full_expand` 不接受该字段。** 这三个 profile 声明
  `allow_candidate_pool=False`，传非零值会被判为不支持项报错（`full_expand` 复用 `atomic`
  的 policy）。

#### `GraphSearchOptions`

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | `None` | 是否图展开；`False` 时 `max_hops` 只能 0/省略 |
| `max_hops` | `None` | 最大跳数（0–10） |
| `entities_per_hop` | `None` | 每跳实体数（1–1000） |
| `events_per_hop` | `None` | 每跳事件数（1–5000） |
| `event_threshold` | `None` | 事件相关阈值（0–1） |
| `relation_threshold` | `None` | 关系阈值（0–1） |
| `seed_event_limit` | `None` | 种子事件上限（0–1000） |

#### `RankingOptions`

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `method` | `None` | `"vector"` \| `"weighted"` \| `"rrf"` \| `"rerank"` \| `"llm"` \| `"jev"` |
| `candidate_limit` | `None` | 候选上限（1–5000） |
| `score_threshold` | `None` | 分数阈值（0–1） |
| `rrf_k` | `None` | RRF 常数（1–10_000） |
| `rerank_top_n` | `None` | 重排前 N（1–1000） |
| `rerank_threshold` | `None` | 重排阈值（0–1） |
| `llm_prompt_name` | `None` | `"llm_rank_events"` \| `"select_useful_relations_local"` |
| `llm_include_content` | `None` | LLM 排序是否携带内容 |
| `llm_max_content_chars` | `None` | 携带内容最大字符数（0–50_000） |
| `timeout_seconds` | `None` | 超时（0.1–120） |
| `on_timeout` | `None` | `"error"` \| `"fallback_to_score"` |

#### `SelectionOptions`

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | `None` | 是否启用 LLM 选择 |
| `max_candidates` | `None` | 候选上限（1–200） |
| `custom_prompt` | `None` | 自定义选择指令（`enabled=False` 时不可提供） |
| `include_selection_rationale` | `None` | 是否返回选择理由 |
| `max_rationale_chars` | `300` | 理由最大字符数（0–2000） |

#### `SearchOutputOptions`

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `return_graph` | `False` | 是否在结果中返回计算出的图 |
| `return_paths` | `False` | 是否返回路径（要求 `return_graph=True`） |
| `include_stage_stats` | `False` | 是否包含各阶段统计 |
| `max_paths_per_event` | `20` | 每事件最大路径数（1–200） |
| `include_chunk` | `False` | `return_type="event"` 时，每个 event 附带来源 chunk 详情（`SearchHit.chunk`）。交叉校验：仅 event 路由生效 |
| `include_event` | `False` | `return_type="chunk"` 时，每个 chunk 附带关联 event 详情（`SearchHit.event`）。交叉校验：仅 chunk 路由生效 |

只有 production 系策略（`full_expand` / `pruned_expand_*`）产出完整图谱/路径字段。
对 `vector` / `atomic` 请求这些输出选项不会报错：选项从计划中剥离并记一条
WARNING 日志，对应字段保持规范零值形态（`graph=None`、关联 tuple 为空）。
`return_type` / `ranking.method` / `graph.enabled` 等非输出类选项不支持时仍显式报错。

---

## 7. 契约与返回对象（`aimlab.sag.pipeline.contracts`）

### 源输入（`SourceInput` 判别联合）

`SourceInput = TextSource | FileSource | DocumentSource | ArticleSource | ConversationSource | RecordingSource | ExternalSource`
（按 `kind` 字段判别）。

| 变体 | 关键字段 | 说明 |
| --- | --- | --- |
| `TextSource` | `text: str`、`descriptor`、`format_hint` | 直接文本 |
| `FileSource` | `path: str`（已 `Path()` 归一）、`descriptor`、`format_hint` | Markdown/HTML/文本；安装 `[tables]` 后支持 CSV/XLSX |
| `DocumentSource` | `content: str`、可选的 `original_file` + `original_sha256`、`descriptor`、`format_hint` | canonical 文档内容及其可选的不可变原始文件 |
| `ArticleSource` | `content` 或 `locator`（至少其一）、`descriptor` | 富文档文章 |
| `ConversationSource` | `units: tuple[ParsedUnit, ...]` 或 `locator`、`descriptor` | 对话 |
| `RecordingSource` | `units` 或 `locator`、`descriptor` | 录音/媒体 |
| `ExternalSource` | `source_type`、`locator`、`reader`、`descriptor` | 外部源 |

`DocumentSource` 的 `original_file` 与 `original_sha256` 必须同时提供。原始文件为
XLS/XLSX 且安装 `[tables]` 时，SAG 会校验文件摘要、从工作簿推断逻辑记录组，并与
canonical Markdown 对齐。结构化表格 Chunk 会携带 `record_group_id`、Sheet、单元格
范围和身份单元格来源；抽取阶段会拒绝当前记录组原文中不存在的数字。调用方不需要
构造表格结构；未提供表格原始文件的文档保持原有解析和切片行为。

`SourceDescriptor`：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `data_source_id` | `None` | 数据源 ID（不传由 `ingest()` 创建） |
| `source_type` | — | 必填：`SourceType.TEXT/ARTICLE/CHAT/RECORDING` |
| `source_id` | `None` | 源 ID |
| `external_id` | `None` | 外部 ID |
| `title` | `None` | 标题 |
| `creator_id` | `None` | 创建者 ID（搜索按 creator 过滤时需要 `SearchScopeResolver`） |
| `created_at` | `None` | 创建时间（必须带时区） |
| `metadata` | `{}` | 元数据 |

### 解析 / 切块输出

| 对象 | 关键字段 | 说明 |
| --- | --- | --- |
| `ParsedSource` | `ParsedDocument` / `ParsedConversation` / `ParsedRecording` 判别联合 | parse() 的输出 |
| `ChunkSet` | `descriptor`、`source_version`、`chunk_version`、`chunks: tuple[ChunkItem, ...]`、`stats`；`chunk_count`（property） | chunk() 的输出，纯内存 |
| `ChunkItem` | `client_key`、`rank`、`heading`、`content`、`raw_content`、`chunk_type`、`references`、`sections`、`token_count`、`metadata` | 单个块 |
| `SectionItem` | `order_index`、`render_group_index`、`heading`、`content`、`raw_content`、`section_type`、`metadata` | 最小证据单元，Index 时持久化为 `ArticleSection` |
| `ChunkStats` | `input_units`、`chunk_count`、`token_count`、`truncated_units` | 切块统计 |

### 持久化引用

| 对象 | 关键字段 | 说明 |
| --- | --- | --- |
| `ChunkSetRef` | `data_source_id`、`source_type`、`source_id`、`source_version`、`chunk_version`、`chunk_ids`、`client_key_to_chunk_id`、`relation_status`、`vector_status`、`failed_items`、`stats`；`chunk_count`（property） | `ingest()` / `index()` 的返回 |
| `EventSetRef` | 上述 + `extract_version`、`event_ids`、`entity_ids`、`parent_event_ids`；`event_count` / `entity_count`（property） | `extract()` 的返回 |
| `PersistedChunkSelector` | `data_source_id`、`source_ids`、`chunk_ids`、`expected_chunk_version` | 按已持久化块抽取的显式选择（`source_ids`/`chunk_ids` 至少其一） |
| `EventDetail` | `id`、`title`、`summary`、`content`、`category`、`event_type`、`priority`、`status`、`start_time`/`end_time`、`references`、`entities: tuple[EventEntityDetail, ...]` 等 | `load_events()` 返回的可移植 DTO |
| `EventEntityDetail` | `id`、`type`、`name`、`description`、`weight`、`metadata` | 事件的实体 |

`WriteStatus` 枚举：`SUCCEEDED` / `PARTIAL` / `FAILED` / `SKIPPED_BY_POLICY`。
`ItemFailure`：`item_id`、`code`、`message`、`retryable`、`attempts`。

### 搜索对象

#### `SearchRequest`

```python
class SearchRequest(BaseModel):
    query: str  # 必填，非空白
    scope: SearchScope  # 必填
    options: SearchOptions  # 必填
```

#### `SearchScope`

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `data_source_ids` | — | **必填，非空**（可传字符串或字符串集合） |
| `source_ids` | `()` | 源限制 |
| `creator_ids` | `()` | 创建者限制（需要注入 `SearchScopeResolver`） |
| `source_types` | `()` | 源类型限制 |
| `start_time` / `end_time` | `None` | 事件时间范围（必须带时区） |

时间范围按已存储事件的 `start_time` / `end_time` 过滤；Chunk 检索通过关联事件
应用该限制。当前内置抽取将事件时间留空（包括父摘要），不会从文章创建时间、消息时间
或抽取时间推导。任一时间边界非空时，这些时间未知的事件不匹配；两项均不指定时，
它们仍可参与检索。这两个参数不用于按文档或消息的来源时间筛选。

#### `SearchHit`

```python
class SearchHit(BaseModel):
    id: str
    source_id: str | None = None
    data_source_id: str | None = None
    score: float | None = None
    title: str | None = None
    content: str = ""
    timestamp: datetime | None = None
    metadata: dict = {}
    chunk_id: str | None = None  # event 路由下填来源 chunk；chunk 路由下为 None
    chunk: tuple[SearchChunkRef, ...] = ()  # include_chunk=True 时填充
    event: tuple[SearchEventRef, ...] = ()  # include_event=True 时填充
```

`SearchChunkRef(chunk_id, heading="", content="")` —— 只读 chunk 引用；`heading`
对齐 `source_chunks` 索引字段（不是 `title`）。`SearchEventRef(event_id, title="",
summary="", content="")` —— 只读 event 引用。两个子模型均不可变（`extra="forbid"`）。
当关联 id 不存在时（父事项无来源 chunk；chunk 无任何关联 event），对应 `chunk` /
`event` tuple 保持空 `()`，`chunk_id` 保持 `None`。

#### `SearchResult`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `query` | `str` | 实际执行查询 |
| `original_query` | `str` | 原始查询 |
| `rewritten_query` | `str \| None` | 重写后的查询 |
| `events` | `tuple[SearchHit, ...]` | 事件命中（`return_type="event"` 时） |
| `chunks` | `tuple[SearchHit, ...]` | 块命中（`return_type="chunk"` 时） |
| `graph` | `SearchGraph \| JsonValue \| None` | 结果图（`output.return_graph=True` 时） |
| `paths` | `PathAnalysisResult \| None` | 按答案目标分组的有界路由路径 |
| `stats` | `dict` | 执行统计，恒定填充（规范形态见下） |

`SearchGraph`：`version`（`"1.0"`）、`nodes: tuple[GraphNode, ...]`、`clues: tuple[GraphClue, ...]`。
`GraphNode`：`id`、`type`（`"query" \| "entity" \| "event" \| "chunk"`）、`category`、`event_id`、
`chunk_id`、`name`、`title`、`summary`、`content`、`stage`、`hop`、`metadata`。
`GraphClue`：有向边 `from`→`to`（序列化用 `from`/`to`），`stage`、`method`、`confidence`、
`hop`、`visibility`（`debug/intermediate/final`）、`relation`、`description`。

`stats` 规范形态（`vector` 与全部 `production` 策略同构，调用方无需感知策略名）：

```jsonc
{
  "recall":  {"<通道名>": {"candidate_count": 0}},   // 实际使用的召回通道
  "ranking": {"method": "...", "fallback_reason": null},
  "graph":   {"enabled": false, "node_count": 0, "clue_count": 0},
  "result":  {"event_count": 0, "chunk_count": 0},
  "timing":  {"query": 0.0, "recall": 0.0, "graph": 0.0, "ranking": 0.0, "hydrate": 0.0, "total": 0.0},
  "prompts": {},                                      // prompt 名 -> 版本
  "strategy": {"requested": "...", "resolved": "...", "executor": "...", "...": "..."}
}
```

六个顶层 key 恒存在；`timing` 里的 `0.0` 表示"该策略没有这个阶段"，不是"耗时为零"。
chunk hit 的 `metadata` 同样规范：事项派生为 `{"event_ids": [...]}`，直接向量命中 /
兜底补齐为 `{"recall_channel": "<通道名>"}`。`output.include_stage_stats=True` 时额外
出现 `stages`，`output.return_paths=True` 时额外出现 `path_analysis`。
`atomic`（临时实现）不在此规范内。

所有搜索契约对象都是不可变 + `extra="forbid"`，可直接 `model_dump(mode="json")` 序列化。

---

## 8. 异常层次（`aimlab.sag.exceptions`）

统一捕获 `SagError` 即可覆盖全部引擎异常：

```
SagError
├── ConfigError
├── StorageError
│   ├── StorageModeError
│   │   ├── StorageModeMismatchError
│   │   ├── StorageLayoutConflictError
│   │   └── StorageModeUndeterminedError
│   ├── StorageSchemaMismatchError       # .diffs
│   ├── StorageInitializationRequiredError  # .missing_objects
│   ├── StorageInitializationError
│   ├── VectorSyncError                  # .provider/.collection/.failed_ids
│   ├── DatabaseError
│   └── CacheError
├── LLMError
│   ├── LLMTimeoutError
│   └── LLMRateLimitError
├── AIError
├── ValidationError
├── LoadError
├── EntityError
├── ExtractError
├── SearchError
├── PromptError
├── RetryableError                        # 临时性错误，可重试
│   ├── NetworkError
│   ├── ResourceBusyError
│   └── ServiceUnavailableError
└── NonRetryableError                     # 永久性错误
    ├── InvalidInputError
    ├── ResourceNotFoundError
    └── PermissionError
```

> `aimlab.sag.pipeline.errors` 下另有 stage 级异常（`ParseError`、`ChunkingError`、
> `IndexError`、`ExtractionError`、`ExtractionBatchFailure`（`.failures`）、`SearchError`、
> `UnknownSearchStrategyError`、`MissingSearchCapabilityError` 等），全部继承 `SagError`
> 或 `PipelineError`。边界处统一捕获 `SagError` 即可。

```python
from aimlab.sag.exceptions import SagError

try:
    result = await engine.search(request)
except SagError as exc:
    print(f"search failed: {exc}")
```

---

## 9. 外部组件模式（`aimlab.sag.pipeline.ports`）

默认 `DataEngine(config)` 使用内置适配器。宿主可用自己的组件实现替换部分 stage，通过
`PipelineComponents` 组合：

```python
from aimlab.sag.pipeline import PipelineComponents
from aimlab.sag.engine import DataEngine

components = PipelineComponents(
    index_adapter=my_index_adapter,  # IndexAdapter
    extract_adapter=my_extract_adapter,  # ExtractAdapter
    search_adapter=my_search_adapter,  # SearchAdapter
    event_loader=...,  # EventLoaderAdapter | None
    source_readers=...,  # SourceReaderRegistry | None
    validate_contract=...,  # 必填，启动时校验
    aclose=...,  # 资源释放回调
)
engine = DataEngine.from_components(config=config, components=components)
```

Port 协议（`typing.Protocol`，定义在 `aimlab.sag.pipeline.ports`，**未**从
`aimlab.sag.pipeline` 顶层导出）：

| 协议 | 方法签名 |
| --- | --- |
| `IndexAdapter` | `async index(chunks, descriptor, options) -> ChunkSetRef` |
| `ExtractAdapter` | `async extract(target, options) -> EventSetRef` |
| `EventLoaderAdapter` | `async load_events(event_ref) -> tuple[EventDetail, ...]` |
| `SearchAdapter` | `async search(request) -> SearchResult` |
| `SearchScopeResolver` | `async resolve(scope) -> SearchScope` |

外部组件模式下 `register_search_algorithm` 不可用（算法管理由宿主的 search_adapter
负责）。

---

## 10. 完整调用示例

### 10.1 零基础设施 quickstart

见 [快速开始](#2-快速开始)（与 `examples/01_quickstart.py` 一致）。

### 10.2 从环境变量配置

```python
import asyncio
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope


async def main():
    config = EngineConfig.from_env()  # 读 OPENAI_* / LLM_MODEL / EMBEDDING_MODEL 等
    async with DataEngine(config) as engine:
        ingest = await engine.ingest("article.md")
        result = await engine.search(
            SearchRequest(
                query="What does Acme build?",
                scope=SearchScope(data_source_ids=(ingest.data_source_id,)),
                options=SearchOptions(strategy="vector", top_k=5, return_type="chunk"),
            )
        )
        print(len(result.chunks))


asyncio.run(main())
```

### 10.3 自定义实体类型

```python
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig

config = EngineConfig(
    storage_mode="normal",
    entity_types=["contract", "invoice", "party"],  # 幂等播种；也可传 EntityTypeConfig
    llm=LLMConfig(api_key="sk-...", model="qwen3.6-flash"),
    embedding=EmbeddingConfig(model="bge-large-en-v1.5"),
)
```

### 10.4 生产后端（MySQL + Elasticsearch）

```python
from aimlab.sag import DataEngine
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EmbeddingConfig,
    EngineConfig,
    LLMConfig,
    RelationalConfig,
)

config = EngineConfig(
    storage_mode="normal",
    relational=RelationalConfig(
        provider="mysql", host="localhost", user="sag2", password="sag2", database="sag2"
    ),
    vector=ElasticsearchVectorConfig(hosts=["http://localhost:9200"]),
    llm=LLMConfig(api_key="sk-...", base_url="https://your-gateway/v1", model="qwen3.6-flash"),
    embedding=EmbeddingConfig(model="bge-large-en-v1.5"),
)

engine = DataEngine(config)
await engine.init_schema()  # 生产后端：start() 前显式初始化一次
async with engine:
    ...
```

单库 PostgreSQL(pgvector) / OceanBase 配置见
[向量库配置](#向量库配置vectorconfig-判别联合)。

### 10.5 抽取选项与原子批

```python
from aimlab.sag.pipeline import ExtractionLimits, ExtractionOptions

event_ref = await engine.extract(
    chunk_ref,
    ExtractionOptions(
        background="Preserve monetary values in their original currency.",
        guidance_rules=("Ignore headers and footers.",),
        limits=ExtractionLimits(
            max_events_per_chunk=20,
            min_entities_per_event=1,
            max_entities_per_event=20,
        ),
        max_retries=5,
        enable_parent_summary=True,
    ),
)
print(event_ref.event_count, event_ref.entity_count)
```

### 10.6 搜索选项编排

```python
from aimlab.sag.pipeline import (
    GraphSearchOptions,
    RankingOptions,
    SearchOptions,
    SearchOutputOptions,
)

options = SearchOptions(
    strategy="pruned_expand_llm",
    top_k=10,
    graph=GraphSearchOptions(enabled=True, max_hops=2),
    ranking=RankingOptions(rerank_threshold=0.6),
    output=SearchOutputOptions(return_graph=True),
)
result = await engine.search(SearchRequest(query=query, scope=scope, options=options))
if result.graph is not None:
    for node in result.graph.nodes:
        print(node.type, node.name or node.title)
```

### 10.7 异常处理

```python
from aimlab.sag.exceptions import SagError
from aimlab.sag.pipeline import SearchRequest

try:
    result = await engine.search(request)
except SagError as exc:
    print(f"search failed: {exc}")
```

### 10.8 持久化事件并跨进程重载

```python
import json
from aimlab.sag.pipeline import SearchScope

# extract 阶段：写 manifest
event_ref = await engine.extract(chunk_ref)
events = await engine.load_events(event_ref)
manifest = {
    "scope": SearchScope(
        data_source_ids=(event_ref.data_source_id,),
        source_ids=(event_ref.source_id,),
    ).model_dump(mode="json"),
    "events": [e.model_dump(mode="json") for e in events],
}
json.dump(manifest, open("extracted_events.json", "w"), ensure_ascii=False, indent=2)

# search 阶段：从 manifest 恢复 scope（等价 examples/05_extract_and_search.py）
scope = SearchScope.model_validate(manifest["scope"])
```

命令行双命令用法见 `examples/05_extract_and_search.py`（`extract article.md` 与
`search "..." --scope extracted_events.json`）。
