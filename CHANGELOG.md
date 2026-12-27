# Changelog

## AIM Knowledge Engine (`aimlab-sag`)

The engine has its own version. See [compatibility and migration](docs/aim-compatibility.md)
for the public Python API and the exact engine revisions used by AIM Knowledge Base.

### 0.1.0

- **Adapter migration.** Custom vector stores must implement `insert_many`,
  `read_vector_batches` and `delete_partition`.
  Return the physical vector width from `validate_schema_object` when present.
  Use an `AdapterRegistry` for each configuration and bind source handles through
  `EngineRuntime` to share clients, pools and concurrency limits.
- **Retrieval.** Use `readers` and `DataEngine.recall_vectors` for published
  generations. Graph reads leave deleted rows untouched. Check `available_strategies`
  against validated backend capabilities. LanceDB now requires 0.34 or newer.
- **Ingestion and recovery.** Preserve retryable embedding failures and per-chunk
  progress. Use `document_configuration_digest`, `partitions`, `storage` and
  `vector_rebuild` for identity, snapshot I/O, cleanup and rebuilds. Untitled
  chunks reuse their content vector. Existing snapshots remain readable.
  Resume interrupted partition cleanup with `storage.pending_partition_delete`.
  Bulk imports now compare timestamps at the destination's precision and
  reject unpublished articles and out-of-scope parent events.
- **Servers.** Configure TLS for MySQL-compatible connections. Store images on
  the selected backend and inspect vector dimensions before switching generations.
  Preserve float32 values when reading vectors from older OceanBase releases.
  Explicit null embeddings clear stale SQL vectors on retry. PostgreSQL keeps
  declared columns when the first row has no title embedding.
  PostgreSQL and OceanBase reject mixed vector widths before creating tables
  and check the configured width before clearing existing vectors. Numeric
  metadata arrays retain their JSON types.
  Rebuild trial Elasticsearch and OceanBase indexes before switching versions.
  See [Chinese text search](README.md#中文全文检索与旧索引) and
  [OceanBase setup](docs/oceanbase.md).

### 0.0.2

Added multimodal embedding inputs, image fingerprints and image indexes for
LanceDB and pgvector. See [upgrading image indexes](docs/aim-compatibility.md#图片向量升级).

### 0.0.1

Introduced the independent `aimlab-sag` distribution and `aimlab.sag` namespace,
based on `zleap-sag 0.15.0`. Existing storage paths, configuration keys and
deterministic identifiers were retained.

## Upstream history (`zleap-sag`)

The following entries describe the original upstream distribution.

## [0.15.0] - 2026-10-16

### 中文

本次更新新增 JEV 精排和输入级任务隔离，并改进抽取失败处理、断点恢复及并发执行的可靠性。

- **新增 JEV 精排模式**：`pruned_expand_jev` 通过外部服务直接为候选证据打分，无需生成长篇推理文本。新增 `JevConfig`、`JevClient`、`ranking.method="jev"` 和 `JEV_*` 环境配置，支持官方服务或兼容网关。整次精排默认限时 30 秒，失败或超时默认报错，也可配置降级策略。
- **新增输入级隔离**：通过 `OperationContext(isolation="input")`，让同一数据源中的不同输入独立处理、暂停和恢复，处理其他输入不会使原任务失效。无需新增数据库表或迁移 schema，未启用时保持原有行为。
- **完善断点恢复与提交重试**：恢复前校验请求、模型、提示词、Schema 和固定参考时间，复用已完成结果，包括空结果。解析完成后可使用持久快照，无需原件持续在线。提交遇到明确可重试错误时保留准备结果，重试无需再次调用抽取模型。
- **抽取失败即停**：任意 chunk 按现有重试策略最终失败后，停止排队任务、取消其他在途任务，等待清理和失败检查点落盘后返回整批失败，不提交残缺事件。已完成检查点继续保留供续跑，中止任务不计为成功或零事件。
- **改进并发与删除行为**：修复向量写入阻塞其他输入心跳续租的问题；关联事件仅引用已发布知识。单输入删除只影响对应输入，范围删除会阻止旧任务写回；删除清理失败后，可用更高 fence 的请求接管。
- **工程维护**：补齐 JEV 配置文档、输入隔离示例及相关测试，显式声明 `httpx` 测试依赖，并改善 CI 依赖安装日志。

在公开数据集 **MuSiQue** 上的测试中，JEV 的 **Recall@10 为 81.27%**，高于 **LLM 非 CoT ranking** 的 79.12%，接近 **LLM CoT ranking** 的 82.77%；平均每次搜索耗时分别为 **1.1 秒、3.0 秒和 36.8 秒**。按每次搜索约 1.15 万 JEV 输入 token 和[官方定价](https://docs.typesafe.ai/models)估算，JEV 精排成本约 **0.00048 美元/次搜索，每万次搜索约 4.8 美元**。以上结果来自不同检索配置的比较，费用不含其他模型调用。

**升级注意**：输入隔离默认关闭。启用前需停止旧版本写入进程并处理未完成操作；启用后的范围不支持旧版本混写或降级写入。

### English

This release introduces JEV reranking and input-level task isolation, with improvements to extraction failure handling, checkpoint recovery, and concurrent execution.

- **JEV reranking**: The new `pruned_expand_jev` strategy scores candidate evidence through an external service without generating lengthy reasoning text. It adds `JevConfig`, `JevClient`, `ranking.method="jev"`, and `JEV_*` environment settings, supporting both the official service and compatible gateways. Reranking has a default 30-second overall timeout. Failures and timeouts raise errors by default; fallback behavior is configurable.
- **Input-level isolation**: `OperationContext(isolation="input")` allows inputs within the same data source to be processed, paused, and resumed independently. Processing another input no longer invalidates the original task. No additional database tables or schema migration are required, and existing behavior is preserved when isolation is disabled.
- **Improved recovery and commit retries**: Resuming validates the request, model, prompts, schema, and fixed reference time before reusing completed results, including empty results. After parsing, persisted snapshots remove the need to keep original files available. Explicitly retryable commit failures preserve prepared results, allowing retries without repeating extraction model calls.
- **Fail-fast extraction**: Once any chunk fails after its existing retry policy is exhausted, queued work stops and other in-flight chunks are cancelled. The batch reports failure after cleanup and persistence of the failure checkpoint, without committing incomplete events. Completed checkpoints remain available for resumption; aborted chunks are not counted as successful or empty results.
- **Concurrency and deletion improvements**: Vector writes no longer block heartbeat renewal for other inputs, and related-event context uses only published knowledge. Input deletion affects only the targeted input, while scope-wide deletion prevents stale tasks from writing back. Failed deletion cleanup can be taken over by a request with a higher fencing token.
- **Maintenance**: Updated JEV configuration documentation, input-isolation examples, and tests; added an explicit `httpx` test dependency; and improved CI dependency-installation logs.

In our evaluation on the public **MuSiQue** dataset, JEV achieved **81.27% Recall@10**, compared with 79.12% for **LLM non-CoT ranking** and 82.77% for **LLM CoT ranking**. Average search latency was **1.1s, 3.0s, and 36.8s**, respectively. At approximately 11,500 JEV input tokens per search and [official pricing](https://docs.typesafe.ai/models), JEV reranking costs about **$0.00048 per search, or $4.80 per 10,000 searches**. These results compare different retrieval configurations; the cost estimate excludes other model calls.

**Upgrade note**: Input isolation is disabled by default. Before enabling it, stop older writer processes and resolve unfinished operations. Once enabled for a scope, mixed-version writes and writes from downgraded binaries are unsupported.

## [0.14.0] - 2026-10-08

### Added

- `ProcessSourceRequest` 新增可选参数 `reuse_options: SourceReuseOptions | None`，默认 `None`。显式开启后，可复用同一逻辑来源历史版本中符合条件的抽取结果、原文片段向量和事项向量；每次仍完整解析、切块并提交新版本。
- `SourceReuseOptions` 新增 `baseline_source_id`（可选的历史来源 ID）、`logical_source_id`（与 `SourceDescriptor.external_id` 一致的稳定来源标识）、`reference_time`（带时区的本次抽取参考时间）和 `reference_time_policy="preserve_unchanged"`。复用结果保留原有效时间，需要重新抽取的内容使用本次参考时间。
- `SourceReuseOptions.image_identities` 支持通过 `SourceImageIdentity` 的 `delivery_url`、`content_sha256`、`size_bytes` 和 `media_type` 标识图片内容；缺少可信身份的图片输入重新抽取。
- 新增 `engine.capabilities().source_result_reuse` 能力查询；启用复用后，`result["processing_summary"]` 返回持久化的 `ProcessingReuseSummary`，包含抽取和向量的复用／生成数量、未命中原因、可观测的模型用量及阶段耗时。
- 新增独立可选的模型身份与向量输入准备协议，用实际模型输入和配置判断能否复用；旧版本产物或缺少可信身份的自定义适配器安全回退到重新计算。未设置 `reuse_options` 时，保持原有处理流程、请求序列化及幂等摘要，无须修改现有业务调用或必需适配器接口，也无须新增数据库表或迁移。

### Fixed

- 修复 Excel `General` 数字格式将 `10`、`20`、`100`、`-20` 显示为 `1`、`2`、`1`、`-2` 的问题；只裁剪小数部分尾零，保留表格记录分组中的正确数值文本。已受影响的文档需重新处理以更新派生内容。关联 [SAG #217](https://github.com/Zleap-AI/SAG/issues/217)。
- 修复严格 OpenAI 兼容接口因文档抽取 Schema 缺少 `children` 等必填字段而返回 HTTP 400 的问题；为 minimal/rich 抽取及父事项生成独立发送 Schema，保留本地字段默认值及合法空数组，并将发送 Schema 纳入跨版本抽取复用匹配。关联 [SAG #206](https://github.com/Zleap-AI/SAG/issues/206)。

## [0.13.0] - 2026-09-17

> 破坏性变更：Embedding 的 `dimensions` / `EMBEDDING_DIMENSIONS` 已移除，需迁移到下述独立配置；自定义抽取和 LLM 适配器需同步更新接口。

### Added

- 搜索新增 `include_ranked_candidates` 可选诊断输出，返回排序候选信息；默认关闭。

- `process_source()` 支持同一持久任务内逐 Chunk 续跑：在现有 `SAGOperation.work_payload` JSON 中保存成功结果、失败信息与统计，无须新增表或数据库列；同请求重放复用已落盘结果（包括空结果），最终仍整批提交。新增 `OperationResult.extraction_progress` 返回恢复标识、成功／失败／待执行范围和已知 Token 用量；输入、模型、提示词或实体契约变化时拒绝复用。支持 `cancellation` 令牌，取消保留进度并释放租约；原有不可重试错误与 namespace fence 限制仍适用。

- 新增真实 LLM/Embedding 抽取取消集成测试：在临时 SQLite/LanceDB 中验证正常事项保存、两个请求体发送后的取消、旧事项保留及新令牌重新抽取，并输出 `result.json` 测试报告。

- 新增真实 Chunk 续跑集成测试：首个 Chunk 持久化后，在下一真实 HTTP 请求体发出时分别触发令牌取消和调用任务取消；重建 Engine 验证成功 Chunk 复用、原 Chunk ID 保留、剩余抽取与父摘要提交、完成任务重复调用不再请求模型，并输出 `result.json`。

- 新增 `ExtractionOptions(on_contract_violation="drop_event")`：在响应校验层逐事件隔离字段与语义错误，先按实体白名单过滤再截断计数；好子事件在坏父事件丢弃后提升保留，并记录丢弃原因、原始路径及事件数量。默认 `raise`、响应外壳错误、全局数量约束与父摘要请求保持严格语义；全丢弃返回空成功结果，沿用空结果替换来源快照的行为。

- Embedding 配置拆分为独立的 `schema_dimensions`（向量库 schema/返回维度校验）和 `request_dimensions`（API 请求参数）；未设置或为空时不发送请求维度。不再支持旧 `dimensions` / `EMBEDDING_DIMENSIONS`，使用旧配置会报错并提示迁移。环境变量改为 `EMBEDDING_SCHEMA_DIMENSIONS` 和 `EMBEDDING_REQUEST_DIMENSIONS`；需要保持原先同时建库和传参的行为时，请分别设置两项。

### Changed

- 未知事项发生时间保持为空，不再根据来源时间补齐；不指定时间范围时仍可检索，指定时间范围时不匹配未知时间事项。
- `RelatedEventContextOptions.enabled` 默认改为 `False`，需要关联历史事项上下文时显式开启。

- `ExtractAdapter.extract` 新增关键字参数 `cancellation: CancellationToken | None = None`；引擎将本次执行的取消令牌传入适配器，自定义实现需接收并在生成阶段响应该参数，取消时抛出 `asyncio.CancelledError`。

### Fixed

- rich 普通抽取在本地响应校验前删除越界整数引用，保留有效引用顺序；全部越界仍因缺少有效引用失败，重复编号、错误类型及其他事件约束继续校验。完整 Schema 仍发送给 provider；自定义 LLM 适配器需支持 `validate_response_schema=False`，将本地校验交给抽取层。父摘要和原子提交语义保持不变。

- 修复抽取只在阶段入口检查取消、暂停后整批 LLM 抽取仍继续的问题：取消令牌贯通 `ExtractStage → BuiltinExtractAdapter → EventExtractor`，取消并等待清理正在执行及等待并发槽位的生成任务，跳过本批事件和向量提交，并返回 `PipelineCancelledError`、发出 `extract/cancelled` 事件。已开始的提交不受令牌中断，仍完成提交或按原逻辑回滚；已写入的文章摘要缓存可能保留。取消不保证远端 LLM 停止推理；再次执行需使用新令牌，`process_source()` 同一持久任务可按上述逐 Chunk 检查点复用成功结果。

- 实体数值转换和单位换算中的 `OverflowError` 同样降级为 `text`，保留原文与单位并记录 `entity_numeric_conversion_overflow` 告警，避免异常在 int64 边界检查前中断保存。
- 实体整数在解析后统一校验 signed int64 持久化边界；越界时保留原文并降级为 `text`，记录 `entity_int64_overflow` 告警，避免 SQLite 入库溢出导致事项保存失败。覆盖严格 int 约束、单位换算和 LLM 显式值路径，业务侧可在升级后移除对应的 `EntityValueParser.parse` 溢出兼容包装。
- Elasticsearch 查询在 `include_vectors=False` 时会在响应侧排除 `vector` 与 `*_vector` 字段，避免候选池检索将未使用的嵌入向量加载进宿主进程内存；显式向量读取保持不变。

## [0.12.0] - 2026-08-27

### Added

- 新增 `DocumentSource`，允许宿主同时提供 canonical Markdown 与经过 SHA-256 校验的
  不可变原始文件。原始文件为 XLS/XLSX 时，SAG 会读取工作表、合并单元格和公式展示值，
  推断记录边界并与 canonical Markdown 对齐；不同 `record_group_id` 永不混入同一
  Chunk，Sheet、单元格范围和身份单元格会传播到 Chunk 与引用元数据。
- `[tables]` 可选依赖补充 `xlrd` 与 `openpyxl`，分别读取 XLS 与 XLSX。

### Changed

- 仅对携带 `record_group_id` 的表格 Chunk 启用数值落点校验：事项标题、正文、摘要
  或实体中出现的数字必须能在当前记录组原文中找到，否则该事项不会保存。该规则不
  恢复已移除的全局内容溯源校验，普通文档抽取路径保持不变。
- 调用方不再传入或维护表格结构；未同时提供 canonical Markdown 与原始 XLS/XLSX
  的文档继续走原有解析与切片逻辑。

## [0.11.0] - 2026-08-25

### Changed

- `atomic` 与 `full_expand`/三个 `pruned_expand` 变体统一到
  `BaseGraphSearchExecutor`：检索算法骨架只保留一份，`production.py` 与
  `atomic.py` 只声明各自的差异并持有自己的 `execute()`，不再各自复制一遍流程。
  对外的 profile 名、plan 与 `fingerprint` 保持不变，由
  `test_search_plan_golden.py` 与 `test_atomic_search_baseline.py` 冻结。
- LLM/VLM provider 失败的原始异常文本与响应体仅进入运维日志；公开 `SagError`
  和持久 Operation 继续使用有界分类，不复制 provider 内容。Embedding/rerank
  保持既有有界日志，仅 UNKNOWN 失败记录单行诊断预览。网关返回未解压 gzip
  字节时由 `_readable_text()` 替换为简短说明，避免乱码淹没真正错误。
- Chunk 路由找不到匹配 chunker 时抛 `StageInputError` 而非裸 `ValueError`，
  纳入 `SagError` 体系并带上阶段元数据。
- `atomic` 的关系精选改用新增的显式 CoT 模板 `llm_rank_events_cot_atomic`
  （schema 增加 `thought_process`，按 `llm_include_thought_process` 记录到日志）。
  与 `llm_rank_events_cot` 只差 schema 里的推理字段，解析路径完全共用。
  `full_expand` 仍使用 `select_useful_relations_local`，未变。
- `LLMStructuredOutputError` 仍是非传输型内容错误，不进入 provider 传输重试；
  Extract 等上层流程继续按自己的有界内容修复策略处理。
- JSON schema 校验失败只记录有界错误类型与路径，不记录 LLM 原始输出。
- `heading_strict` 切块下的 Chunk 视为彼此独立的文档：Extract 不再把相邻 Chunk
  的内容作为「上文背景」注入提示词（ARTICLE / CHAT 两条加载路径一致）。上游
  匿名拒绝后把单个 Chunk 拆成子片段重试时，子片段之间的上文（标记
  `previous_chunk.intra_chunk`）仍然保留，不受该隔离影响。
- Chunk 提取失败日志补齐定位字段（`chunk_id` / `rank` / `heading` /
  `content_length`），并改用 `logger.exception` 保留原始 traceback；仍然只记录
  有界的标识信息，不落盘 Chunk 正文。

### Removed

- 移除未列入 `api.md` 的内部 legacy `AtomicSearcher` / `AtomicConfig` 直接导入；
  `atomic` 公开策略名保持不变，统一经 `DataEngine.search(SearchRequest(...))` 调用。
- 移除 Extract 阶段的 `content_not_grounded` 内容溯源校验。该校验在真实语料上
  误报率过高，会把正确抽取判为失败并耗尽重试。过渡期曾引入
  `ExtractionOptions.check_content_grounding` 开关，现已连同校验一并删除，不再
  是可配置项（显式传入该字段会触发 `ValidationError`）。

### Fixed

- Durable operation heartbeat 改为带 `running` 状态、owner 与 fence 条件的原子更新；
  SQLite 下即使心跳读与终态提交发生竞态，也不能再改写终态 `updated_at` 或恢复租约，
  exact replay 因而保持逐字段一致。
- Durable operation 现在把直接抛出的 LLM 超时/临时错误归为可重试的
  `dependency_unavailable`，并为认证、配置、内容策略、上下文超限和无效请求保留
  各自稳定的终止分类，不再笼统落入 `execution_failed`。
- `estimate_tokens(..., method="tiktoken")` 在 cl100k 词表尚未缓存且运行环境
  无网络时不再中断 Extract 父事项压缩；加载失败会被缓存，并改用随包分发的
  本地 tokenizer（依赖也不可用时才按 UTF-8 字节数）估算预算。
- Elasticsearch 向量检索的 `num_candidates` 限制在 10,000 以内
  （原为 `max(100, size * 2)` 无上界）。ES 8.x 会直接拒绝超过 10,000 的取值，
  较大的 `limit` 因此整条查询失败。

## [0.10.0] - 2026-08-21

### Added

- 切块（Chunk）补齐三类结构化能力，对齐 `dataflow` 旧实现并遵循当前管线惯例：
  - 结构化识别新增 `CODE`（fenced 代码块，携带 `language`）与 `FORMULA`
    （`$$…$$` / `\[…\]` / `\begin{equation}` 块级公式，携带 `formula_type`）
    两类原子块，整块保留不被切分；`MarkdownTextChunker` 恢复链接 / 自动链接 /
    块内联公式 / 行内代码的"受保护片段"防切机制，不再从强语义单元中间切开。
  - markdown 内嵌 `<table>` 识别为 `TABLE` 块（`table_format: html`）并整块保留；
    html 文件输入经 `_HTMLToMarkdown` 时保留 `<table>` 结构并渲染为 GFM 表格，
    再走既有行级表格切块。
  - `heading_strict` 下 CODE/FORMULA 与 TABLE 一致合并回标题区文本，保持与
    legacy `MarkdownParser` 的对拍一致性；overlap 策略对原子块不插入尾部重叠。
  - `CHUNKER_IMPLEMENTATION_VERSION` bump 为 `explicit-5-code-formula-html-table`。

### Removed

- 移除 Extract 阶段的 `content_not_grounded` 防幻觉校验。原实现是词元 / CJK
  bigram 重叠启发式（`schema.py` 的 `_grounding_anchors` / `_has_source_evidence`
  / `_event_source_text` 与 `validate_extraction_response(input_items=...)` 参数，
  以及 `processor.py` 里构造 `grounding_items` 的逻辑）：它无法识别事实极性翻转，
  却会误拒短数值 / 高度概括的正常输出并触发无谓重试，minimal 契约下更是形同关闭。
  该机制及其配套测试整体删除，`validate_extraction_response` 不再接受 `input_items`。
  references 的范围 / 非空 / 唯一性校验不受影响，仍然保留。

### Fixed

- 修复行首 `{number}. ` Markdown 有序列表标记被当作英文句号分隔符的问题；多位数和
  缩进序号保持完整，普通英文句末切分行为不变。

## [0.9.0] - 2026-08-19

### Changed (BREAKING)

- 搜索返回结构统一：以 `production` 的返回形态为唯一基准，装配逻辑收敛到
  `modules/search/assembly.py`（`ResultHydrator` + `SearchResultBuilder`）。
  `vector` 对齐基准形态（`production` 输出一字节不变）：
  - `stats` 六个 key 恒存在（`recall`/`ranking`/`graph`/`result`/`timing`/`prompts`，
    外加 orchestrator 注入的 `strategy`）；`timing` 的 key 统一为
    `query`/`recall`/`graph`/`ranking`/`hydrate`/`total`，未经历的阶段补 `0.0`
    （原 `vector_gen`/`es_search` key 移除）。
  - chunk hit 的 `metadata` 统一：直接向量命中为 `{"recall_channel": "chunk_vector"}`
    （不再是原始行剩余键，读 `metadata["rank"]` 的调用方需改）。
  - `vector` 现在真正实现 `include_event` / `include_chunk`（原静默忽略恒返回空）。
  - 输出类选项的降级语义：只有 production 系策略返回完整图谱/路径字段；
    对 `vector` / `atomic` 请求 `return_graph` / `return_paths` / `include_event` /
    `include_chunk` / `include_stage_stats` 时剥离选项并记 warning 日志
    （plan 层与 spec 层一致），不再抛 `unsupported_search_executor_plan`。
    return_type / ranking.method / 图扩展等非输出类选项不支持时仍显式报错。
  - `SearchExecutorSpec` 输出能力沿用布尔声明并细化：保留
    `supports_graph_output` / `supports_paths`，新增 `supports_refs`
    （include_chunk / include_event）；不支持的输出选项剥离 + warning。
    `include_stage_stats` 无需声明（纯 stats 增强所有执行器容忍）。
  - 启动期交叉校验：profile policy 允许的输出能力超出目标 spec 声明时
    `engine.start()` 直接失败（`search_profile_executor_capability_drift`）。
  - orchestrator 收口兜底：宿主自定义 executor 返回残缺 stats 时补齐 canonical
    骨架；`events`/`chunks` 与 `plan.return_type` 不一致时抛
    `SearchPlanError`（`search_result_contract_violation`）。
- `ranking.method="llm"` 的名次挑选契约（`select_useful_relations_local` /
  `llm_rank_events_cot`）不再按名次合成位置分（`1 - position/N`）：
  LLM 只返回有序索引、不产分，对应结果的 `score` 为 `None`，
  `metadata.scores` 中也不再有 `llm` 分量。chunk 路线无分数时保持事项名次
  顺序（不再按 chunk id 字母序平手排序）。打分契约（默认模板）行为不变。
- 统一结构化错误模型：所有公开异常收敛到携带稳定机器字段（`code` /
  `retryable` / `operation` / `stage` / `details`）的 `SagError` 基类，调用方边界
  `except SagError` 覆盖全部引擎错误。`MissingCapabilityError`（原裸 `Exception`）、
  `ExtractionValidationError`（原 `ValueError`）等并入层级；契约/config 校验路径由
  `ValueError` 改抛 SAG `ValidationError`；引擎公开入口统一做错误归一化
  （`RuntimeError` 收敛为 `StateError`/`ConfigError`/`InvalidInputError`）。
  新增 `SagBaseModel`/`SagBaseSettings` 校验边界，Pydantic 校验失败统一转译并脱敏。
  依赖捕获具体内置异常类型的调用方需改捕 `SagError` 子类。

### Added

- 新增可选多模态 VLM 图片理解流水线：配置 `EngineConfig(vlm=VLMConfig(...))` 或
  `VLM_*` 环境变量后，Parse 阶段对 Markdown 图片自动做识别、加载、预处理与 VLM
  结构化描述增强（enrichment 指纹写入 metadata 影响 source/chunk version）；未配置
  VLM 时行为与现状完全一致。新增 `ImageProcessingConfig`（并发、字节上限、超时、
  最小边长）；图片块经独立 image chunker 成块并持久化 `image_url` / `chunk_type`。
- Markdown 图片抓取支持绝对路径与 http(s) URL（含公网，跟随重定向至多 5 跳）；
  `data:` / `file:` / `s3:` 等 scheme 拒绝，失败记为单图 failure 不中断流水线；
  日志与持久化 URL 一律脱敏去除凭据与签名。
- 新增 LLM 结构化输出模式注册系统（`core/ai/structured.py`）：内置
  `json_schema`（默认）/`json_object`/`prompt_only` 三种格式化器，宿主可用
  `register_formatter` 注册自定义模式；`chat_with_schema` 与
  `SearchOptions.structured_output_mode` 支持按次透传；未知模式 fail loud
  （抛 `ConfigError` 列可选值），不静默降级。
- 新增 `tables` optional extra：CSV/XLSX 通过 MarkItDown 自动归一化为 Markdown，支持
  未启动引擎时直接 `parse(FileSource(...))`；转换器版本和原始格式写入解析 metadata。
- Markdown 表格新增 `TABLE Block → table header/row Section → SourceChunk` 完整链路：
  长表按完整行切分、每块重复表头、超长单行显式标记，表格与正文及其他表格保持隔离。

### Changed

- 搜索能力门禁按配置如实推导：`RERANK` 仅在 `EngineConfig.rerank` 已配置时声明，
  rerank 系策略在 Plan 阶段即被结构化拒绝（可 fallback）而非运行时挂；无词法后端上
  可能降级到实体名 BM25 的 plan 保守要求 `LEXICAL_SEARCH` 提前拦截。能力缺失报错
  附修复提示。
- LLM 失败日志保留原始异常文本与响应体便于诊断（归一化异常与持久化记录仍用固定
  模板）；抽取 schema 移除 `references` 的 `uniqueItems`，兼容拒绝该关键字的
  OpenAI 兼容 grammar 编译器（去重仍由本地校验保证）。
- `overlap` 不再跨 TABLE 边界添加文本；`heading_strict` 使用独立标题解析视图，保持原有
  benchmark 语义。
- Index 按全局 Section `order_index` 复用 ArticleSection；同一表格的多个 Chunk 共享一条
  表头记录并保留“表头 → 数据行”的引用顺序。

### Fixed

- 补齐 `pydantic-settings` 运行时依赖声明（`validation.py` 顶层导入链,此前仅靠
  传递依赖偶然可用,最小安装下 `import zleap.sag` 即失败）。
- `heading_strict` 相邻同名标题不再被合并成一个 chunk（块自带标题行即视为新标题区,
  对齐 legacy 解析语义）。
- 修正组合操作错误归因到外层 operation 并保留具体 stage；设置源解析异常收敛为
  `ConfigError` 且校验详情脱敏。
- `tables` extra 将 pandas 约束为 2.x，规避 Python 3.13 下 MarkItDown 在后台线程读取 XLSX
  时由 pandas 3.0 Arrow 字符串路径触发的原生崩溃。

## [0.8.4] - 2026-08-14

### Security

- 将 `aiohttp` 最低版本提升到 3.14.3，并将 MySQL 可选依赖的
  `cryptography` 最低版本提升到 50.0.0，排除已知高危漏洞版本。

## [0.8.3] - 2026-08-14

### Fixed

- LanceDB 表句柄在跨进程写入后会主动跟进最新版本；查询若命中已被旧进程清理的
  数据片段，会重新打开表并仅重试一次。
- LanceDB 压缩显式保留 7 天旧快照，不再使用 `cleanup_older_than=0` 立即删除
  其它进程可能仍在读取的数据文件。

## [0.8.2] - 2026-08-14

### Fixed

- 搜索安全校验接受仅提供确定名次、不合成相关度分数的 LLM 排序结果；已有分数仍必须
  是有限数值，数据源、文档范围和图谱完整性校验保持不变。

## [0.8.1] - 2026-08-14

### Added

- LLM 结构化输出新增引擎级 `json_schema`、`json_object`、`prompt_only` 三种固定模式；
  所有模式继续执行相同的本地 JSON 解析与 Schema 校验。

### Fixed

- 事项抽取会校验有效事件是否能由本次输入（rich 合同下为引用片段）提供词法证据；
  无来源内容进入已有的有限修复重试，不再由宿主私有桥静默丢弃。
- 只返回名次的 LLM 选择合同不再合成虚假相关度分数；Chunk 投影在无分数时保持模型名次。

## [0.8.0] - 2026-08-14

### Changed (BREAKING)

- 删除 legacy 多元事项检索实现：`modules/search/multi.py`、`multi_vector.py`、
  `step5_strategies.py`，对应 `MultiSearcher`/`ESFirstMultiSearcher` 类与
  `_SearchState`/`step5_strategies` 内部 API；`modules/search/__init__.py`、
  `SAGSearcher`、`LegacySearchExecutor`、catalog spec 同步移除引用。多元事项检索
  完全由 `ProductionSearchExecutor` 覆盖（`full_expand` / `pruned_expand_llm` /
  `pruned_expand_rerank` / `pruned_expand_rff`），无任何外部策略名变化。
- `full_expand` Profile 的底座从 `SearchExecutorKind.BENCHMARK`（走 legacy bridge
  → `MultiSearcher`）切到 `SearchExecutorKind.PRODUCTION`，对齐 SAG2 multi Step7：
  `ranking.method="llm"` + 新增 `llm_rank_events_cot` 模板（显式 CoT：
  `thought_process` + `useful_relations`）+ `llm_select_top_n=5` +
  `rerank_top_n=100` + 关候选池（`recall.candidate_pool_size=0`）。
  `SearchExecutorKind.BENCHMARK` 枚举值与 catalog `benchmark` spec 一并删除。
- `RankingOptions` 新增 `llm_select_top_n`（LLM 精排最终挑选事件数，None 时 =
  `top_k`）与 `llm_include_thought_process`（控制 CoT 模板的 `thought_process`
  字段并按 flag 记录到日志）。`llm_prompt_name` 新增合法值 `llm_rank_events_cot`。
  `score_threshold` 字段保留但 ProductionSearchExecutor 不再读取（recall/expand
  阶段已有独立阈值），legacy executors 仍读取。
- `RerankConfig.strategy` 默认值从 `RerankStrategy.MULTI` 改为
  `RerankStrategy.ATOMIC`，`RerankStrategy` 枚举删除 `MULTI` / `MULTI_ES` 成员，
  `MultiConfig` 类删除。原默认值在 MULTI 分支移除后会触发运行时
  "不支持的搜索策略" 错误。

- 新增搜索策略 `pruned_expand_rerank`（`ranking.method="rerank"`，外部 rerank 模型精排）；
  `pruned_expand_llm` 的 `ranking.method` 从 `"rerank"` 改为 `"llm"`（LLM 打分排序）。
  原 `pruned_expand_llm` 的 rerank 行为迁移到 `pruned_expand_rerank`；`pruned_expand_llm`
  不再要求 `RERANK` 能力。
- Search 改为六个显式 Profile：`vector`、`atomic`、`full_expand`、
  `pruned_expand_llm`、`pruned_expand_rerank`、`pruned_expand_rff`。删除旧公共策略名和无类型 `strategy_options`，
  `SearchOptions.strategy` 改为必填，图、排序、召回、选择和输出使用强类型子配置。
  原 `sag_bench_hop` 删除，多跳通过 `full_expand` + `graph.max_hops` 调整。
  `BuiltinSearchStrategy` 枚举成员同步改名：`SAG_ATOMIC→ATOMIC`、`SAG_BENCH→FULL_EXPAND`、
  `SAG_PROD_PRECISE→PRUNED_EXPAND_LLM`、`SAG_PROD_FAST→PRUNED_EXPAND_RFF`，`SAG_BENCH_HOP` 移除。
- 新增实例级 `SearchProfileRegistry/SearchExecutorRegistry`、类型化且带版本的
  `SearchExecutorSpec`、不可变 `SearchExecutionPlan`、统一能力校验与显式 fallback；
  `vector` 已迁移到独立 Executor。注册必须在 Engine 启动前完成，启动校验后目录冻结。
- `pruned_expand_llm`、`pruned_expand_rerank` 与 `pruned_expand_rff` 统一注册到 `production` Executor，旧多通道实现已
  移除。宿主可通过 `DataEngine.register_search_algorithm(...)` 原子提交
  Executor Spec 与 Profile。
- Vector、Atomic、Benchmark 和 Production 使用四个明确 Executor；Pipeline Adapter 与
  Orchestrator 不再包含旧策略分发表或按返回形状猜测的通用分发器。
- `pruned_expand_llm` 默认图扩展 1 跳、LLM 排序、关闭 Selection LLM；
  `pruned_expand_rerank` 默认图扩展 1 跳、Rerank、关闭 Selection LLM；
  `pruned_expand_rff` 默认图扩展 1 跳、使用 RRF，并禁止启用 Selection LLM。
- Search 公共合同删除旧版内嵌的内容/违禁词过滤策略；内容审核改由可选的
  `EngineConfig.guard` provider 和 `SearchAdapter` 装饰器处理。
- `SearchRequest/SearchScope/SearchHit/SearchResult` 合同版本升级为 `2.0`；其他流水线合同
  继续使用 `1.0`。
- Extract 统一为 `strategy="sag_extract"` 和强类型 `ExtractionOptions`；移除
  `strategy_options/test_mode/test_extract`、无效旧配置及请求级 Event/Entity/EventEntity
  向量开关。文档、聊天、录音和父事项使用严格中英文 Prompt 角色与同一响应 Schema。
- 内容 Schema、数量、实体和引用校验失败会把精确原因回注当前 Chunk；默认执行 5 次修复重试
  （加首次生成最多 6 次），与 LLM 传输重试分开统计。
- Extract 改为 Chunk 级重试、来源批次级原子提交。任一 Chunk 或启用的父事项重试耗尽时抛
  `ExtractionBatchFailure`、不调用 Saver，也不返回部分 `EventSetRef`；重提取的旧事项、旧父事项
  和旧向量保持不变。
- `normal/lite` 的 Extract 向量写入集合完全由 storage manifest 派生，调用参数不能关闭必需集合。
- 向量与关系字段统一为 schema v4 合同：`normal` 与 `lite` 两种模式共用
  四个正式向量索引；未配置 embedding 维度时，模型相关索引由首个真实向量推断并惰性创建，
  不再猜测为 1024。Lite 仍写 Entity/SourceChunk 元数据，但不生成 Entity、事项标题和
  SourceChunk embedding，事项内容向量保留，事项-实体向量写入与查询统一截为 128 维；
  因此 Lite 的 `vector` 搜索会明确拒绝或进入请求声明的非向量 fallback。
- 从受管 schema 移除关系表 `event_entity_embedding` 及其重复 embedding 生成链路；宿主中
  已存在的同名遗留表会原样保留并被忽略。两种模式仍以 `sag_schema_meta` 单例标记识别。
- Pipeline 拆为显式 Parse、Chunking、Index、Extract、Search 五阶段，公共 DTO、Options、
  `ChunkSetRef/EventSetRef/SearchResult` 从 `zleap.sag.pipeline` 导入并支持 JSON 交接。
- `DataEngine` 删除 `_last_chunk_ids`；`extract()` 必须接收 `ChunkSetRef` 或
  `PersistedChunkSelector`，`search()` 必须接收带非空 `data_source_ids` 的 `SearchRequest`。
- Search 作用域支持可选 `source_ids/source_types/start_time/end_time`；时间必须带时区并统一为 UTC，
  且作用域在向量/词法后端召回和 `limit` 之前执行。
- Index/Extract 继续分开提交关系和向量数据；内置适配器的向量失败会明确抛错并补偿回滚
  本次关系与向量变更，补偿不完整时使用独立错误码报告。
- 新增必填 `storage_mode="normal" | "lite"`，直接移除关系 schema 中的旧
  `SourceConfig/source_config/source_config_id` 命名，统一为
  `DataSource/data_source/data_source_id`。
- `start()` 在任何建表/写入前执行模式识别和结构合同校验；SQLite 只补缺失整表，
  服务端关系库缺表时要求启动前显式 `init_schema()`，已有表缺字段直接失败。
- normal/lite 共用与宿主一致的关系表和四个向量对象；新增 Conversation/Message 表，
  不包含 participant 或录音模型。模式差异只体现在向量维度和 embedding 写入策略。
- `storage_mode` 不再改写物理路径、ES 索引名或 SQL 向量表名；本地默认仍为
  `./.zleap/sag.db` 与 `./.zleap/lancedb/`，并通过结构扫描拒绝错连另一模式。
- 0.8 使用干净 schema v4，不读取 0.7.1 派生数据；生产由独立 migrator 调用公开
  `init_schema()`，runtime 只校验且不持有 DDL 权限。
- 存储层改为实例级依赖注入：删除进程全局存储 getter、ContextVar 资源作用域、
  运行时存储环境变量桥接以及 Repository 对 Elasticsearch DSL/响应结构的依赖。
- 关系库与向量库可独立组合；默认零基础设施组合为 SQLite + LanceDB，生产可选
  Elasticsearch、pgvector 或 OceanBase Vector。
- 过滤/全量查询的排序下推到各向量后端并在 `limit` 前执行；向量/词法查询不再接受
  `VectorQuery.sort`，避免产生“先截断、后排序”的错误结果。
- 加载配置的 `es_bulk_index_size` 更名为 provider-neutral 的 `vector_batch_size`。

### Added

- 新增持久 operation、数据库 fence、lease/heartbeat、阶段 checkpoint、generation 原子可见性、
  精确重放、可恢复删除、有界维护和稳定分页；这些状态由 SAG 自己管理，不再由宿主私有桥接实现。

- 新增可替换的 `zleap.sag.guard.ContentGuard` 协议、`GuardPolicy`、provider 注册表与
  `GuardedSearchAdapter`。引擎默认关闭；显式 `GuardConfig()` 启用内置 ToolGood.Words，
  支持 query 前置拦截、event/chunk 与 graph event 节点批量审核、结果/路径清理、请求级
  `SearchOptions.guard=False` 跳过、超时及 fail-open/fail-closed 策略。
- 新增 `summary` optional extra（`sumy[chinese]`）。`enable_article_summary=True` 时延迟导入、
  无运行时 NLTK 下载，并按 `source_version` 缓存抽取式全文摘要。
- 新增统一 Prompt Composer、代码生成的 canonical Extraction Schema、父事项生成和提取统计。
- 生产搜索图谱收集收敛进 `GraphCollector`（`modules/search/graph.py`）：算法侧只面对
  `record_*` 记录接口与一次 `build`；`return_graph=False` 时整体旁路（不建 Tracker、
  不记录节点/边、不做路径分析），输出合同不变。
- `return_type="chunk"` 时生产搜索图谱以返回 chunk 为锚定节点：新增 `type="chunk"`
  节点与 `event→chunk`（事项派生）/ `query→chunk`（无事项兜底）边；路径结果统一放在
  `SearchResult.paths: PathAnalysisResult | None`，最短、最长、候选路径和按深度节点都以
  `chunk_id` 为键。`GraphNode` 增加 `chunk_id` 字段与 `"chunk"` 类型枚举；
  `return_graph=False` 时仍整体旁路，合同结构不变。
- `SearchOutputOptions` 新增 `include_chunk` / `include_event` 两个开关（默认 `False`）。
  `include_chunk=True` 仅在 `return_type="event"` 时生效，每个 event hit 附带来源
  chunk 详情；`include_event=True` 仅在 `return_type="chunk"` 时生效，每个 chunk hit
  附带关联 event 详情。不匹配的组合（如 event 路由 + `include_event=True`）触发
  `SearchOptions` 校验错误。
- `SearchHit` 新增三个字段：顶层 `chunk_id`（event 路由下填来源 chunk，chunk 路由下为
  `None`）、`chunk: tuple[SearchChunkRef, ...]`（`include_chunk` 时填充）、
  `event: tuple[SearchEventRef, ...]`（`include_event` 时填充）。新增只读子模型
  `SearchChunkRef(chunk_id/heading/content)` 与 `SearchEventRef(event_id/title/summary/content)`，
  字段命名对齐数据源（chunk 用 `heading`，event 用 `title`）。所有新字段缺省值向后兼容。
- `EventVectorRepository` 新增 `get_events_by_chunk_ids`：复用 `event_vectors_wide`
  已声明的 `chunk_id` keyword field，走 `Filter.one_of("chunk_id", ...)` 纯过滤反查，
  自带 scope 过滤、limit 放大（每 chunk 预留 20 个 event 扇出）与 `source_includes`
  投影；LanceDB / pgvector / ES 三 backend 均可用，无需新 capability。
- `pruned_expand_llm` profile 的 LLM 排序默认模板从 `llm_rank_events` 切到
  `select_useful_relations_local`（返回 `useful_relations` 数组的旧版"选有用关系"契约）；
  `ProductionSearchExecutor` 兜底默认模板同步切换。其他模板（`llm_rank_events` /
  `llm_rank_events_cot`）可通过 `RankingOptions.llm_prompt_name` 显式选用。

### Fixed

- 向量批量写入只重试失败 ID，避免已成功记录被重复写入；关系提交失败时不启动向量同步，
  内置 Index/Extract 的向量同步失败时恢复关系与向量快照并返回明确失败信息。
- 拒绝用同一 `source_id` 覆盖另一 `data_source_id` 的来源；替换来源时同步清理旧 Chunk/Event
  向量，任一删除失败均触发补偿回滚。
- `FAIL_FAST` Runner 重新抛出阶段异常，不再把失败包装成看似成功的 `PipelineRunResult`。
- 引擎启动失败与关闭时均按“向量 → 关系”释放各自资源，并保证向量关闭异常不会跳过关系池释放。

## [0.7.1] - 2026-07-07

### Added
- **自定义实体类型(init 时幂等追加)**:`EngineConfig(entity_types=["contract", ...])`(字符串或
  `EntityTypeConfig(type=, name=, description=)`)。schema 初始化时**逐个按 type 名播种**:已存在
  跳过、只加新的("只有新的才可以")。内建默认集仍在库为空时自动播种,不与生产已有集冲突。
- **真机多后端集成测试**(`tests/integration/test_backends.py`):同一条 ingest→extract→search
  管线参数化跑 zero-infra / MySQL+ES / PostgreSQL+pgvector / OceanBase,自动读根 `.env`、按后端
  TCP 可达性 skip。`make test-integration` 一键真机验证(默认连接对齐 docker-compose)。

### Fixed
- 集成测试 conftest 仍用已移除的 `SAG_*` 环境变量名,导致配好也整体 skip;改为当前扁平命名并
  自动载入 `.env`。
- 发布 CI:`publish.yml` 显式声明 `permissions` 撤销了默认 `contents:read`,checkout 报
  "Repository not found";补回权限。

### 说明
- `multi` 检索经 LanceDB / pgvector 双后端真机复核**行为正常**(中/英 query 均可召回);纯 `vector`
  策略在跨语言短查询下可能空召回(chunk 级 cosine + min_score 阈值,属检索特性,atomic/multi 靠
  实体/事件图遍历不受影响)。

## [0.7.0] - 2026-07-06

生产可用化梳理:配置契约标准化、示例/一键基础设施、离线端到端证明、文档与包元数据完善。

### Changed (BREAKING)
- **`from_env()` 环境变量改为标准/扁平命名,去 `SAG_` 前缀(无兼容)**:密钥/端点用生态通用名
  `OPENAI_API_KEY` / `OPENAI_BASE_URL`,模型 `LLM_MODEL` / `EMBEDDING_MODEL`,存储
  `VECTOR_PROVIDER` / `RELATIONAL_PROVIDER` / `DATA_DIR` / `DB_*` / `ES_HOSTS` / `RERANK_*` /
  `LANGUAGE` / `LOG_LEVEL`。旧 `SAG_LLM__API_KEY` 等一律移除。完整表见 `.env.example` 与 README。

### Added
- **配置一致性校验**:`vector_provider` 与关系库不自洽(pgvector↔postgres、oceanbase↔oceanbase、
  es↔es.hosts)在构造期抛 `ConfigError`(带可执行提示),不再深处运行时报错。
- **Embedding→LLM 凭据回退真正实现**:`EmbeddingConfig` 未单独配 api_key/base_url 时回退 LLM 值
  (此前仅文档声明未实现)。
- **可运行示例**(`packages/sag/examples/`):`01_quickstart.py`(零基础设施)、
  `02_production_backends.py`(MySQL+ES;pgvector/oceanbase 单库变体)、`03_from_env.py` + 样例语料。
- **一键本地后端**:根 `docker-compose.yml`(mysql/es/pgvector/oceanbase + healthcheck)、
  `.env.example`、`make up` / `make down` / `make quickstart`。
- **离线端到端证明测试**:桩替换 embedding/LLM,在 LanceDB+SQLite 上跑通 `ingest→extract→search`,
  CI 无需 key/网络——默认管线"功能可用"的可复现证据。
- **默认实体类型开箱播种**:schema 初始化时幂等播种一组通用实体类型(person/organization/location/
  product/event/time/concept/work/technology/metric,`is_default=True`,仅当库中无默认类型时插入)。
  此前全新库无默认类型 → LLM 抽出的实体被全部按"无效类型"丢弃、实体图为空;现真机验证一篇文档即可
  落库 23 个正确分型的实体。

### Fixed
- **Elasticsearch 检索开箱即用(显式索引映射)**:此前 ES 索引依赖动态映射,`source_config_id`
  等被映射为 `text`(分词),导致按数据源的 `term` 过滤匹配不到 UUID → **所有带过滤的检索恒空**。
  现首次写入某索引时按 `index_schemas` 建显式映射(id/keyword 字段→`keyword`,向量→`dense_vector`
  维度按数据推断,文本→`text`),使 kNN + 过滤开箱可用。真机验证:MySQL+ES 全 3 策略端到端跑通。
  另:真机验证 **OceanBase 单库(SQL+向量)** 在 OB CE v4.4.2.1 上 relational 图 + HNSW 向量 ANN
  全链路跑通(此前 OB 向量后端仅单测,未真机验证)。
- **抽取不再因单个越界实体类型整块失败**:实体类型仅作 prompt 指引传给 LLM,不再注入为结构化输出的
  严格 JSON schema enum——开放词表 LLM 偶发的集外类型(如 'action')此前会使整条校验失败并重试至上限、
  整篇抽取丢失;现由 parser 对越界实体逐个软过滤(不中断),真机抽取耗时也从 ~29s(含重试)降到 ~13s。
- 4 个仓库方法曾硬编码 ES 原生 `["hits"]["hits"]` 形状,现改用统一返回形状,在
  LanceDB/pgvector/oceanbase 后端上也可用(此前仅 ES;虽不在 DataEngine 路径上,消除潜在地雷)。
- `BaseRepository.bulk_index` 委托 store 的 `bulk_index`,不再直接依赖 elasticsearch async_bulk。
- 包元数据:补 `Repository`/`Documentation`/`Changelog` 链接;`.zleap/` 纳入 .gitignore;
  修正 README 引用不存在的样例文件名。

## [0.6.0] - 2026-07-06

### Added
- **OceanBase 向量后端(单库 SQL + 向量)**:`vector_provider="oceanbase"` 复用同一 OceanBase
  实例(需 `db_provider="oceanbase"`)同时承载关系图与向量,零额外服务——对齐 pgvector 的单库模式。
  `OceanBaseVectorStore` 实现 ES 客户端方法面(repositories 无改动):向量列自动建为 `VECTOR(N)`
  (维度按首个向量推断)+ HNSW cosine 索引,kNN 走 `cosine_distance(col, '[...]') ORDER BY … APPROXIMATE`
  (ANN),ES filter_query→SQL WHERE(term/terms/bool/range/exists/must_not/should),`_id`→主键。
  租户未配 `ob_vector_memory_limit_percentage` 时索引创建失败 → **自动降级精确检索**(带告警),功能仍可用。
  能力:`VECTOR_KNN` + `FILTERED_KNN`(词法为 LIKE 降级,不声明 `LEXICAL_SEARCH`,故 `multi_es` 被
  capability 校验拒绝,与 pgvector 一致)。前置:**OceanBase V4.3.3+**(MySQL 模式)。
  - **验证**:SQL 生成(建表/索引/upsert/kNN/filter 翻译)以纯函数单测全覆盖(免真机);
    **端到端(建表→写入→APPROXIMATE 检索)待真机 OceanBase V4.3.3+(含向量索引租户配置)验证。**

## [0.5.0] - 2026-07-06

轻量默认栈(对标 cognee 的"零基础设施启动"):`pip install zleap-sag` + `EngineConfig(llm=..., embedding=...)`
即可本地零服务运行(SQLite + LanceDB,落盘 `./.zleap/`)。MySQL/Elasticsearch 降级为可选 extra。

### Added
- **LanceDB 本地嵌入式向量后端**(默认):`vector_provider="lancedb"`,自带 tantivy **BM25** 全文检索,
  故 `multi_es` 策略在本地也可用。`LanceDBStore` 实现 ES 客户端方法面(repositories 无改动),
  表按首批文档自动建(向量列维度按数据推断),ES DSL→DataFusion WHERE(term/terms/bool/range/exists/
  must_not/should),`multi_match` 字段权重与嵌套 `match` 均正确处理。14 个嵌入式单测(免真机)。
- **零基础设施默认**:`EngineConfig(llm=..., embedding=...)` 单独即可 start——`_derive_relational`
  默认本地 SQLite、`vector_provider` 默认 `lancedb`;新增 `data_dir`(默认 `./.zleap`),SQLite 库与
  LanceDB 目录由此派生。`start()` 自动建目录、重置陈旧全局连接、并为 SQLite 自动建表(无需手动 `init_schema()`)。
- **`multi_es` 能力校验**:向量后端不支持真 BM25(如 pgvector 仅 ILIKE 降级)时,`search(strategy="multi_es")`
  显式抛 `MissingCapabilityError`(而非静默降级)。pgvector 适配器纳入 registry。
- **extras**:`[es]`(elasticsearch)、`[mysql]`(aiomysql+cryptography)、`[all]`(聚合)。

### Changed (BREAKING)
- **默认存储栈由 MySQL+ES 改为 SQLite+LanceDB**。依赖生产后端者需显式安装:
  `pip install "zleap-sag[mysql,es]"` 并设 `vector_provider="es"` / `mysql=MySQLConfig(...)`。
- **`elasticsearch` / `elasticsearch-dsl` / `aiomysql` 移出核心依赖**(→ `[es]` / `[mysql]` extra)。
  `DataEngine.start()` 的默认(lancedb+sqlite)导入链不再触及这些包(子进程屏蔽测试守卫)。
- 移除 `core/storage/documents/` 的 elasticsearch_dsl Document 类再导出(从未 `.init()`,仅声明模板);
  字段信息迁至 `core/storage/index_schemas.py`。repositories 的 `Q`/`Search` 改用内置 `core/storage/query.py`
  shim(输出与 elasticsearch_dsl 逐例对拍一致)。

### Fixed
- **Windows 导入崩溃**:`utils/time.py` 顶层 `ZoneInfo("Asia/Shanghai")` 在无 IANA tzdata 的 Windows 上
  抛 `ZoneInfoNotFoundError`;`tzdata` 纳入核心依赖(真实用户反馈)。
- **容器忽略 `vector_provider`**:`core/resources.py::_provider` 读的是不存在的 `config.vector`,导致
  `build_container` 恒建 ESVectorStore;改为读 `vector_provider`。

### Roadmap(下一步,未包含在本版本)
- **M2 dataset 作用域泛化**:一引擎多数据源、跨源检索、`owner`/`scope` 字段——为 `zleap-memo` 记忆层铺底。
- **M4 pipeline 抽象公共化**:把 load/extract 内部流程整理为可组合、用户可扩展的 Task/pipeline。
- **Serving/分发**:MCP server、FastAPI 服务模式、Docker、`skill.md`、docs 站。

## [0.4.0] - 2026-07-03

### Changed (BREAKING)
- **导入命名空间迁移**:`zleap_sag` → **`zleap.sag`**(PEP 420 原生命名空间)。
  `from zleap import sag` / `from zleap.sag import DataEngine, EngineConfig, SagError`。
  分发名仍为 `zleap-sag`;无 `zleap_sag` 兼容 shim(干净切换)。`SAG_` 环境变量前缀不变。
- **仓库改为 monorepo**(uv workspace):包落 `packages/sag/`,`src/zleap/sag/`;
  为未来 `zleap-agent`/`zleap-memo` 等**独立、无耦合**的同命名空间包铺底座(各包独立版本/依赖/发布)。
- 验证:干净 venv `from zleap import sag` 可用、`import zleap.agent` 干净失败;`make verify` 全绿;
  MySQL+ES 集成回归通过(pgvector/PG/OceanBase 逻辑未变)。

## [0.3.0] - 2026-07-02

工程能力升级(对标 cognee):可适配后端骨架、DI 资源容器、Alembic 迁移、启动健康检查、
链路灵活化。MySQL+ES 现网路径**行为零回归**,并首次经真机(MySQL+ES+LLM+Embedding)端到端验证。

### Added
- **向量库可切换(Elasticsearch / pgvector)**:`vector_provider="pgvector"` 让整套引擎跑在**单个
  PostgreSQL**(关系 + 向量,零 ES)。`PgVectorStore` 实现 ES 客户端方法面(repositories 无改动),
  表按文档自动建(float 列表→`vector(N)`+HNSW cosine 索引),ES filter_query→SQL WHERE,match→ILIKE。
  **真机验证**:全 4 策略(vector/atomic/multi/multi_es)在 PostgreSQL+pgvector 单库跑通。extras:`[postgres]`。
- **OceanBase 关系后端**(MySQL 协议兼容,`provider="oceanbase"`,复用 aiomysql 驱动/mysql 方言)。
  **活体真机验证**:在 **OceanBase CE v4.4.2.1** 实例上,`ingest→extract→search`(全 4 策略)全链路跑通;
  `create_all`(LONGTEXT/MEDIUMTEXT/VARBINARY 经 with_variant)+ ORM + 查询在 OB MySQL 模式均正常。
- **关系库可切换(MySQL / PostgreSQL / SQLite)**:`RelationalConfig(provider=...)` 配置驱动、无硬编码;
  schema 经 `with_variant` 可移植(MySQL DDL 逐字节不变,由快照守卫)+ 全局唯一索引名;`db.base` 按方言
  建引擎(PG `server_settings` 时区 / SQLite 外键 PRAGMA)。**真机验证**:`create_all` 三方言均通过,
  `ingest→extract→search` 在 **MySQL+ES 与 PostgreSQL+ES** 两套后端各自跑通;Alembic 基线跨方言可迁移。
  向后兼容:`mysql=MySQLConfig(...)` 自动映射为 `relational(provider="mysql")`。extras:`[postgres]`/`[sqlite]`。
- **后端适配器层**(`core/adapters/`):LLM/Embedding/Rerank/VectorStore/RelationalStore 接口 +
  能力模型(`Capability`,如 BM25/`supports_lexical`)+ provider 工厂注册表(`create_*`/`register`,
  对齐 cognee `create_*_engine`)。默认适配器包装现有 OpenAI/ES/SQLAlchemy 客户端,惰性、行为不变。
- **DI 资源容器**(`core/resources.py`):`ResourceContainer` + `ContextVar` 单一事实来源解析
  (默认容器=现网 MySQL+ES,无裸全局回退);`DataEngine` 构建并持有容器,暴露 `.resources`。
- **Alembic 迁移**(`migrations/`):首条迁移=当前 schema;已验证 fresh upgrade / 升降级往返 /
  对现网库 `stamp head` 无损纳管。`SAG_DB_URL` 覆盖连接串。
- **启动健康检查(fail-fast)**:`DataEngine.start()` 预检关系库/向量库连通性,失败给明确错误并
  干净回滚(不泄漏 ContextVar、不留半初始化);可 `DataEngine(cfg, health_check=False)` 关闭。
- **`DataEngine.chunk()`**:只切不存/传字符串的纯 CPU 分块入口(无需 start、无 DB/ES/LLM)。
- **litellm 多 provider LLM(可选,对齐 cognee)**:`LLMConfig(provider="litellm")` 切换到 litellm
  客户端(OpenAI/Anthropic/本地等统一入口);默认仍 `openai`(零回归)。需 `pip install zleap-sag[litellm]`。
  已真机验证:extract/search 走 litellm→302.ai 全链路通过。
- 集成冒烟测(`tests/integration/`)+ MySQL DDL 零变更快照守卫(`tests/unit/`)。

### Changed
- `db.base.init_database()` 默认**不再删表**;drop+重建需显式 `allow_drop=True`(仅限开发)。生产用 Alembic。
- 新增门面/适配器代码纳入严格 lint/type(`core/adapters`、`core/resources`);逐步收窄 vendored 排除范围。

### Fixed
- **ES 搜索健壮性**:查询尚未创建的索引(如稀疏数据下的 `entity_vectors`)不再抛 404 崩溃,
  改为优雅返回空结果(`vector_search`/`search` 均修复)。
- wheel 构建:移除与 hatchling 自动打包冲突的 `prompts/` `force-include`(路径重复)。
- mypy:`_bootstrap` 向 `PromptManager` 传 `Path` 而非 `str`。

## [Unreleased]

### Added
- src-layout 包骨架与规范 `pyproject.toml`(hatchling 后端,动态版本)。
- 公开 API:`DataEngine`(ingest/extract/search + `init_schema` 幂等建表)、注入式 `EngineConfig`
  (含 `from_env`,`SAG_` 前缀标准环境加载)、解耦结果模型、统一异常基类 `SagError`。
- `py.typed`、Makefile(`make verify`)、CI、pre-commit、测试目录骨架。

### Changed
- 迁入核心 `core/db/modules/models/utils` + `prompts/`(原 `pipeline/*`,import 前缀机械改名)。
- `DataEngine` 直接编排 load/extract/search;旧 `pipelineEngine`/`orchestrator` 已内联并删除。
- `_bootstrap` 适配:`apply_config_to_env`(配置→环境)、`warmup_prompts`、`close_core_resources`。
- 运行时依赖按核心实际 import 校准(补 `aiohttp`/`numpy`/`elasticsearch-dsl`/`tiktoken`,删 dead `query` extra)。
- 质量门:vendored 核心按 `extend-exclude` 暂不纳入严格 lint/type,新增门面层严格把关。
- 异常基类 `pipelineError` → `SagError`。

### Known limitations
- 单实例 / 进程级配置(全局连接复用);多配置隔离待依赖注入(v0.2)。

### TODO
- 真机验证(3.11 venv);集成冒烟测(`ingest→extract→search`)。

## [0.1.0] - 未发布
- 初始骨架。
