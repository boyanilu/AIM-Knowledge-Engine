# 在 AIM Knowledge Base 中验证引擎替换

平台使用本仓库构建的 `aimlab-sag`，导入路径为 `aimlab.sag`。迁移独立调用方时，同步更新依赖、Python 导入、动态导入和发行包元数据查询。AIM 引擎从 0.0.1 开始独立编号。旧包的版本号仅用于追溯上游基线，迁移时请同时核对发行名、版本和来源。

## 版本对应与公开接口

引擎、AIM Knowledge Base 产品和 DSH 插件各自编号。平台升级引擎时，API、桌面后端和 DSH embedded 必须使用相同的引擎版本、源码提交与归档 SHA-256。桌面后端复用 API 的锁文件，DSH 的开发目录和随包目录各有一份锁文件。DSH local 通过平台接口访问知识库。

| 平台版本或提交 | 引擎发行包 | 来源 |
| --- | --- | --- |
| `v0.0.7` | `zleap-sag 0.15.0` | 上游发行包 |
| `a39d574` | `aimlab-sag 0.0.1` | `81624d1` |
| `0e144aa` | `aimlab-sag 0.0.2` | `1ea1a00` |
| [平台集成 PR #94](https://github.com/boyanilu/AIM-Knowledge-Base/pull/94) | `aimlab-sag 0.1.0` | 以该 PR 中三份锁文件的提交及 SHA-256 为准 |

表中的开发提交只代表该次集成。部署时以同一平台提交的锁文件为准。每次更新归档都要运行平台的 `tests/test_dependency_policy.py`，并验证 DSH 启动握手和实际安装包。

从 `0.1.0` 起，在引擎的 `0.x` 系列中，公开接口不兼容时提高次版本号，在[版本记录](../CHANGELOG.md)说明调用方改法。兼容的修复和新增能力提高修订号。产品或插件单独发版时无需变更引擎版本。

公开入口包括 `aimlab.sag` 以及以下模块导出的接口。模块内部实现、私有成员、ORM 表和物理索引均不属于兼容承诺。

| 入口（相对 `aimlab.sag`） | 责任 |
| --- | --- |
| 顶层、`config`、`exceptions`、`operations` | 引擎和共享运行时、配置、错误、操作与回执 |
| `core.adapters`、`storage` | 后端协议、实例注册、批量读写、维度与世代管理 |
| `pipeline`、`multimodal` | 解析和向量输入、图片指纹与图片索引 |
| `readers`、`partitions`、`vector_rebuild` | 发布范围读取、分区快照与导入、可恢复的重建 |

从 `0.0.2` 升级时，先停止共享存储的 API、Worker 和 embedded 进程并备份。不要让两个版本同时读取同一 LanceDB 全文索引。首次词法检索会按列重建旧索引，无需重新计算已有正文向量。旧 ES 和 OceanBase 试用库请保留原库，在新库重建并验证图文检索后再切换。回退时恢复配套代码、锁和同一时点的数据。自定义向量适配器请按[版本记录](../CHANGELOG.md)补全协议。

## 使用平台锁定的引擎

使用已接入 `aimlab.sag` 的 [AIM Knowledge Base](https://github.com/boyanilu/AIM-Knowledge-Base) 隔离副本。平台通过源码归档 URL 固定本仓库的完整提交哈希，用 SHA-256 校验归档内容。请保留同一平台提交的 `apps/api/pyproject.toml` 和 `apps/api/uv.lock`。在副本的 `apps/api` 下执行以下命令。

```sh
uv lock --check
uv sync --frozen --python 3.12 --extra dev --extra postgres
uv pip check
uv run --no-sync python -c "import aimlab.sag as sag; from importlib.metadata import distribution; d = distribution('aimlab-sag'); print(d.version, sag.__file__, d.read_text('direct_url.json'))"
```

核对安装路径、归档 URL 中的提交和锁文件中的 SHA-256。使用 SQLite 和 LanceDB 时可省略 `--extra postgres`。打包桌面端时按平台构建说明启用 `--extra desktop`。

## 旧库和回退

这次包名迁移保留 `SAG_` 配置、表结构和向量格式。使用原存储位置、相同模型与向量维度时，无需因包名变化重建索引。独立引擎的默认目录仍为 `./.zleap/`，平台继续使用自己的数据目录。请在隔离副本中验证升级，保持原库和备份完整。

回退时一并恢复原平台代码、依赖声明和锁文件，按原有 extras 执行 `uv sync --frozen` 并重新检查来源。只替换 Python 包会导致导入路径不匹配。若还进行了其他数据迁移，请使用与原平台匹配的备份。

## 图片向量升级

从 `0.0.2` 起，`aimlab.sag.multimodal` 维护图文请求、输入指纹及独立的 `document_images` 表。平台继续负责原图文件、访问权限、文档发布和恢复任务。

- 本地模式直接打开原 LanceDB 表。图片、提示文本、模型和端点等输入一致时可复用原指纹。缺少指纹的旧行仍可检索，重建时须重新确认输入。
- 使用 pgvector 的平台在恢复任务前，将当前向量代的旧 LanceDB 图片表复制到该代的向量数据库。独立应用应先调用 `ImageIndex.open(config.vector).migrate_lance(lance_dir)`，再开始写入。`lance_dir` 是包含 `document_images.lance` 的目录。不要预先创建空表。
- 复制使用数据库事务和事务级锁，保留原始 float32 分量、来源、发布 URL 和指纹，不请求模型。并行启动时只有一个事务执行复制。表存在即表示已初始化，清空后重启也不会从旧文件恢复已删除的图片。若遇到冲突或损坏，事务回滚，修复旧数据后可以重试。
- 向量按实际维度存入 `vector(n)`。超过 2000 维的向量使用精确余弦检索。带信源或版本限制的查询在授权集合中排序，避免其他版本挤占候选名额。

升级前停止旧进程写入，备份数据库、向量目录和附件。启动时挂载原数据目录，并确保数据库已安装 pgvector 且当前用户有建表权限。复制成功后，新增图片只写入选定的后端。旧 LanceDB 文件不会同步后续写入。回退应恢复同一时点的代码和数据备份。

可在下文的独立测试实例上运行 `uv run --no-sync python -m pytest -q tests/integration/test_postgres_images.py`，覆盖旧表复制、并发重试、删除和版本隔离。测试用户必须有创建临时数据库的权限。

## 图谱查询索引与 MySQL 旧库

`DataEngine.init_schema()` 在关系库校验成功后尝试补建四个普通图谱索引。SQLite 和 PostgreSQL 还会创建两个时间表达式索引。这些索引不影响 schema 版本或兼容性检查，`start()` 不负责补建。已有索引会保留。

在 MySQL 8.0.39 上，旧版平台创建的时间表达式索引可能让 `start_time` 为空的事件写入失败，报错 3751。升级前在目标 MySQL 8.0 库中执行以下只读检查。SQLAlchemy 反射可能把表达式误读为普通列。

```sql
SELECT DATABASE(), VERSION();
SELECT INDEX_NAME, SEQ_IN_INDEX, COLUMN_NAME, EXPRESSION, NON_UNIQUE, INDEX_TYPE
FROM INFORMATION_SCHEMA.STATISTICS
WHERE TABLE_SCHEMA = DATABASE()
  AND TABLE_NAME = 'source_event'
  AND INDEX_NAME IN (
    'idx_universe_event_effective_timeline',
    'idx_universe_event_category_effective_timeline'
  )
ORDER BY INDEX_NAME, SEQ_IN_INDEX;
SHOW CREATE TABLE source_event;
```

两个候选对象均为非唯一 BTREE 索引。按 `SEQ_IN_INDEX` 核对每一项，函数项的 `COLUMN_NAME` 应为空，`EXPRESSION` 应为 `COALESCE(start_time, created_time)`。

| 索引名 | 各项顺序 |
| --- | --- |
| `idx_universe_event_effective_timeline` | `data_source_id`、函数项、`id` |
| `idx_universe_event_category_effective_timeline` | `data_source_id`、`category`、函数项、`id` |

若无匹配则无需处理。若发现候选索引，先核实创建来源，在隔离副本上验证恢复及写入。升级时停止旧平台写入，备份数据与索引定义。由管理员在维护窗口逐个确认并移除旧平台创建的匹配索引，保留同名但结构不同或来源不明的对象。MySQL 索引 DDL 会隐式提交。重新运行只读检查，启动新版本后验证含空开始时间的事件写入及时间线读取。回退旧平台前评估其重新创建索引的影响。

## 试装本地 wheel

在引擎仓库根目录运行 `uv build --no-sources`。在已按上文同步的知识库副本中，将以下路径替换为实际 wheel 路径。

```sh
uv pip install --no-deps --reinstall /path/to/aimlab_sag-0.1.0-py3-none-any.whl
uv pip check
```

试装后使用 `uv run --no-sync` 或直接调用该环境的 Python。恢复平台锁定的来源时，重新执行上面的同步命令。

## 复验

**SQLite 回执时间。** 官方 0.15.0 和本仓库都可能在提交事务前生成处理或删除回执。若提交恰好跨秒，首次回执的 `updated_at` 可能早于落库时间。验证幂等性时，先用 `get_operation_status` 读取已提交状态，核对首次回执的其余字段，再将重放回执与已提交状态逐字段比较，包括 `updated_at`。

从引擎仓库根目录，用已安装候选 wheel 的 Python 执行以下检查。脚本会校验安装元数据、许可声明和依赖约束，比较包内文件和 `src/aimlab/sag`，并解析指定 API 源码中的 SAG 导入。它用预先生成的向量在临时 SQLite 和 LanceDB 库验证写入、重开、限定范围召回和分区删除，不启动应用或调用模型。

```sh
python -I scripts/check_install.py --aim-api /path/to/AIM-Knowledge-Base/apps/api
```

在知识库副本的 `apps/api` 中可先运行这几项离线回归。

```sh
uv run --no-sync python -X utf8 -m pytest -q tests/test_document_durable_processing.py tests/test_spreadsheet_ingestion.py tests/test_jev_engine_integration.py tests/test_knowledge_bundle_images.py tests/test_source_version_engine.py
```

在引擎仓库运行跨版本测试时，按 [CI](../.github/workflows/ci.yml) 下载官方 wheel，将 `SAG_UPSTREAM_WHEEL` 指向该文件，执行 `uv run --no-sync python -X utf8 -m pytest -q tests/integration/test_wheel_upgrade.py`。测试先校验官方 wheel 的 SHA-256，再用独立 Python 进程创建 SQLite 和 LanceDB 数据。候选引擎分别重放已完成的操作、恢复在 `extract_prepared` 中断的操作，检查任务回执、是否重复抽取，并比对以下四种检索结果中的 ID、内容、顺序、分数和图谱。模型服务只监听本机回环地址，按固定规则返回结果。

| AIM 检索配置 | SAG 策略 |
| --- | --- |
| `vector` | `vector` |
| `multi` | `full_expand` |
| `multi_es_fast` | `pruned_expand_rff` |
| `multi_jev` | `pruned_expand_jev` |

**pgvector 的向量维度。** 在 [pgvector 的 HNSW 维度上限](https://github.com/pgvector/pgvector#hnsw)内，最多 2,000 维的 `vector` 列继续创建和校验余弦索引。更宽的向量（如 AIM 的 2,560 维）保留原有浮点精度和余弦分数，使用精确扫描。数据量较大时查询可能更慢。字段和维度校验对两种情况都生效。

**存储后端会影响可用策略。** 默认 LanceDB 支持上述四种策略。单独的 pgvector 缺少 BM25 能力，官方 0.15.0 和本仓库均可执行 `vector`。其余三种默认策略在引擎层都会返回 `missing_search_capability:lexical_search`，包括可能需要实体名词法召回的 `full_expand`。平台开启 `search_fallback_vector` 时，`multi` 遇到该错误可回退到 `vector`。`multi_es_fast` 会按可用配置回退，`multi_jev` 会拒绝执行。排查时应同时检查实际存储、`requested_strategy`、`effective_strategy` 和 `fallback_used`。

CI 在独立的 PostgreSQL 16 服务中为升级测试新建 `sag_upgrade` 数据库、启用 `vector` 扩展，并通过 `SAG_UPGRADE_PG_PORT` 指定本机端口。该测试会建表和写入数据，只使用一次性实例。未设置端口时仍会运行 SQLite 和 LanceDB 的跨版本用例。

单独验证引擎时，可在新的虚拟环境运行 `uv pip install -c tests/aim-constraints.txt -e ".[dev]"`。[约束文件](../tests/aim-constraints.txt) 只固定引擎默认依赖、PostgreSQL 驱动和 PyArrow。知识库自身应保留原有 extras。其锁文件使用 pandas 3，直接给知识库添加引擎 `dev` 或 `tables` 会引入 `pandas<3` 约束。

## 核对基线

| 对象 | SHA-256 |
| --- | --- |
| 官方源码包 | `3df4af4018f5b2dcf422a1d9c9734ef7f6c725e25c0c23e219700c27c397d0e9` |
| 官方 wheel | `089b69aad011b2feade9cd3f382149e3d539d1830574df990e3b235a4c791a10` |

初始导入 `fee55b4` 的 345 个文件与官方源码包一致。当前引擎保留 `tokenizers<1` 约束和[Windows 盘符路径限制](windows-image-paths.md)。

### 更名之前的验证记录

以下结果来自仍使用上游包名的引擎提交 `95c186c`。当时在两个 AIM 提交的隔离副本中，API 和 Agent 使用的 29 个 SAG 模块、104 个导入名称均可解析。Windows 上对同一组 24 个测试文件分别安装官方包和候选包，逐项核对测试名和结果。当前命名空间的兼容性请按上面的步骤复验。

| AIM 提交 | 官方包 | 本仓库 | 覆盖内容 |
| --- | ---: | ---: | --- |
| `6041b45` | 432 通过 | 432 通过，Git 安装 | 文档处理、恢复、发布、表格、图片向量、知识包、JEV 检索及来源隔离等 |
| `76ba32d` | 434 通过 | 434 通过，wheel 安装 | 同组测试，含新增图片用例 |

在 `76ba32d` 的 Linux 副本中还运行了文档进程重启测试，共 433 项通过，5 项 Windows 专属用例和 1 项需独立 PostgreSQL 的用例跳过。随后用临时 PostgreSQL 16 和 pgvector 单独运行了首次建库及 4 项文档恢复测试，全部通过，包含先前跳过的 PostgreSQL 进程重启测试。Windows 桌面后端使用 Git 版引擎完成 PyInstaller 打包，启动、数据目录、图片能力、DSH 发现和正常退出检查均通过。

上述验证使用临时存储和固定模型响应。模型服务本身的质量、外部服务配置和实际业务数据仍需在各自的部署环境中评估。
