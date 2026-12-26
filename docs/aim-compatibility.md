# 在 AIM Knowledge Base 中验证引擎替换

当前基线是 `zleap-sag==0.15.0`。发行名、`zleap.sag` 命名空间、版本字符串和 `postgres` extra 都保留。桌面打包脚本会逐字比较安装版本与 API 声明，不能仅靠版本号判断加载了哪个来源。

## 固定 Git 来源

在知识库的**隔离副本**中使用原有的 `apps/api/uv.lock`。保留 `apps/api/pyproject.toml` 的默认依赖和 PostgreSQL 可选依赖，在 `[tool.uv.sources]` 中加一项。已有该表时只添加键值。以下提交经过实际 Git 安装验证。

```toml
[tool.uv.sources]
zleap-sag = { git = "https://github.com/boyanilu/AIM-Knowledge-Engine.git", rev = "95c186cb9db24681f2f5228a3ba6ff3a88fd97c0" }
```

在副本的 `apps/api` 下执行以下命令。第一次同步会更新副本中的锁文件。引擎仓库已公开，接入时应固定到经过验证的完整提交哈希。

```sh
uv sync --python 3.12 --extra dev --extra postgres
uv lock --check
uv pip check
uv run --no-sync python -c "from importlib.metadata import distribution; d = distribution('zleap-sag'); print(d.version, d.read_text('direct_url.json'))"
```

核对 `direct_url.json` 的 `vcs_info.commit_id` 和锁文件中的 `git` 来源。核对其他包版本未意外变化，再用 `uv sync --frozen` 复现。打包桌面端时按知识库的构建说明额外启用 `desktop`。

如要回退，恢复副本中原来的依赖声明和锁文件，按原有 extras 执行 `uv sync --frozen`，重新检查安装来源。测试使用临时数据，不在已有库上试验升级或回退。

## 本地 wheel 与 Docker

在引擎仓库根目录运行 `uv build --no-sources`。如需离线试装，先在知识库副本里同步原有环境，再把下列命令中的路径替换为实际 wheel 路径。

```sh
uv pip install --no-deps --reinstall /path/to/zleap_sag-0.15.0-py3-none-any.whl
uv pip check
```

试装后运行 `uv run --no-sync` 或直接调用该环境的 Python。普通 `uv sync` 会按锁文件重新选择来源。

在本次验证的知识库版本中，API Dockerfile 使用 pip 读取依赖列表，无法应用 `[tool.uv.sources]`。构建镜像时应把 wheel 放入构建上下文，并在安装业务依赖后显式安装此 wheel，或在 pip 的依赖列表中指定该 wheel。即使包名与版本相同，也要在镜像中核对安装来源。

## 复验

**SQLite 回执时间。** 官方 0.15.0 和本仓库都可能在提交事务前生成处理或删除回执。若提交恰好跨秒，首次回执的 `updated_at` 可能早于落库时间。验证幂等性时，先用 `get_operation_status` 读取已提交状态，核对首次回执的其余字段，再将重放回执与已提交状态逐字段比较，包括 `updated_at`。

从引擎仓库根目录，用已安装候选包的 Python 执行以下检查。脚本会校验安装元数据、许可声明和依赖约束，比较包内文件和 `src/zleap/sag`，并解析指定 API 源码中的 SAG 导入，不启动应用。

```sh
python -I scripts/check_install.py --aim-api /path/to/AIM-Knowledge-Base/apps/api
```

在知识库副本的 `apps/api` 中可先运行这几项离线回归。

```sh
uv run --no-sync python -X utf8 -m pytest -q tests/test_document_durable_processing.py tests/test_spreadsheet_ingestion.py tests/test_jev_engine_integration.py tests/test_knowledge_bundle_images.py tests/test_source_version_engine.py
```

在引擎仓库运行跨版本测试时，按 [CI](../.github/workflows/ci.yml) 下载官方 wheel，将 `SAG_UPSTREAM_WHEEL` 指向该文件，执行 `uv run --no-sync python -X utf8 -m pytest -q tests/integration/test_wheel_upgrade.py`。测试先校验官方 wheel 的 SHA-256，再用独立 Python 进程创建 SQLite 和 LanceDB 数据。候选引擎重放相同请求，检查任务回执、是否重复抽取，并比对以下四种检索结果中的 ID、内容、顺序、分数和图谱。模型服务只监听本机回环地址，按固定规则返回结果。

| AIM 检索配置 | SAG 策略 |
| --- | --- |
| `vector` | `vector` |
| `multi` | `full_expand` |
| `multi_es_fast` | `pruned_expand_rff` |
| `multi_jev` | `pruned_expand_jev` |

**存储后端会影响可用策略。** 默认 LanceDB 支持上述四种策略。单独的 pgvector 缺少 BM25 能力，官方 0.15.0 和本仓库均可执行 `vector`。其余三种默认策略在引擎层都会返回 `missing_search_capability:lexical_search`，包括可能需要实体名词法召回的 `full_expand`。在本次验证的 AIM 版本中，`multi` 遇到该错误时默认允许回退到 `vector`，`multi_es_fast` 会按可用配置回退，`multi_jev` 会拒绝执行。排查时应同时检查实际存储、`effective_strategy` 和 `fallback_used`。

CI 在独立的 PostgreSQL 16 服务中为升级测试新建 `sag_upgrade` 数据库、启用 `vector` 扩展，并通过 `SAG_UPGRADE_PG_PORT` 指定本机端口。该测试会建表和写入数据，只使用一次性实例。未设置端口时仍会运行 SQLite 和 LanceDB 的跨版本用例。

单独验证引擎时，可在新的虚拟环境运行 `uv pip install -c tests/aim-constraints.txt -e ".[dev]"`。[约束文件](../tests/aim-constraints.txt) 只固定引擎默认依赖、PostgreSQL 驱动和 PyArrow。知识库自身应保留原有 extras。其锁文件使用 pandas 3，直接给知识库添加引擎 `dev` 或 `tables` 会引入 `pandas<3` 约束。

## 核对基线

| 对象 | SHA-256 |
| --- | --- |
| 官方源码包 | `3df4af4018f5b2dcf422a1d9c9734ef7f6c725e25c0c23e219700c27c397d0e9` |
| 官方 wheel | `089b69aad011b2feade9cd3f382149e3d539d1830574df990e3b235a4c791a10` |

初始导入 `fee55b4` 的 345 个文件与官方源码包一致。上面的 Git 提交与官方 wheel 的 203 个引擎文件逐字节一致。发行元数据、许可附件、测试和项目文档有差异。运行依赖增加了 `tokenizers<1`，知识库锁定的 `0.23.1` 满足该约束。[Windows 盘符路径限制](windows-image-paths.md) 同样保留。

### 首次替换验证

在两个 AIM 提交的隔离副本中，API 和 Agent 使用的 29 个 SAG 模块、104 个导入名称均可解析。对 `6041b45` 使用上述 Git 来源后，锁文件的 163 个包名及版本保持一致。Windows 上对同一组 24 个测试文件分别安装官方包和候选包，逐项核对测试名和结果。

| AIM 提交 | 官方包 | 本仓库 | 覆盖内容 |
| --- | ---: | ---: | --- |
| `6041b45` | 432 通过 | 432 通过，Git 安装 | 文档处理、恢复、发布、表格、图片向量、知识包、JEV 检索及来源隔离等 |
| `76ba32d` | 434 通过 | 434 通过，wheel 安装 | 同组测试，含新增图片用例 |

在 `76ba32d` 的 Linux 副本中还运行了文档进程重启测试，共 433 项通过，5 项 Windows 专属用例和 1 项需独立 PostgreSQL 的用例跳过。随后用临时 PostgreSQL 16 和 pgvector 单独运行了首次建库及 4 项文档恢复测试，全部通过，包含先前跳过的 PostgreSQL 进程重启测试。Windows 桌面后端使用 Git 版引擎完成 PyInstaller 打包，启动、数据目录、图片能力、DSH 发现和正常退出检查均通过。

上述验证使用临时存储和固定模型响应。模型服务本身的质量、外部服务配置和实际业务数据仍需在各自的部署环境中评估。
