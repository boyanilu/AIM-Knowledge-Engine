# AIM Knowledge Engine 开发指南

本仓库维护 AIM Knowledge Base 使用的 SAG 引擎。上游基线为 `zleap-sag 0.15.0`，首次导入提交为 `fee55b4`。用 `git diff fee55b4 -- src` 查看引擎差异。

## 分支与 PR

- 按[贡献指南](CONTRIBUTING.md)从最新的 `dev` 建工作分支，日常 PR 以 `dev` 为目标。仅维护者可以从本仓库的 `dev` 向 `main` 提交发布 PR。不要直接推送到 `dev` 或 `main`。
- 推送前核对远端、目标分支和提交差异。用英文写 PR 标题和摘要，按[模板](.github/pull_request_template.md)说明 AIM 兼容性、测试结果和未验证项。等 CI 通过且维护者同意后再合并。
- 修改 CI 作业名称或矩阵时，同步核对 GitHub 上 `main` 的必需检查，避免新 PR 一直等待已移除的作业。

## 兼容性

- 使用发行名称 `aimlab-sag`、导入路径 `aimlab.sag` 和 `postgres` extra。版本只在 `src/aimlab/sag/__about__.py` 定义。更新前协调 AIM API、桌面打包和 DSH 内嵌运行时的依赖及版本检查。仅在跨版本测试中用上游 wheel 创建旧库。
- 入口在 `src/aimlab/sag/engine.py`。操作和检索契约见 `operations.py` 与 `pipeline/`，存储实现在 `core/storage/`，分块、抽取和检索在 `modules/`。AIM 也会直接导入部分内部模块，移动或重命名前检查下游调用。
- 调整持久化、分块、索引或排序时，验证旧库可读、断点可恢复、重复请求幂等、来源隔离和检索排序。为有意的行为变化添加回归测试并说明影响。
- 保留上游许可证、第三方声明和资源。归档的 `PKG-INFO.upstream` 不参与构建，不要改回 `PKG-INFO`。

## 验证

在仓库根目录用 Python 3.11 或 3.12 建独立环境。安装及跨平台命令见 [README](README.md)。按改动范围执行以下检查。

```sh
uv run --no-sync ruff check src tests scripts
uv run --no-sync ruff format --check src tests scripts
uv run --no-sync mypy
uv run --no-sync python -X utf8 -m pytest -q tests/unit
```

- 需要复验安装包或跨版本读写时，按 [CI](.github/workflows/ci.yml) 从 sdist 构建并安装 wheel。用 `scripts/check_install.py` 检查非编辑安装及资源，设置 `SAG_UPSTREAM_WHEEL` 后运行 `tests/integration/test_wheel_upgrade.py`。
- [AIM 约束文件](tests/aim-constraints.txt) 只用于测试。下游更新锁文件时，比对引擎默认依赖、PostgreSQL 驱动和 PyArrow，并同步文件头记录的下游提交。
- 使用临时目录和本地模拟模型。外部模型、PostgreSQL 和 Elasticsearch 测试只连接明确指定的测试服务。不要用真实知识库作为测试数据目录。
- 核实 AIM 兼容性时，从指定提交导出隔离副本，在副本里替换依赖。不要修改下游工作树、锁文件、虚拟环境或数据库，不要把下游代码和凭据提交到本仓库。
