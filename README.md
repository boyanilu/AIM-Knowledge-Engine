# AIM-Knowledge-Engine

[![CI](https://github.com/boyanilu/AIM-Knowledge-Engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/boyanilu/AIM-Knowledge-Engine/actions/workflows/ci.yml)

AIM Knowledge Base 使用的独立知识引擎，源自 [zleap-sag 0.15.0](https://pypi.org/project/zleap-sag/0.15.0/#files)。引擎沿用 SAG 算法，支持文档解析、分块、索引、事件与实体抽取、向量和图谱检索。默认使用 SQLite 和 LanceDB，也支持 PostgreSQL 和 pgvector。

[AIM 接入与验证](docs/aim-compatibility.md) · [参与贡献](CONTRIBUTING.md) · [中文 API](api.zh-CN.md) · [上游使用说明](README.upstream.md) · [示例](examples/) · [上游版本记录](CHANGELOG.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

## 从本仓库安装

需要 Python 3.11 或更高版本。以下命令使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)，在仓库根目录执行。

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"
uv pip check
```

Windows 和 Linux 均可在仓库根目录确认加载的源码位置。

```sh
uv run --no-sync python -c "import aimlab.sag as sag; print(sag.__version__, sag.__file__)"
```

开发安装的路径应指向本仓库的 `src/aimlab/sag/__init__.py`。只需运行引擎时，在独立环境中执行 `uv pip install .`，使用 PostgreSQL 时执行 `uv pip install ".[postgres]"`。

| 名称 | 用途 |
| --- | --- |
| `AIM-Knowledge-Engine` | Git 仓库和项目 |
| `aimlab` | 发行方，见安装包的 `Author` 字段 |
| `aimlab-sag` | 依赖声明和安装元数据 |
| `aimlab.sag` | Python 导入路径，例如 `from aimlab.sag import DataEngine, EngineConfig` |

引擎从 `aimlab-sag 0.0.1` 起独立编号。迁移 Python 调用方时，请将导入路径统一改为 `aimlab.sag`。本包不提供旧命名空间的别名。`SAG_` 环境变量、独立引擎的默认数据目录 `./.zleap/` 和存储格式保持不变。AIM Knowledge Base 使用平台锁定的引擎源码，参见[安装方式、来源校验与回退](docs/aim-compatibility.md)。

## 中文全文检索与旧索引

中文词法命中和排序会变化。升级或回退前先停止所有共享同一索引的进程并备份数据，避免两个版本交替改写索引。

- **LanceDB** 需要 0.34.0 或更高版本。每个文本列第一次参与检索时，旧全文索引会自动换成 ICU 索引。大表的首次查询可能较慢。后续进程会复用索引，无需重新计算向量。ICU 按词切分，单字或词内片段可能没有结果。回退时可用旧引擎打开原库。要恢复升级前的确切排序，请恢复备份。
- **Elasticsearch** 对含连续汉字的查询使用内置 `cjk` 分词器，对单字、英文和型号使用 `standard` 子字段。双份倒排索引需要额外空间。旧试用索引的映射校验会失败。请用目标版本在新索引中重建数据并验证后再切换，回退时切回保留的旧索引。

## 多模态向量与图片检索

从 `0.0.2` 起，引擎可以调用 `qwen3-vl-embedding`，还可以直接读写 AIM 的图片索引。使用 DashScope 时安装 `uv pip install ".[multimodal]"`，同时使用 PostgreSQL 时安装 `uv pip install ".[multimodal,postgres]"`。已启用的 AIM 平台按自身锁文件安装。

下面的示例在已配置该模型的 `config` 上检索已入库的图片。`data_source_id` 限定信源，`publications` 传入应用已授权的发布版本。空元组不返回任何图片，省略这个参数会在该信源的全部版本中查找。

```python
from aimlab.sag import DataEngine


async def find_diagram(config, source_id, publications, png_bytes):
    async with DataEngine(config, data_source_id=source_id) as engine:
        vector = await engine.embed(text="装配示意图", image=png_bytes, mime_type="image/png")
        return await engine.search_images(vector, publications=tuple(publications), top_k=3)
```

只传 `text` 可以用文字搜图，只传 `image` 和对应的 `mime_type` 可以用图搜图。图片向量由调用方显式写入。`aimlab.sag.multimodal.ImageIndex.open(config.vector)` 提供同步的批量写入、回读校验、检索、删除及旧库复制操作。在异步服务中请放到工作线程。参见[读写示例](tests/unit/test_multimodal_engine.py)与[旧图片库升级说明](docs/aim-compatibility.md#图片向量升级)。

## OceanBase 检索

OceanBase MySQL 模式可在 4.3.5.1 及以上版本使用内置全文索引。启动前请核对[版本、索引与旧试用库重建步骤](docs/oceanbase.md)。

## Windows 图片路径

Markdown 正文中的 `C:\…`、`C:/…` 图片引用会触发 `unsupported_image_source`。请通过 `FileSource` 加载 Markdown 文件，并把图片放在文档目录内，使用 `![示意图](images/x.png)` 这样的相对路径。详见[问题记录、复现步骤与验证结果](docs/windows-image-paths.md)。

## 提交改动

从最新的 `dev` 创建工作分支，将功能、修复和文档 PR 提交到 `dev`。发布时由维护者从本仓库的 `dev` 向 `main` 提交 PR。请勿直接推送到这两个分支。分支命令、Fork 流程和合并要求见[贡献指南](CONTRIBUTING.md)。

## 本地验证

完成开发安装后，以下命令在 Windows 和 Linux 上通用。单元测试覆盖真实 SQLite、LanceDB 写入，以及使用模拟模型的分块、索引、抽取和检索。

```sh
uv run --no-sync python -X utf8 -m pytest -q tests/unit
uv run --no-sync ruff check src tests scripts
uv run --no-sync ruff format --check src tests scripts
uv run --no-sync mypy
```

运行全部测试可用 `uv run --no-sync python -X utf8 -m pytest -q -rs`。集成测试会读取本仓库根目录的 `.env`。如只做离线验证，可设置 `PYTHON_DOTENV_DISABLED=1` 并清除进程里已有的模型和外部测试服务配置。没有配置外部服务时，相应测试会报告跳过。Windows 缺少创建符号链接的权限时，只跳过该权限相关的用例。

[CI](.github/workflows/ci.yml) 在 Ubuntu 和 Windows 上从 sdist 构建 wheel 后测试实际安装包。Python 3.11 作业使用 [AIM 锁定的引擎依赖](tests/aim-constraints.txt)，3.12 作业按当前依赖范围解析。测试会用官方 wheel 写入临时库，再由本项目恢复同一操作并对比检索结果。Ubuntu 的 Python 3.12 作业还会使用独立 PostgreSQL 实例检查并发、恢复和 pgvector 跨版本读写。

## 源码与许可

源码来自 PyPI 的 `zleap_sag-0.15.0.tar.gz`。本地首个提交 `fee55b4` 完整记录了原始发行包中的 345 个文件。原始发行元数据保存在 [PKG-INFO.upstream](PKG-INFO.upstream)。归档文件保留原始内容，避免从 Git 安装时读取已过期的依赖范围。当前依赖见 [pyproject.toml](pyproject.toml)。

```text
SHA-256  3df4af4018f5b2dcf422a1d9c9734ef7f6c725e25c0c23e219700c27c397d0e9
```

初始导入保留上游 `src/`、测试和示例。用 `git diff fee55b4 -- src` 检查引擎改动。为兼容分块器调用的 `Tokenizer.encode()`，安装时限制 `tokenizers` 低于 1.0。

上游引擎遵循 [MIT 许可](LICENSE)，Copyright (c) 2026 Zleap Team。内置依赖及资源的许可和来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
