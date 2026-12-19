# AIM-Knowledge-Engine

基于 [zleap-sag 0.15.0](https://pypi.org/project/zleap-sag/0.15.0/#files) 的独立知识引擎。它可以解析文档、分块、建立索引、抽取事件和实体，并执行向量与图谱检索。默认存储为 SQLite 和 LanceDB。

[中文 API](api.zh-CN.md) · [上游使用说明](README.upstream.md) · [示例](examples/) · [版本记录](CHANGELOG.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

## 从本仓库安装

需要 Python 3.11 或更高版本。以下命令使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)，在仓库根目录执行。

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"
uv pip check
```

在 Windows PowerShell 中确认加载的源码位置。

```powershell
.\.venv\Scripts\python.exe -c "from zleap import sag; print(sag.__file__)"
```

路径应指向本仓库的 `src/zleap/sag/__init__.py`。在其他项目中使用时，可从本地路径或固定的 Git 提交安装。直接执行 `pip install zleap-sag` 会从包索引安装上游版本。

| 名称 | 用途 |
| --- | --- |
| `AIM-Knowledge-Engine` | Git 仓库和项目 |
| `zleap-sag` | 依赖声明和安装元数据 |
| `zleap.sag` | Python 导入路径 |

两个实现提供相同的包名和导入路径。每个 Python 环境只选择一个来源。使用示例中的模型调用前，请按[上游说明](README.upstream.md)配置模型服务。

## Windows 图片路径

Markdown 正文中的 `C:\…`、`C:/…` 图片引用会触发 `unsupported_image_source`。请通过 `FileSource` 加载 Markdown 文件，并把图片放在文档目录内，使用 `![示意图](images/x.png)` 这样的相对路径。详见[问题记录、复现步骤与验证结果](docs/windows-image-paths.md)。

## 本地验证

以下用例使用本地存储和模拟的模型响应，覆盖分块、索引、抽取和检索。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest -q tests/unit/test_chunk.py tests/unit/test_offline_pipeline.py tests/unit/test_zero_infra_lifecycle.py
```

Windows 下部分上游用例依赖 Unix 命名管道、符号链接权限或 LF 换行。两个 SQLite 写入锁测试在校验子进程输出时收到 CRLF，在进入锁行为断言前就会失败。

Linux 和 WSL 用户可在独立的 Linux 工作目录中完成安装，使用 `.venv/bin/python -m pytest -q tests/unit` 运行引擎单元测试。集成测试需要另外配置外部服务。

## 源码与许可

源码来自 PyPI 的 `zleap_sag-0.15.0.tar.gz`。本地首个提交 `fee55b4` 完整记录了原始发行包中的 345 个文件。原始发行元数据保存在 [PKG-INFO.upstream](PKG-INFO.upstream)。归档文件保留原始内容，避免从 Git 安装时读取已过期的依赖范围。当前依赖见 [pyproject.toml](pyproject.toml)。

```text
SHA-256  3df4af4018f5b2dcf422a1d9c9734ef7f6c725e25c0c23e219700c27c397d0e9
```

初始导入保留上游 `src/`、测试和示例。为兼容分块器调用的 `Tokenizer.encode()`，安装时限制 `tokenizers` 低于 1.0。

上游引擎遵循 [MIT 许可](LICENSE)，Copyright (c) 2026 Zleap Team。内置依赖及资源的许可和来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
