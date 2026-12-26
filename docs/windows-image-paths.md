# Windows 下 Markdown 图片的盘符路径无法读取

**状态**　已在上游 `zleap-sag 0.15.0` 复现。`aimlab.sag` 保留上游路径策略，Windows 和 Linux 测试均覆盖相对路径读取和目录越界保护。

## 推荐写法

把图片放在 Markdown 文件所在目录或其子目录中，使用相对路径引用。通过 `FileSource` 传入 Markdown 文件，让读取器知道从哪个目录查找图片。

```text
article/
├── doc.md
└── images/
    └── x.png
```

在 `doc.md` 中写入以下内容。

```markdown
![示意图](images/x.png)
```

`FileSource(path=...)` 中可以使用 Markdown 文件的完整路径。这里的限制针对 Markdown **正文中的图片引用**。如果只传入一段没有来源路径的文本，读取器无法定位相对路径，可能返回 `image_base_path_required`。

## 现象与影响

在 Windows 上用同一张 PNG 和同一个 Markdown 文件测试。下表假定该文件为 `C:\article\doc.md`。

| 图片引用 | 内置读取器的结果 |
| --- | --- |
| `images/x.png` 或 `./images/x.png` | 成功读取，图片字节与源文件一致 |
| `C:\article\images\x.png` | `unsupported_image_source` |
| `C:/article/images/x.png` | `unsupported_image_source` |
| `file:///C:/article/images/x.png` | `unsupported_image_source`，读取器不支持 `file:` 协议 |
| `../images/x.png` | `image_path_outside_source`，路径越出了文档目录 |

开启图片语义增强时，单张图片读取失败后，Markdown 文档仍可能解析成功。检查图片块的 `metadata["image_enrichment"]`，可看到 `status` 为 `failed`、`error_code` 为 `unsupported_image_source`。该图片不会进入视觉模型，不能从这次调用获得图片描述或 OCR 内容。

在 `ParseStage` 中用真实文件、内置图片读取器和模拟视觉模型验证，带盘符的两种写法均未触发模型调用。两种相对路径写法各触发一次调用，记录的图片 SHA-256 均与原文件一致。

## 原因

[ImageFetcher.fetch](../src/aimlab/sag/modules/load/images/fetcher.py#L76) 先用 Python 的 [urlsplit](https://docs.python.org/3.12/library/urllib.parse.html#urllib.parse.urlsplit) 拆分图片引用。`C:\...` 和 `C:/...` 的 `scheme` 都是 `c`。该方法只把 `http` 和 `https` 识别为支持的远程协议，其他非空协议会在进入本地文件读取逻辑前被拒绝。因此仅把反斜杠替换为正斜杠无法解决问题。

[ParseStage](../src/aimlab/sag/pipeline/parse.py#L419) 会把 Markdown 文件路径传给图片增强器。[BuiltinImageEnricher](../src/aimlab/sag/modules/load/images/analyzer.py#L169) 捕获单张图片的读取错误，并在图片块中保留失败信息。

## 最小复现

按 [README](../README.md#从本仓库安装) 安装开发依赖后，在仓库根目录执行以下 PowerShell 命令。用例会自动创建临时图片，无需模型密钥或外部数据库。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest -q -p no:cacheprovider --tb=short `
  tests/unit/test_image_fetcher.py::test_fetcher_native_absolute_path `
  tests/unit/test_image_fetcher.py::test_fetcher_loads_relative_image_with_byte_cap `
  tests/unit/test_image_fetcher.py::test_fetcher_rejects_path_escape
```

[绝对路径测试](../tests/unit/test_image_fetcher.py)在 Windows 上检查带盘符的两种写法都返回 `unsupported_image_source`，在 Linux 上检查绝对路径返回的图片字节和 MIME 类型。其余两个用例在两个平台上分别验证相对路径可用和越界读取被拒绝。

原版测试在 Markdown 正文中插入临时文件的绝对路径，导致 Windows 上另有 9 个用例无法执行预期的图片处理流程。当前[断点恢复](../tests/unit/test_input_content_recovery.py)、[读取重试](../tests/unit/test_input_image_retry.py)和[输入隔离](../tests/unit/test_input_isolation.py)测试按 AIM 的方式传入 `DocumentSource`、原始文件及其 SHA-256，正文使用相对路径。仍会核对图片内容、模型调用次数及恢复状态。

后续修复时应同时验证上述三项行为，并保留对不支持的协议和越界路径的拒绝。切换到 WSL 时，应引用 Linux 文件系统中的实际路径，不能直接把 Windows 盘符字符串当成 Linux 路径使用。
