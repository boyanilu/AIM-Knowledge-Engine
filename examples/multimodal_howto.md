# 多模态图片识别:如何接入

> 一句话:配置里带上 `vlm`,Markdown 中的 `![alt](src)` 图片就会在 Parse 阶段被多模态
> 大模型自动识别(物体 / 场景 / OCR / 推理),结果转成 `[IMAGE]...[/IMAGE]` 语义文本
> 进入索引与检索。

## 1. 最小代码接入

```python
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, ImageProcessingConfig, LLMConfig, VLMConfig

config = EngineConfig(
    storage_mode="normal",
    llm=LLMConfig(model="qwen-flash", api_key="sk-xxx", base_url="https://gw/v1"),
    embedding=EmbeddingConfig(model="bge-large-en-v1.5"),  # api_key/base_url 缺省复用 LLM
    vlm=VLMConfig(
        model="qwen-vl",
        api_key="sk-xxx",
        base_url="https://gw/v1",
    ),  # 关键:配置 vlm 即启用图片识别
    image_processing=ImageProcessingConfig(  # 可选;不传用默认值
        max_concurrency=4,  # 并行分析图片数
        min_short_edge=32,  # 短边小于该值(px)的图跳过
        fetch_timeout=15,  # 远程抓图总超时(秒)
        fetch_connect_timeout=5,  # 远程抓图连接超时(秒)
    ),
)


async def main():
    async with DataEngine(config) as engine:
        ref = await engine.ingest("article.md")  # 其中的图片会被自动识别
```

## 2. 用 .env 接入(等价)

```env
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://gw/v1
LLM_MODEL=qwen-flash
EMBEDDING_MODEL=bge-large-en-v1.5
VLM_MODEL=qwen-vl              # 配置即启用;VLM_API_KEY / VLM_BASE_URL 缺省回退 LLM
VLM_DETAIL=high                # 可选:图片识别模式 low|high|auto;默认不发送该字段

# 以下为可选调参(对应 ImageProcessingConfig),不写用默认值
IMAGE_MAX_CONCURRENCY=4        # 并行分析图片数
IMAGE_MIN_SHORT_EDGE=32        # 短边小于该值(px)的图跳过
IMAGE_FETCH_TIMEOUT=15         # 远程抓图总超时(秒)
IMAGE_FETCH_CONNECT_TIMEOUT=5  # 远程抓图连接超时(秒)
```

```python
config = EngineConfig.from_env(env_file=".env")
```

## 3. 输入 Markdown 长这样

```markdown
# 架构说明

![系统架构图](architecture.png)

图片之后照常写正文,图片语义会独立成块参与检索。
```

图片来源:

- 本地相对路径(以 Markdown 所在目录为边界)、绝对路径
- http(s) 公网图(跟随重定向,最多 5 跳)
- `data:` / `file:` / `s3:` 不支持

## 4. 识别结果如何进入检索

VLM 分析后,该 IMAGE 块内容变为:

```text
[IMAGE]

alt: 系统架构图

内容:
- 图中文字:xxx
- 场景元素:
- 模块A 位于 ...

[/IMAGE]
```

于是搜索"架构图里画了什么"能命中该图所在 chunk;抽取阶段也会把它当事件/实体来源。

## 5. 注意

- `image_processing` 只是调参,**不承担功能开关**;图片处理启用与否只看 `vlm` 是否配置。
- 单图失败不中断流水线:降级为 `[IMAGE] ... 内容: 未获取成功 [/IMAGE]`,状态记录在 metadata。
- `vlm.model` 不会回退为 `llm.model`(避免拿文本模型跑图,返回无关 400)。
- `detail` 默认不发送(`None`);`low`/`high`/`auto` 只在显式配置时才随请求携带——并非所有
  OpenAI 兼容服务都支持该字段,发送后可能被网关拒绝。
- 单图字节上限在 `VLMConfig.max_image_bytes`(默认 10MB),短边阈值在 `ImageProcessingConfig.min_short_edge`。
- 完整端到端参考:`examples/07_multimodal_image.py`。
