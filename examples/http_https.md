# HTTP 与 HTTPS 图片混排

这份语料用来验证 `aimlab-sag` 在同一份 Markdown 中同时处理 HTTP 图片和 HTTPS 图片。

## 渠道概览

![HTTP PNG 测试图](http://httpbin.org/image/png)

![HTTPS JPEG 测试图](https://httpbin.org/image/jpeg)

| 来源 | 协议 | 说明 |
| --- | --- | --- |
| HTTP PNG 测试图 | http | 应由远程图片读取器下载 |
| HTTPS JPEG 测试图 | https | 应由远程图片读取器下载 |

图片之后的正文必须保持为 TEXT，不能被合并进前面的 IMAGE 或 TABLE Chunk。

HTTP/HTTPS 地址来自 HTTPBin 的图片测试端点。
