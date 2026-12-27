# OceanBase 向量和全文索引

引擎支持 OceanBase 的 MySQL 模式。请安装 `aimlab-sag[mysql]`，使用独立试用库，先用 `DataEngine.init_schema()` 建表，再启动引擎。请备份关系数据、向量库和附件，验证新库后再切换。回退时切回原有版本及其对应的库。

## 启动检查

- 使用 `SELECT OB_VERSION()` 获取 OceanBase 版本。兼容层的 `VERSION()` 可能带有 MySQL 版本前缀。
- 向量索引按实际列名、可见性和可用状态识别。新建索引名采用 `v_列名`。重启后，已有可用索引仍能参与查询。没有索引的列使用精确距离计算，初始化日志会提示创建失败的原因。
- 4.3.5.1 及以上的普通模式在初始化新表时创建 7 个单列全文索引。实体使用 `name`、`normalized_name`，事件使用 `title`、`summary`、`content`，分块使用 `heading`、`content`。启动校验检查列、分词器、词元长度和状态。缺失索引会报告具体字段，旧试用库需在新库重建。低版本保留向量查询。
- 部署时通过已启动引擎的 `engine.resources.vector.capabilities` 确认 `Capability.LEXICAL_SEARCH` 是否可用。JEV 等外部服务仍需单独配置。

可在试用库中运行以下只读检查。向量列及全文列以 `SHOW INDEX` 返回的逻辑列为准。

```sql
SELECT OB_VERSION();
SHOW INDEX FROM event_vectors_wide;
SHOW CREATE TABLE event_vectors_wide;
```

## 查询行为

全文检索采用内置 NGRAM，词元长度为 2。中文单字可能查不到。英文词和带连字符的型号会额外检查词边界，减少短词匹配到长词内部的情况。多字段查询使用各字段加权相关性的最大值，按记录 ID 打破平局。分页前各字段先应用相同的范围条件。每列先取 `offset + limit` 条候选，再合并排序。

在 OceanBase CE 4.3.5.6 上，以 509 条合成记录测试事件的三个字段。直接用 `OR` 合并 `MATCH` 会触发全表扫描。分列使用 `UNION ALL` 后，执行计划显示三次 `TEXT RETRIEVAL SCAN` 和一次按主键读取。部署时可以用实际查询的 `EXPLAIN` 核对索引选择。

同一台开发机上，双列全文索引的热表每批写入 10 条记录，交错测量 10 批，NGRAM 的中位耗时为 393 毫秒，无全文索引时为 339 毫秒。另一组逐条交错测试中，IK 的中位耗时为 3781 毫秒，NGRAM 为 203 毫秒。测试期间有并行负载，选型时需按实际语料重新测量。
