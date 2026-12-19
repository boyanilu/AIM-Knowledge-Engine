# SAG 全包评审:算法与工程问题清单

> 评审日期:2026-08-19。基线:`feat/index-anything` 分支(0.8.3 之后)。
> 评审目标:对照 index-anything 愿景(为所有数据建索引;上层应用:知识库/记忆/上下文索引;
> 拟人记忆 = 事件+实体中间索引层 → 局部激活 → 多跳循环 → 召回;SAG 作为索引-召回范式,
> 构建数据引擎/记忆引擎/数据大脑),从算法与工程两个方向找出问题。
> 所有结论均附代码位置;严重度:P0(正确性/愿景根基)> P1(显著缺陷)> P2(浪费/误导)。

## 核心结论

1. **"图检索"在三个生产 profile 上名存实亡**。候选池把实体路由和图扩展锁死在
   query 向量 top-500 邻域内,而"通过实体桥接召回向量不相似的证据"正是 SAG 范式
   存在的唯一理由;叠加事项分数只取 query→event 余弦,实体分/关系分/跳数完全不
   参与打分——没有激活扩散,只有"用图筛候选、用向量排序"。(→ A-1, A-2)
2. **实体消歧只有 `lower()`** + 精确匹配唯一键。"张伟/张总/Zhang Wei" 是 3 个节点,
   两个不同的张伟被错误合并。实体是图召回的枢纽,枢纽失真则 entity→event 通道
   大面积 miss。设计好的 `similarity_threshold` 消歧机制接了一半就废弃。(→ B-1)
3. **记忆场景在架构上不成立**:对话追加 1 条消息 → 全量删除重建 + O(N) 次 LLM
   调用;generation 快照重建下跨代实体不合并——"同一个人被提到 50 次"永远累积
   不成强节点。记忆需要跨时间累积巩固,当前架构每次重建都抹掉累积。(→ C-4, D-3)
4. **两个静默数据损坏级 P0**:ParadeDB 完全绕过 schema 校验;向量补偿回滚会写回
   丢失向量的僵尸记录。(→ E-1, E-2)
5. **拟人记忆机制全线缺失**:激活衰减、时间衰减、访问强化、遗忘、重要性权重在
   代码里一个都没有。`calculate_time_decay` 存在但零调用;`EventEntity.weight`
   恒为 1.00;六个内置 profile 全部 `max_hops=1`,而 prompt 在教模型做 2-3 跳
   推理——HippoRAG 风格提示词与 1 跳实现直接错配。(→ D-1, D-2)

> 值得肯定:fence 防陈旧写(`_operation_store.py:300-352`)和 fail-closed 搜索结果
> scope 校验(`engine.py:1208`)是全库最扎实的两块;durable operations 的
> checkpoint/lease/generation 骨架是认真做的。问题在于算法主张与实现之间存在
> 系统性断层——愿景核心概念要么被默认值实际关闭,要么只有字段没有读者。

---

## A. 检索/激活层(`modules/search/`)

### A-1 [P0] 候选池锁死图扩展:多跳形同虚设

`PooledCandidateSource` 的 `events_for_keys` 只遍历池内倒排索引,`score_events`
只保留池内 id,未命中静默返回空:

- `pool.py:225` — `for event_id in self._events_by_entity.get(entity_id, ())`,
  倒排表仅由 `recall_direct(pool_size)` 的 500 条建成(`pool.py:144-167`);
- `pool.py:199-201` — `if event_id in self._events and event_id not in excluded`。

`pruned_expand_llm` / `pruned_expand_rerank` / `pruned_expand_rff` 三个 profile 都设
`candidate_pool_size=500`(`profiles.py:284, 336, 387`),于是**实体路由召回和图扩展
永远不可能召回一条与 query 向量不相似的事项**。只有 `full_expand`
(`profiles.py:210`,pool=0)走 `VectorCandidateSource` 打真实索引。

修法:池只做打分缓存;`events_for_keys` 未命中时穿透到
`event_entities.get_relations_by_entity_ids_limited`,而不是静默返回空。

### A-2 [P0] 无激活传播:实体分/关系分从不参与事项打分

- `production.py:639-643` — 实体路由召回的事项,分数 =
  `state.event_score_cache.get(event_id)`(纯 query→event 向量相似度),实体命中分
  `entry["scores"]` 完全丢弃;
- `production.py:766-773` — 图扩展事项分数同样只取 query→event 向量分;关系分
  `relation.get("score")` 只写进图边 `confidence` 展示字段;
- `production.py:804-808` — 排序前的 `vector_scores` 只取 `components["vector"]`
  或 `pool_score`。

没有激活值、没有衰减系数、没有路径长度惩罚:2 跳外的事项和直接召回的事项,只要
query 余弦相同就同分。`_expand_graph` 是"每跳换一批 frontier 的邻居枚举",不是
spreading activation。

修法(最小激活模型):
`activation(e_hop_n) = α^n · Σ_paths(relation_score · entity_score)`,
最终 `score = vector + λ·activation`,写入 `event_score_components` 参与 `_rank_events`。

### A-3 [P0] 相似度阈值尺度错配:多数阈值空转

`index_schemas.py:136-146` 定义所有后端统一分数语义 `score = (1+cos)/2`,但 profile
阈值按原始 cos 标定:

| 配置 | 位置 | 等价 cos |
|---|---|---|
| `event.vector_threshold=0.3` | `profiles.py:207, 282, 334` | cos ≥ **-0.4** |
| `event.vector_threshold=0.4` | `profiles.py:107, 151, 385` | cos ≥ **-0.2** |
| `graph.event_threshold=0.4` | `profiles.py:159, 218, 291` | cos ≥ **-0.2** |
| `graph.relation_threshold=0.45` | `profiles.py:219, 292, 344` | cos ≥ **-0.1** |

事项级过滤(`production.py:572-573, 764-765`)和关系级过滤(`production.py:691-692`)
几乎不过滤任何东西;只有 `entity.vector_threshold=0.9`(cos≥0.8)和 rff 的
`event_threshold=0.65`(cos≥0.3)真正生效。日志"命中=N/N"恒为满命中,掩盖失效。

修法:阈值重标定到 `(1+cos)/2` 尺度(0.3→0.65 级别),或在
`GraphSearchOptions`/`EventRecallOptions` 加 validator 说明尺度。

### A-4 [P0] `entity_vectors` 无任何 scope 下推:越权 + 污染

`entity_repository.py` 中 `append_scope_filters` 出现 **0** 次(对比
`event_repository.py` 7 次、`event_entity_repository.py` 6 次、
`source_chunk_repository.py` 4 次):

- `entity_repository.py:101-111` `search_similar` 只加 `data_source_id` + `type`;
- `entity_repository.py:78-87` `search_by_query_bm25` 同上;
- `entity_repository.py:207-215` `get_entities_by_ids` 同上。

后果:① 被新 generation 取代的旧实体仍可被召回;② `source_ids`/时间范围限定检索时,
实体通道从范围外文档拉实体再路由,召回分布被污染;③ `graph.py:346-352` 用
`get_entities_by_ids` 做图输出 hydration,`return_graph=True` 时把范围外实体的
name/description 直接吐给调用方(越权泄露面)。

### A-5 [P1] 默认 LLM 精排不产生分数:所有结果 `score=None`

`precise`/`benchmark` 默认 `llm_prompt_name="select_useful_relations_local"`
(`profiles.py:231, 299`),该分支只填 `ranked`,`scores` 恒为空 dict:

- `production.py:1096-1109` — 只 `ranked.append(event_id)`,从不写 `scores`;
- `production.py:1183` — `score=scores.get(event_id)` → None;
- 连锁:`production.py:1350` `best_event` 全 0 退化取第一个;
  `production.py:1374-1376` chunk 不排序;`metadata.scores` 只剩 vector,观测缺失。

### A-6 [P1] LLM 精排解析不容错:输出 `"[42]"` 即整轮降级

`production.py:1100-1106` — `int(raw_index)` 直接抛 `_InvalidModelOutput`(cot 分支
在 `production.py:1118-1120` 有 `strip("[]")` + `continue` 容错,默认分支没有);
`production.py:1152` 越界索引直接 raise 而非丢弃。而 `production.yaml:81-83` 的
few-shot 恰好混用 `[53] bertha married...` 方括号风格,模型极易输出 `"[42]"` →
整轮精排静默降级为向量序(`production.py:903-913`),白付一次 100 候选 × 2000
字符的 LLM 调用。

### A-7 [P1] `ranking.timeout_seconds` 对 LLM 精排不生效

`asyncio.wait_for` 只包住 rerank(`production.py:949-952`);`_llm_rank` 的
`chat_with_schema`(`production.py:1078`)无任何超时包裹。`precise`/`benchmark`
配置 `timeout_seconds=60, on_timeout="fallback_to_score"`(`profiles.py:235-236,
302-303`)读起来像 60 秒兜底,实际上限是 `LLMConfig.timeout` 默认 600 秒
(`core/ai/models.py:81`)——慢模型可把单次搜索挂 10 分钟。

### A-8 [P1] RRF 把同源通道当独立证据;分数量级不可比

- `production.py:827-835` — `event_vector`/`entity_event`/`graph` 三条通道的排序键
  都是同一个 query→event 余弦分(见 A-2),RRF 却按独立证据融合:一个"多通道
  可达"的事项拿 3 份 RRF 分;真正正交的 BM25 只占 1/4;
- `production.py:1409` RRF 分 ≈ 0.016 与 `production.py:1298` chunk 兜底通道的原始
  余弦 ≈ 0.8 混在同一个 `SearchHit.score` 字段返回(`production.py:1313`),不可比
  且不重排。

### A-9 [P1] event 模式下 `benchmark`/`precise` 系统性返回不足 top_k

`llm_select_top_n=5`(`profiles.py:228`)< `top_k` 默认 10(`options.py:335`);
补齐逻辑 `_hydrate_chunks_topped_up` 只在 `return_type=="chunk"` 时调用
(`production.py:263`)。`production.py:249` `ranked_ids[:plan.top_k]` 本身只有
5 条——事项模式下用户永远只拿到 5 条。默认分支也没有 cot 分支那样的 backfill
(对比 `production.py:1130-1139`)。

### A-10 [P1] 池模式下图边 `relation` 文本是事项摘要(写错来源行)

`pool.py:234` — `row.get("description") or row.get("summary")`,`row` 是 event 行
而非 event-entity 关联行;`event_vectors_wide` 无 description 字段
(`index_schemas.py:55-79`),必然落到 summary。该值经 `production.py:646-651` →
`graph.py:179` 成为图边关系标签——三个开池 profile 的 `return_graph` 输出里,每条
entity→event 边的关系描述都是事项摘要。`pool.py:233` 的 score 同理(event 向量分,
非 relation 向量分)。

### A-11 [P2] 配了但执行器不读的选项(假可配置)

| 选项 | profile 里的值 | 证据 |
|---|---|---|
| `recall.merge` | union/rrf(`profiles.py:108,152,208,283,335,386`) | production.py 中出现 0 次 |
| `selection.*` | `max_candidates=100/50/20` 附"不能截断到 20"长注释(`profiles.py:239-244`) | `plan.selection` 出现 0 次 |
| `recall.event.lexical_top_k` | — | 未读;RRF 用 `k=len(coarse_ids)`(`production.py:818`) |
| `graph.events_per_hop=1000` | atomic profile(`profiles.py:158`) | `AtomicSearchExecutor._build_config` 只取 max_hops(`executors.py:195`) |

### A-12 [P2] 硬编码 magic number 清单

`_PER_ENTITY_VECTOR_TOP_K=5`(`production.py:40,510`;`entity.top_k=15` 语义应为
"总共 15 个实体",实现是"每个 query 实体名 5 个、总数不截断",
`production.py:520-536`)、`_EXPAND_RELATION_FANOUT=3`(`production.py:43,686`)、
兜底 `or 20/10/50/60/2000`(`production.py:488,617,733,834,994`)、
`min(50,...)`(`production.py:1434`)、`_RELATION_FANOUT_FACTOR=3/_CAP=10000`
(`event_entity_repository.py:18-19`)、`_MAX_EVENTS_PER_CHUNK=200`
(`event_repository.py:28`)、`limit=100`(`event_entity_repository.py:243,252`)。

### A-13 [P2] 查询理解链路的其他问题

- 查询理解与 embedding 串行(`production.py:166-169`):内置 profile 全
  `rewrite=False`,二者无依赖,可 `asyncio.gather`——当前每次搜索多付一个 LLM RTT;
- 降级路径不对称(`production.py:384-399`):只有实体抽取分支有 try/except,
  `rewrite` 分支的 `_InvalidModelOutput`(`production.py:434, 1449`)直接冒泡成 500
  (缓解:内置 profile 全 rewrite=False,目前是死代码——但也说明整条改写链路未验证);
- `production.py:531` 用字符串字面量比较决定阈值应用;BM25 无界分经 `tracker.py:37`
  clamp 后实体图上置信度全部退化成 1.0;
- 多跳时未过阈事项不进 `seen_event_ids`(`production.py:764-771`),下一跳重复拉取
  重复打分(max_hops≥2 时纯浪费);
- 死代码:`production.py:1412-1430` 的 `_format_query_entities` /
  `_format_scored_ids` / `_format_top_scores` 无调用点。

### A-14 [P2] AtomicSearcher 与 production 语义分裂

- `atomic.py:617-623` — `fetch_event_ids_for_entities` 无 limit,`max_hops` 可配到
  10(`config.py:83`):一个热门实体即可一跳拉回全库事项;
- `atomic.py:441, 684` — 用 `search_similar_by_title`(title 向量),production 全程
  用 content 向量:同一份数据两套语义;
- `atomic.py:512-514` — EventEntity 查询未下推 scope(对比 `atomic.py:504`),靠
  `atomic.py:518` 后过滤兜底。

### A-15 [P1] 分页是快照切片,不是真分页

`_search_store.py:55-64` — `create()` 把整个 `SearchResult` 序列化为单行 JSON
(≤16MB)落库;`_page()`(`_search_store.py:134-141`)只是对已有 tuple 切片;每页
完整反序列化 O(total)。分页深度天然被 `top_k`(≤1000)封顶,不存在"往召回集深处
走";`resume()` 在 manifest revision 变化时直接 `CursorExpiredError`
(`_search_store.py:124-127`)——写入频繁的记忆库场景游标几乎立刻失效。
(正面:cursor 有 HMAC 签名 + revision 校验。)

---

## B. 抽取/图构建层(`modules/extract/`)

### B-1 [P0] 实体消歧只有 `lower()`:图召回枢纽失真

- `parser.py:405` — 实体名规范化仅 `lower()`;`Entity` 唯一键
  `(data_source_id, type, normalized_name)` 精确匹配(`db/models.py:744`);
- "张伟/张总/Zhang Wei" = 3 个节点(异形同人分裂);两个不同的张伟被错误合并
  (同名异人合并);entity→event JOIN 大面积 miss;
- NFKC+casefold 规范化已存在于 `utils/text.py::normalize_text_for_embedding` 但实体路径不用;
- `EntityType.similarity_threshold`(逐类型,person=0.95)已设计、
  `entity_repository.search_similar(type_policies=...)` 已实现,但 `type_policies=`
  无任何调用方传入——**消歧机制接了一半就废弃**;
- `extra_data["synonyms"]` 设计了(模型注释提及)从未读写。

### B-2 [P0] `Entity.description` 恒 NULL;实体向量只 embed 裸名字

`parser.py:503` 硬编码 `description=None`;`saver.py:639` 实体向量只 embed 名字。
LLM 抽出的描述只写进 `EventEntity.description`。实体向量召回退化为"名字字面相似",
无消歧信息可用。

### B-3 [已关闭] grounding 校验(bigram 重叠启发式)已删除

原实现只做 bigram/词元重叠:极性翻转("计划收购"→"已完成收购")可通过、短数值内容
可能被误拒、title/summary/实体名完全不覆盖,minimal 契约下实际等于关闭。防线收益为负
(误拒重试成本 > 拦截收益),已整体移除。若日后需要真正的防幻觉,应走独立的
entailment/引用校验设计,不要恢复词元重叠启发式。

### B-4 [P0] 父事件层级是平面星形且检索侧从不使用

`extractor.py:959-1028` — 所有事件挂在 1 个父事件下;父事件 `references=[]`、
`chunk_id=None`(无溯源,最易幻觉的节点反而最可召回);level 可超
`max_depth=2`(后验校验缺失);检索侧无任何层级化召回——**纯存储成本**。

### B-5 [P1] 失败语义:单 chunk 否决整篇文档

`extractor.py:273-281, :560` — 单 chunk 重试耗尽 → 整篇文档失败且
`retryable=False`。建议 `max_failed_chunk_ratio` 容忍阈值。

### B-6 [P1] 增量更新在键设计层面被堵死

- re-ingest = 全删重建;事件 uuid5 键含 `(position, rank, level, chunk_id)` →
  任何插入使后续所有事件 ID 漂移;
- 实体 insert-only 从不更新;软删除留下 EventEntity 残行累积,污染召回通道 1 候选。

### B-7 [P1] rich contract 与 parser 脱节:死逻辑 + 假配置

schema `extra="forbid"` 禁止 category/priority/status/keywords,但
`parser.py:140-143` 仍读它们(恒 None)→ `extractor.py:1056` 的
`priority=="HIGH"` token 预算保护永不触发;category 向量过滤恒空。

### B-8 [P1] 抽取性能

- `_compress_parent_inputs` O(n²) 同步 tokenize 阻塞事件循环
  (`extractor.py:1074-1085`);
- `related_events` 默认开启 = 每 chunk 串行 1 embedding + 1 kNN 前置于 LLM;
- 空描述回退 embed UUID 字符串噪声(`saver.py:896`);
- `_collect_unique_entities` N+1(`saver.py:554-567`);
- 关联(EventEntity)embedding 是抽取阶段的主要成本项。

### B-9 [P2] 其他

- 实体类型向量过滤死代码;
- `EventEntity.weight` 恒 1.00(检索侧也从不读,见 D-1);
- ARTICLE 事件 `start_time=created_time`——从抽取出的时间实体构建时间图从未发生。

---

## C. 接入/分块层(`pipeline/parse`、`modules/chunking/`)

### C-1 [P0] SourceReader 设计可插拔、实际不可插

- `engine.py:294` 创建**空** `SourceReaderRegistry`;无 `register_source_reader`
  公开方法;ports 无 SourceReader Protocol(`parse.py:83` 是 `Any`);
- 唯一注入路径是外部组件模式 = 强制重写整个存储层。
- **index-anything 的第一入口是焊死的。**

### C-2 [P0] Markdown 解析无 fenced-code/front-matter 状态机

`chunking/parser/markdown.py:30` — `HEADING_PATTERN` 直接扫描:代码块里的 `#` 注释
被当标题切分(已实验验证);正则在 3 处重复。`_split_large_section` 在代码块内部
按 `\n\n` 切。修法:~30 行状态机。

### C-3 [P0] 块类型体系空转:结构化内容语义全毁

BlockType 定义了 TEXT/FORMULA/TABLE/CODE/IMAGE 但只产 TEXT;表格被 `。`/逗号/换行
切碎;heading 层级信息被丢弃(`markdown.py:47-53`),chunk 不携带标题路径上下文。

### C-4 [P0] 记忆流式追加不支持:追加 1 条消息 = 全量重建

- 追加 1 条消息 → source_version hash 变化(`chunk.py:380-385`)→
  REUSE_IF_SAME 抛 chunk_version_conflict;
- REPLACE_CURRENT 走 `_delete_current_relations`
  (`_pipeline_adapters.py:790-810`):删除全部 chunks + 全部 ChatMessages +
  软删全部已抽取事件 → 全量重嵌入 + 全量重抽取;
- **每追加一条消息付 O(N) LLM 成本——记忆场景的第一操作就不可行。**

### C-5 [P1] chunk 身份不稳定

- client_key 是位置序号 `f"chunk-{len(items)}"`(`chunk.py:214,244,326`)→ 任何
  局部编辑使全部 ID 漂移;非托管路径用随机 uuid4
  (`_pipeline_adapters.py:1028-1029`);宿主消息 id >36 字符被静默替换。
- 修法:content-hash client_key。

### C-6 [P1] overlap 策略实现错误

`chunk.py:209-211` — overlap 在 assembly 之后前置追加:超出 max_tokens 且跨 chunk
累积;对话侧 overlap 静默未实现。

### C-7 [P1] token 计数三套系统互不一致 + 11MB tokenizer 入 wheel

Qwen tokenizer.json(11MB,硬编码进 wheel)/ 中文1.5字英文4字经验公式
(`utils/text.py:243`)/ tiktoken cl100k(`utils/text.py:234`)。修法:可注入
tokenizer,默认轻量。

### C-8 [P1] 用户参数被静默篡改

`assembler/generic.py:19` — `max(64, min(x, 1000))`:用户 max_tokens=4000 被静默
clamp 到 1000;section_max_tokens 被 clamp 到 512。ChunkOptions 声称 32–100_000。

### C-9 [P2] 其他

- HTML 解析:丢 href/img、包含 script/style、表格单元格粘连、pre 破坏;
- `". "` 切分英文缩写(Dr. Smith);time_window 无时间戳时静默降级;单条超长消息
  不切分;units 被静默按时间戳重排;preserve_raw 双倍内存;
- `modules/load/parser.py` 的 MarkdownParser 是漂移中的死代码副本,应删除。

### C-10 格式覆盖缺口

PDF / Office / JSON / CSV / 代码文件 / 图片 / URL 全部不支持;新增 SourceType 需要
改 enum + 物理表(`SourceEvent.article_id`/`conversation_id` 反多态专列)+ schema,
6+ 处硬编码改动。

---

## D. 与拟人记忆愿景的差距(算法架构级)

### D-1 记忆机制:全线缺失

| 拟人记忆要素 | 现状 | 证据 |
|---|---|---|
| 激活扩散/衰减 | 无——邻居枚举+阈值,跳数不影响分数 | `production.py:678-788` |
| 边权重参与打分 | 无——`EventEntity.weight` 恒 1.00,关系分只做图边展示 | `production.py:728, 785-787` |
| 时间衰减/新近性 | 无——`calculate_time_decay` 存在但**零调用点** | `utils/time.py:90` |
| 访问频率/强化 | 无——四个向量索引均无 access_count/last_accessed | `index_schemas.py:45-117` |
| 遗忘/记忆衰退 | 无——只有 generation 级全量替换可见性 | `search_scope.py:77-112` |
| 重要性权重 | 索引有 priority/level 字段但检索侧从不读 | `index_schemas.py:71-72,78,98` |
| 记忆巩固/摘要提升 | 有 parent_summary,但无层级化召回(不会"先中摘要再下钻") | `production.py:1315-1376` |
| 情节时间线 | production 的事项结果不填 timestamp;时间只做 scope 硬过滤 | `production.py:1174-1198`;`executors.py:90-91`;`scope.py:52-58` |

### D-2 "多跳循环"名不副实

- 六个内置 profile **全部 max_hops=1**(`profiles.py:157,216,289,341,392`;vector
  为 0),没有任何默认配置执行 ≥2 跳;
- `prompts/production.yaml:53, 81` 的 prompt 与 few-shot 全是 2-3 跳推理案例
  (Lothair II 的母亲、作曲家国籍)——**提示词在教模型做多跳,引擎只喂 1 跳可达
  的候选**;
- 即便调大 max_hops:A-1(池锁死)+ A-2(无激活传播)+ A-13(重复拉取)叠加,
  多跳既发现不了新东西也排不对序。

### D-3 记忆累积 vs 快照重建(对记忆引擎是根本性的)

- generation 全量替换:跨代实体是不同 entity_id(`saver.py:373` 稳定 key 含
  generation_id),不合并、不累积;
- 追加 1 条消息 = 全量重嵌入 + 全量重抽取(C-4);事件 ID 含 position/rank,任何
  插入都使 ID 漂移(B-6);
- 时间范围 scope 在 `event_entity_vectors` 上被显式关闭
  (`event_entity_repository.py:138, 160` `time_range=False`)、在 `entity_vectors`
  上完全不存在(A-4)——"按时间切片检索记忆"只在 event/chunk 层生效,图层穿透;
- `source_chunks` 的时间/类型 scope 靠关系库白名单灌 `Filter.one_of`
  (`source_chunk_repository.py:60-77, 140-150`),白名单无上限。

### D-4 图的表达力:二部图,无关系语义

- 无 entity-entity 边;抽取 prompt 明令禁止关系字段;`EventEntity` 无角色语义
  (谁是 actor/target/location);
- 12 个全局实体类型 append-only 半刚性(不能整体替换默认集,除
  `entity_types_mode="replace"`);
- 多模态在抽取侧被显式丢弃(`filter_image_sections`)。

---

## E. 工程/存储/运维层

### E-1 [P0] ParadeDB 完全绕过 schema 校验

`core/storage/schema.py:80` — provider 白名单
`("lancedb", "es", "pgvector", "oceanbase")` 缺 `"paradedb"` → 扫描结果为空 →
契约检查全部跳过、health 永远绿、向量维度不校验。且零 ParadeDB 集成测试。
修法:补白名单(或改为 registry 驱动)+ 至少一条集成测试。

### E-2 [P0] 补偿回滚写回无向量僵尸记录(静默数据损坏)

`compensation.py:22` — 补偿路径先 `get_many` 读旧值再回写,但:LanceDB
`get_documents` 投影时剔除 vector 列(`lancedb_store.py:788`);pgvector/OceanBase
`get_document` 硬编码 `include_vector=False`。回滚 = 删除后 upsert 无向量记录 →
记录存在但不可搜。修法:`get_many(include_vectors=True)` + "回写记录必须含向量"
断言。

### E-3 [P0] generation 清理竞态:先删向量后拿锁

`engine.py:1857-1867` — `_cleanup_generation` 在 `with_for_update` 复查
active_generation **之前**就执行了 `_delete_vector_groups`:竞态下 active
generation 的向量可能被删。修法:锁内复查通过后再删向量。

### E-4 [P1] 跨存储一致性:内存 best-effort 补偿,无 outbox

- REPAIR_GUIDE 明确要求 outbox/DURABLE_PROJECTION,现状是进程内补偿:补偿自身
  崩溃留孤儿;`index_rolled_back` 标记 retryable=True 但无任何清理触发;
- 失败详情压缩成 `f"{code}: {type(exc).__name__}"`(`engine.py:1999`),不可诊断。

### E-5 [P1] engine.py 神对象

2755 行、74 方法、81 处惰性导入(REPAIR_GUIDE 建议 ≤500 行/硬顶 800);
`_rollback_start`(`engine.py:367`)与 `aclose`(`engine.py:385`)字段清理清单已
出现漂移(前者漏 `_health_probe_task=None` 的显式复位路径差异)。建议按职责拆
GenerationReaper / SearchCoordinator / ProcessOperationRunner 等。

### E-6 [P1] 观测性

- 只有 OperationEvent/SearchEvent;显式五阶段 API(parse/chunk/index/extract)零
  引擎级事件;无 metrics/tracing 出口;trace_id/request_id 收集了从不传播;
- `_safe_error.py` 丢弃全部可诊断细节(建议结构化 SafeErrorDetail);
- `health(deep=False)` 名义浅探实际很重:4×COUNT + 全量 schema 反射
  (`engine.py:521-580`)。

### E-7 [P2] 性能与资源

- `fetch_relation_vectors` size=10000:每个扩展 hop 拉 ~40MB 向量进 Python 做
  numpy 余弦(`defaults.py:258`、`event_entity_repository.py:75`);关系扇出 N+1;
- **LanceDB `optimize()` 只在 extract 路径调用(`saver.py:536` 唯一调用点)——
  纯 ingest(不 extract)用户的 chunk 向量索引永远 brute-force 扫描**;
- 批量 magic number 不一致(1000/3000/5000/10000);
- 双层并发限制(run_batches × LimitedEmbeddingAdapter)有 ResourceBusyError
  风暴风险。

### E-8 [P2] 配置与测试

- 3 份重复的连接配置类(OceanBase 缺 timeout 字段);`from_env` 250 行手写解析;
  3 层凭证回退;ingest 便捷参数在 `chunk_options` 同时提供时被静默忽略
  (`engine.py:2591`);
- 死配置字段:`IndexOptions.refresh`、`RankingOptions.score_threshold`;
- 持久化 operation payload 无 schema_version 迁移钩子;
- 集成测试覆盖 6/20 后端组合且不可达即静默 skip;capability 是静态声明、无运行时
  探测(LanceDB FTS 构建失败仅 logger.debug;ParadeDB 从不检查 pg_search 已安装);
  `GRAPH_RELATION_LOOKUP` 在 `engine.py:317` 无条件注入。

---

## F. 行动建议(按优先级)

### F-1 P0 立即修(均为小改动,修完"图检索"才真正通电)

1. **拆池锁死**(A-1):`PooledCandidateSource` 未命中穿透真实索引,池只做 score
   cache——不改这条,三个生产 profile 的图检索等于关闭;
2. **阈值重标定**(A-3)到 `(1+cos)/2` 尺度,恢复过滤能力;
3. **实体规范化 NFKC+casefold**(B-1,函数已存在)+ `entity_repository` 补
   `append_scope_filters`(A-4);
4. **ParadeDB 加入白名单** + 集成测试(E-1);
5. **补偿读回带向量** + 断言(E-2);
6. `_cleanup_generation` 先锁后删向量(E-3);
7. LLM 精排容错(A-6):`strip("[]")`、越界丢弃、按名次生成递减分写回 `scores`
   (顺带修 A-5);`_llm_rank` 套 `asyncio.wait_for`(A-7)。

### F-2 短期(1-2 周量级)

- 接入:`engine.register_source_reader()` + SourceReader Protocol(C-1);
  Markdown fenced-code 状态机(C-2);content-hash client_key(C-5);去掉
  max_tokens 静默 clamp(C-8);删除 `modules/load/parser.py` 死副本;
- 抽取:回填 `Entity.description` + 用 name+type+description 做实体
  embedding(B-2);`max_failed_chunk_ratio`(B-5);软删时清 EventEntity(B-6);
  跳过 UUID 噪声 embed、修 N+1(B-8);修/删 priority 保护死逻辑(B-7);
- 检索:**最小激活模型**(A-2 修法)——从"图筛候选"迈向"局部激活"的最小一步;
  查询理解与 embedding 并行(A-13);event 模式 backfill 到 top_k(A-9);修池
  模式图边 relation 来源(A-10);清理假配置(A-11);
- 工程:结构化 SafeErrorDetail(E-6);LanceDB optimize 移入 index 路径(E-7);
  五阶段 API 补观测事件(E-6)。

### F-3 中期(架构级,对齐 index-anything / 记忆引擎愿景,建议纳入 REPAIR_GUIDE 1.0)

1. **增量记忆写路径**:对话 `append_units` 语义(只嵌入/抽取新增)、content-hash
   事件 ID、chunk 级增量 ingest(C-4 + B-6)——记忆引擎成立的前提;
2. **跨代实体合并**:`Entity.canonical_id` 别名图 + 接通已有的
   `similarity_threshold` 消歧机制(B-1),让实体随时间累积成强节点;
3. **记忆动力学**:接通 `calculate_time_decay`、加 access_count/last_accessed
   强化字段、按激活值的遗忘/降级(D-1)——与激活模型合成完整"局部激活";
4. **SourceKind 插件协议**消掉 SourceEvent 反多态列(C-10);`EventEntity.role`
   受控字段(actor/target/location/…)让二部图承载关系语义(D-4);
5. `sag_vector_outbox` 替代内存补偿(E-4);engine.py 按职责拆分(E-5);搜索
   会话改 id-list + hydrate 真分页(A-15);
6. 层级化召回:parent 摘要真正参与"先粗后细"下钻(或降级 parent 为文档摘要,
   停止付无用存储成本)(B-4);
7. 运行时 capability 探测 + 向量存储契约测试套件(E-8)。

---

## 总评

工程骨架(fence、fail-closed 校验、durable operations)是认真做的,但**算法主张与
实现之间存在一条系统性断层**:图、多跳、激活、权重、时间这些愿景核心概念,在代码
里要么被池/阈值/1-hop 默认值实际关闭,要么只有字段没有读者。F-1 清单大多是小改动,
修完之后"SAG 作为索引-召回范式"才算真正通电;记忆引擎方向需要 F-3 的增量写路径 +
实体累积 + 记忆动力学三件套,这三件在当前架构里是零基础。
