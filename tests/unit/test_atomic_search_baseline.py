"""迁移常驻护栏：atomic 检索的端到端基线。

约束 1（见 ``ATOMIC_TO_PRODUCTION_MIGRATION.md``）要求 atomic 的检索行为在并入
``modules/search/base.py`` 后逐项不变。traits 与两个 hook 都是私有接缝，没有 schema
校验——接缝改错了，除了这个测试没有别的东西会响。

这里用确定性的仓储/LLM/embedding 替身跑完整条链路，断言有序的 event_ids /
chunk_ids，并逐条钉死 atomic 区别于 production 的行为：

- D1  标题向量召回（``search_similar_by_title``，而非 ``_by_content``）
- D4  entity→event 通道不套 ``recall.event.vector_threshold``
- D6  NER 抽不到实体时整个实体通道放弃，不降级到实体名 BM25
- D8  图扩展走关系表全量 distinct（``event_entity_relations``），不走向量关系索引
- D11 送进 LLM 的候选行只有 content，不带 title
- D19 NER 结构化输出无效时报错而非降级
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest

from aimlab.sag.exceptions import LLMStructuredOutputError
from aimlab.sag.modules.search.catalog import builtin_executor_specs
from aimlab.sag.modules.search.orchestrator import SearchOrchestrator
from aimlab.sag.modules.search.registry import SearchExecutorRegistry, SearchProfileRegistry
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope

# 事项标题向量与 query 向量 [1,0] 的余弦即 x 分量，故分数 = 第一维。
EVENTS: dict[str, dict[str, Any]] = {
    "e1": {"title": "直连命中", "content": "alpha 内容一", "chunk_id": "c1", "score": 0.90},
    "e2": {"title": "直连次之", "content": "alpha 内容二", "chunk_id": "c2", "score": 0.80},
    "e3": {"title": "实体路由", "content": "beta 内容三", "chunk_id": "c3", "score": 0.30},
    "e4": {"title": "图扩展", "content": "gamma 内容四", "chunk_id": "c4", "score": 0.20},
    "e5": {"title": "不可达", "content": "delta 内容五", "chunk_id": "c5", "score": 0.10},
}
# 关系表：e1/e3 挂 en-alpha，e4 挂 en-beta；e2 无实体；e5 完全孤立。
RELATIONS: list[dict[str, Any]] = [
    {"event_id": "e1", "entity_id": "en-alpha", "description": "e1-alpha"},
    {"event_id": "e3", "entity_id": "en-alpha", "description": "e3-alpha"},
    {"event_id": "e1", "entity_id": "en-beta", "description": "e1-beta"},
    {"event_id": "e4", "entity_id": "en-beta", "description": "e4-beta"},
]


def _event_row(event_id: str) -> dict[str, Any]:
    row = EVENTS[event_id]
    return {
        "event_id": event_id,
        "data_source_id": "ds",
        "source_id": "s1",
        "chunk_id": row["chunk_id"],
        "title": row["title"],
        "content": row["content"],
    }


class BaselineEvents:
    def __init__(self) -> None:
        self.title_calls: list[dict[str, Any]] = []
        self.content_calls = 0

    async def search_similar_by_title(
        self,
        query_vector: list[float],
        *,
        k: int = 10,
        event_ids: list[str] | None = None,
        exclude_event_ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del query_vector, kwargs
        self.title_calls.append({"k": k, "event_ids": event_ids, "exclude": exclude_event_ids})
        excluded = set(exclude_event_ids or ())
        wanted = set(event_ids) if event_ids is not None else None
        rows = [
            {**_event_row(event_id), "score": EVENTS[event_id]["score"]}
            for event_id in EVENTS
            if event_id not in excluded and (wanted is None or event_id in wanted)
        ]
        rows.sort(key=lambda row: -row["score"])
        return rows[:k]

    async def search_similar_by_content(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del args, kwargs
        self.content_calls += 1
        return []

    async def search_bm25_by_text(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del args, kwargs
        return []

    async def get_events_by_ids(self, event_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        return [_event_row(event_id) for event_id in event_ids if event_id in EVENTS]

    async def get_events_by_chunk_ids(
        self, chunk_ids: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del kwargs
        wanted = set(chunk_ids)
        return [
            _event_row(event_id) for event_id in EVENTS if EVENTS[event_id]["chunk_id"] in wanted
        ]


class BaselineEntities:
    def __init__(self) -> None:
        self.batch_calls: list[int] = []
        self.bm25_calls = 0

    async def search_similar_batch(
        self, vectors: list[list[float]], *, k: int = 5, **kwargs: Any
    ) -> list[dict[str, Any]]:
        del vectors, kwargs
        self.batch_calls.append(k)
        return [{"entity_id": "en-alpha", "name": "Alpha", "score": 0.95}]

    async def search_by_query_bm25(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del args, kwargs
        self.bm25_calls += 1
        return [{"entity_id": "en-beta", "name": "Beta", "score": 0.5}]

    async def get_entities_by_ids(self, entity_ids: list[str], **kwargs: Any) -> list[dict]:
        del kwargs
        return [{"entity_id": entity_id, "name": entity_id} for entity_id in entity_ids]


class BaselineVectorRelations:
    """向量关系索引：atomic 绝不能碰它（D8）。"""

    def __init__(self) -> None:
        self.calls = 0

    async def score_relations_by_event_ids(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del args, kwargs
        self.calls += 1
        return []

    async def get_relations_by_entity_ids_limited(
        self, entity_ids: list[str], *, per_entity_limit: int, **kwargs: Any
    ) -> list[dict[str, Any]]:
        del per_entity_limit, kwargs
        wanted = set(entity_ids)
        return [row for row in RELATIONS if row["entity_id"] in wanted]


class BaselineRelationalRelations:
    def __init__(self) -> None:
        self.relation_calls: list[list[str]] = []
        self.event_calls: list[list[str]] = []

    async def fetch_relations_by_event_ids(
        self, event_ids: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        del kwargs
        self.relation_calls.append(list(event_ids))
        wanted = set(event_ids)
        return [row for row in RELATIONS if row["event_id"] in wanted]

    async def fetch_event_ids_for_entities(self, entity_ids: list[str], **kwargs: Any) -> list[str]:
        del kwargs
        wanted = set(entity_ids)
        return list(
            dict.fromkeys(row["event_id"] for row in RELATIONS if row["entity_id"] in wanted)
        )


class BaselineChunks:
    storage_mode = "normal"

    def __init__(self) -> None:
        self.fallback_calls = 0

    async def get_chunks_by_ids(self, chunk_ids: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        return [
            {
                "chunk_id": chunk_id,
                "source_id": "s1",
                "data_source_id": "ds",
                "heading": f"heading {chunk_id}",
                "content": f"content {chunk_id}",
            }
            for chunk_id in chunk_ids
        ]

    async def search_similar_by_content(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del args, kwargs
        self.fallback_calls += 1
        return []


class BaselineEmbedding:
    async def generate(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0]

    async def batch_generate(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class BaselineLLM:
    """NER 返回固定实体；精选按候选顺序倒序回传，以证明 LLM 名次真的决定最终顺序。"""

    def __init__(self, *, entities: list[str] | None = None) -> None:
        self.entities = ["Alpha"] if entities is None else entities
        self.rank_prompts: list[str] = []

    async def chat_with_schema(self, messages, response_schema=None, **kwargs: Any):
        del kwargs
        required = (response_schema or {}).get("required") or ()
        if "named_entities" in required:
            return {"named_entities": list(self.entities)}
        rendered = "\n".join(str(message.content) for message in messages)
        self.rank_prompts.append(rendered)
        indexes = sorted({int(item) for item in re.findall(r"\[(\d+)\]", rendered)}, reverse=True)
        return {"useful_relations": [f"[{index}]" for index in indexes]}


class BaselineStack:
    def __init__(self, *, llm: BaselineLLM | None = None) -> None:
        self.events = BaselineEvents()
        self.entities = BaselineEntities()
        self.event_entities = BaselineVectorRelations()
        self.event_entity_relations = BaselineRelationalRelations()
        self.source_chunks = BaselineChunks()
        self.llm = llm or BaselineLLM()
        self.repositories = SimpleNamespace(
            events=self.events,
            entities=self.entities,
            event_entities=self.event_entities,
            event_entity_relations=self.event_entity_relations,
            source_chunks=self.source_chunks,
        )

    def orchestrator(self) -> SearchOrchestrator:
        from aimlab.sag.core.prompt.manager import PromptManager

        specs = builtin_executor_specs(
            session_factory=object(),
            repositories=self.repositories,
            embedding=BaselineEmbedding(),
            llm=self.llm,
            prompts=PromptManager(language="zh"),
        )
        return SearchOrchestrator(
            profiles=SearchProfileRegistry.with_builtins(),
            executors=SearchExecutorRegistry(specs),
        )

    async def search(self, **options: Any):
        return await self.orchestrator().search(
            SearchRequest(
                query="alpha 是什么",
                scope=SearchScope(data_source_ids=("ds",)),
                options=SearchOptions(strategy="atomic", **options),
            )
        )


async def test_atomic_event_baseline_is_ordered_by_llm_selection() -> None:
    stack = BaselineStack()
    result = await stack.search(return_type="event")

    # 候选集：e1/e2 直连命中；e3 只能靠 entity→event（0.30 低于 event 阈值 0.40，
    # D4 不过滤才进得来）；e4 靠关系表图扩展；e5 无实体且分数过低，不可达。
    # LLM 精选倒序回传，最终顺序即候选顺序的逆序。
    assert [hit.id for hit in result.events] == ["e4", "e3", "e2", "e1"]
    # 方括号索引契约不产分。
    assert all(hit.score is None for hit in result.events)
    assert all(hit.metadata["score_source"] == "llm" for hit in result.events)
    assert result.events[1].metadata["vector_score"] == pytest.approx(0.30)
    assert result.stats["strategy"]["resolved"] == "atomic"
    assert result.stats["ranking"]["method"] == "llm"
    # 三条通道各自有贡献，基线不会因为某条通道整体失效而悄悄仍然通过。
    assert result.stats["recall"] == {
        "event_vector": {"candidate_count": 2},
        "entity_event": {"candidate_count": 2},
        "graph": {"candidate_count": 1},
    }


async def test_atomic_chunk_baseline_maps_events_to_chunks_in_order() -> None:
    stack = BaselineStack()
    result = await stack.search(return_type="chunk")

    assert [hit.id for hit in result.chunks] == ["c4", "c3", "c2", "c1"]


async def test_atomic_ranked_candidates_precede_final_top_k() -> None:
    options = {"return_type": "event", "top_k": 1, "ranking": {"llm_select_top_n": 4}}
    off = await BaselineStack().search(**options)
    on = await BaselineStack().search(**options, output={"include_ranked_candidates": True})
    assert on.events == off.events
    assert len(on.events) == 1
    assert [item["id"] for item in on.stats["ranked_candidates"]] == ["e4", "e3", "e2", "e1"]
    assert [item["chunk_id"] for item in on.stats["ranked_candidates"]] == ["c4", "c3", "c2", "c1"]


async def test_atomic_recalls_on_title_vectors_only() -> None:
    """D1：atomic 全程走 ``search_similar_by_title``，不碰内容向量。"""

    stack = BaselineStack()
    await stack.search(return_type="event")

    assert stack.events.title_calls
    assert stack.events.content_calls == 0


async def test_atomic_expands_through_the_relational_relation_table() -> None:
    """D8：图扩展只读关系表，向量关系索引一次都不能被调用。"""

    stack = BaselineStack()
    await stack.search(return_type="event")

    assert stack.event_entity_relations.relation_calls
    assert stack.event_entities.calls == 0


async def test_atomic_entity_channel_takes_full_top_k_per_entity() -> None:
    """D7：逐实体取满 ``recall.entity.top_k``，不用 base 默认的 5 封顶。"""

    stack = BaselineStack()
    await stack.search(return_type="event")

    assert stack.entities.batch_calls == [20]


async def test_atomic_gives_up_entity_channel_when_ner_finds_nothing() -> None:
    """D6：NER 空 → 整个实体通道放弃，绝不降级到实体名 BM25。"""

    stack = BaselineStack(llm=BaselineLLM(entities=[]))
    result = await stack.search(return_type="event")

    assert stack.entities.bm25_calls == 0
    assert stack.entities.batch_calls == []
    # 直连通道照常工作，结果不为空。
    assert result.events


async def test_atomic_llm_candidates_carry_content_without_title() -> None:
    """D11：送进精选的候选行只有 content。"""

    stack = BaselineStack()
    await stack.search(return_type="event")

    prompt = stack.llm.rank_prompts[0]
    assert "alpha 内容一" in prompt
    assert "直连命中" not in prompt


async def test_atomic_raises_when_query_understanding_output_is_invalid() -> None:
    """D19：NER 结构化输出无效即报错，不降级为直接召回。"""

    class BrokenLLM(BaselineLLM):
        async def chat_with_schema(self, messages, response_schema=None, **kwargs: Any):
            del messages, kwargs
            required = (response_schema or {}).get("required") or ()
            if "named_entities" in required:
                raise LLMStructuredOutputError(code="invalid_json")
            return {"useful_relations": []}

    stack = BaselineStack(llm=BrokenLLM())
    with pytest.raises(LLMStructuredOutputError):
        await stack.search(return_type="event")
