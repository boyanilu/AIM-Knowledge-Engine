"""Standalone extraction through real SQLite and LanceDB with offline model stubs."""

import asyncio
import json
from decimal import Decimal

import pytest
import test_offline_pipeline as offline
from sqlalchemy import select
from test_offline_pipeline import _config, _FakeEmbeddingClient
from test_offline_pipeline import stub_ai as stub_ai
from test_tabular_record_groups import _document_source, _rows

from aimlab.sag import DataEngine
from aimlab.sag.core.ai.base import BaseLLMClient, LLMRetryClient
from aimlab.sag.db import ArticleSection, Entity, EntityType, EventEntity, SourceChunk, SourceEvent
from aimlab.sag.exceptions import LLMInvalidRequestError
from aimlab.sag.modules.extract.saver import EventSaver
from aimlab.sag.pipeline import (
    ChunkOptions,
    DocumentSource,
    ExtractionOptions,
    IndexOptions,
    PersistedChunkSelector,
    SourceDescriptor,
)
from aimlab.sag.pipeline.errors import (
    ExtractionBatchFailure,
    StageInputError,
    StalePipelineReferenceError,
)
from aimlab.sag.pipeline.options import ExtractionExecutionOptions, ExtractionLimits

_OPTIONS = ExtractionOptions(contract="minimal")


def _engine(tmp_path):
    return DataEngine(_config(tmp_path), data_source_id="demo", health_check=False)


async def _index(engine, count, *, source_id="doc"):
    source = DocumentSource(
        content="\n\n".join(
            f"# Section {i}\nAcme Corp completed the funding round for project {i}."
            for i in range(count)
        ),
        descriptor=SourceDescriptor(
            source_type="article", data_source_id="demo", source_id=source_id
        ),
    )
    ref = await engine.ingest(
        source,
        chunk_options=ChunkOptions(strategy="heading_strict"),
        index_options=IndexOptions(replace_policy="replace_current"),
    )
    assert len(ref.chunk_ids) == count
    return ref


async def _active_snapshot(engine, *, source_id="doc"):
    async with engine._session_factory() as session:
        rows = (
            await session.execute(
                select(
                    SourceEvent.id, SourceEvent.chunk_id, SourceEvent.status, SourceEvent.rank
                ).where(SourceEvent.source_id == source_id)
            )
        ).all()
        active = {row.chunk_id: row.id for row in rows if row.status != "DELETED"}
        ranks = {row.id: row.rank for row in rows if row.status != "DELETED"}
        assert sorted(ranks.values()) == list(range(len(active)))
        links = (
            await session.execute(
                select(EventEntity.id, EventEntity.event_id).where(
                    EventEntity.event_id.in_([row.id for row in rows])
                )
            )
        ).all()
    active_links = {link.id for link in links if link.event_id in active.values()}
    assert active_links
    for repo, ids, expected in (
        (engine._repositories.events, [row.id for row in rows], set(active.values())),
        (engine._repositories.event_entities, [link.id for link in links], active_links),
    ):
        records = await repo.vector_store.get_many(repo.INDEX_NAME, ids)
        assert {record.id for record in records} == expected
        if repo is engine._repositories.events:
            assert {record.id: record.payload["rank"] for record in records} == ranks
    return active


async def test_partial_refresh_preserves_unselected_events_and_rejects_stale_targets(
    tmp_path, stub_ai
):
    async with _engine(tmp_path) as engine:
        previous = await _index(engine, 1)
        ref = await _index(engine, 2)
        await engine.extract(ref, _OPTIONS)
        before = await _active_snapshot(engine)
        first, second = ref.chunk_ids
        selector = PersistedChunkSelector(
            data_source_id="demo", chunk_ids=(first,), expected_chunk_version=ref.chunk_version
        )
        mixed = (first, previous.chunk_ids[0])
        for target in (
            ref.model_copy(update={"chunk_ids": (first,)}),
            ref.model_copy(update={"chunk_ids": mixed}),
            selector.model_copy(update={"chunk_ids": mixed}),
        ):
            with pytest.raises(StalePipelineReferenceError):
                await engine.extract(target, _OPTIONS)
        with pytest.raises(StageInputError):
            await engine.extract(
                selector, _OPTIONS.model_copy(update={"enable_parent_summary": True})
            )

        adapter = engine._extract_adapter
        config = adapter._build_config(await adapter._resolve(ref), _OPTIONS)
        with pytest.raises(StalePipelineReferenceError):
            await adapter.extractor.extract_batch(config.model_copy(update={"chunk_ids": mixed}))
        with pytest.raises(StalePipelineReferenceError):
            await adapter.extractor._save_events(
                [], config.model_copy(update={"chunk_ids": (first,)})
            )
        assert await _active_snapshot(engine) == before
        result = await engine.extract(selector, _OPTIONS)
        assert result.chunk_ids == (first,)
        assert result.event_ids[0] != before[first]
        assert result.stats["source_status"] == "unchanged"
    async with _engine(tmp_path) as engine:
        assert await _active_snapshot(engine) == {
            first: result.event_ids[0],
            second: before[second],
        }
        with pytest.MonkeyPatch.context() as empty:
            empty.setattr(
                offline, "_CANNED_EXTRACTION", {"type": "response", "data": {"items": []}}
            )
            assert not (await engine.extract(selector, _OPTIONS)).event_ids
        assert await _active_snapshot(engine) == {second: before[second]}
        full = await engine.extract(ref, _OPTIONS)
        assert set((await _active_snapshot(engine)).values()) == set(full.event_ids)
        summarized = await engine.extract(
            ref, _OPTIONS.model_copy(update={"enable_parent_summary": True})
        )
        assert summarized.parent_event_ids
        with pytest.raises(StageInputError) as exc:
            await engine.extract(selector, _OPTIONS)
        assert exc.value.code == "partial_summary_not_supported"


@pytest.mark.parametrize("pause", ["embedding", "ping", "sql", "partial"])
async def test_direct_task_cancel_rolls_back_relations_and_vectors(tmp_path, stub_ai, pause):
    async with _engine(tmp_path) as engine:
        ref = await _index(engine, 2 if pause == "partial" else 1)
        await engine.extract(ref, _OPTIONS)
        before = await _active_snapshot(engine)
        entered, release = asyncio.Event(), asyncio.Event()
        with pytest.MonkeyPatch.context() as timing:
            if pause == "embedding":
                target, method = _FakeEmbeddingClient, "batch_generate"
            elif pause in {"ping", "partial"}:
                target, method = engine._repositories.events.vector_store, "ping"
            else:
                target, method = EventSaver, "_save_to_database"
            original = getattr(target, method)

            async def delayed(*args, **kwargs):
                result = await original(*args, **kwargs)
                entered.set()
                await release.wait()
                return result

            timing.setattr(target, method, delayed)
            selection = ref
            if pause == "partial":
                selection = PersistedChunkSelector(
                    data_source_id="demo", chunk_ids=ref.chunk_ids[:1]
                )
                timing.setattr(
                    offline, "_CANNED_EXTRACTION", {"type": "response", "data": {"items": []}}
                )
                restoring, resume = asyncio.Event(), asyncio.Event()
                restore = EventSaver._restore_event_relations

                async def delay_restore(*args, **kwargs):
                    restoring.set()
                    await resume.wait()
                    return await restore(*args, **kwargs)

                timing.setattr(EventSaver, "_restore_event_relations", delay_restore)
            task = asyncio.create_task(engine.extract(selection, _OPTIONS))
            await asyncio.wait_for(entered.wait(), timeout=20)
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            if pause == "partial":
                await asyncio.wait_for(restoring.wait(), timeout=20)
                task.cancel()
                await asyncio.sleep(0)
                resume.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=20)
    async with _engine(tmp_path) as engine:
        assert await _active_snapshot(engine) == before
        result = await engine.extract(ref, _OPTIONS)
        assert set((await _active_snapshot(engine)).values()) == set(result.event_ids)


@pytest.mark.parametrize("same_source", [True, False])
async def test_concurrent_standalone_cancel_cannot_restore_over_a_new_snapshot(
    tmp_path, stub_ai, same_source
):
    async with _engine(tmp_path) as engine:
        first = await _index(engine, 1)
        second = first if same_source else await _index(engine, 1, source_id="other")
        await engine.extract(first, _OPTIONS)
        previous = await _active_snapshot(engine)
        replacement = {
            "title": "New measurement",
            "content": "A new entity is common to both extractions.",
            "entities": [{"type": "organization", "name": "Shared", "description": "common"}],
        }
        stub_ai.setattr(
            offline, "_CANNED_EXTRACTION", {"type": "response", "data": {"items": [replacement]}}
        )
        writing, queued, snapshot = asyncio.Event(), asyncio.Event(), asyncio.Event()
        commit = EventSaver.commit
        capture = EventSaver._active_event_state_for_sources
        sync = EventSaver._sync_to_vector_store

        async def observe_commit(self, *args, **kwargs):
            if writing.is_set():
                queued.set()
            return await commit(self, *args, **kwargs)

        async def observe_capture(self, *args, **kwargs):
            if writing.is_set():
                snapshot.set()
            return await capture(self, *args, **kwargs)

        async def pause_first_writer(self, *args, **kwargs):
            if not writing.is_set():
                writing.set()
                await asyncio.Event().wait()
            return await sync(self, *args, **kwargs)

        stub_ai.setattr(EventSaver, "commit", observe_commit)
        stub_ai.setattr(EventSaver, "_active_event_state_for_sources", observe_capture)
        stub_ai.setattr(EventSaver, "_sync_to_vector_store", pause_first_writer)
        first_task = asyncio.create_task(engine.extract(first, _OPTIONS))
        await asyncio.wait_for(writing.wait(), timeout=20)
        second_task = asyncio.create_task(engine.extract(second, _OPTIONS))
        await asyncio.wait_for(queued.wait(), timeout=20)
        assert not snapshot.is_set()
        first_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first_task, timeout=20)
        result = await asyncio.wait_for(second_task, timeout=20)
        assert snapshot.is_set()
    async with _engine(tmp_path) as engine:
        if not same_source:
            assert await _active_snapshot(engine) == previous
        assert await _active_snapshot(engine, source_id=second.source_id) == {
            second.chunk_ids[0]: result.event_ids[0]
        }
        repo = engine._repositories.entities
        vectors = await repo.vector_store.get_many(repo.INDEX_NAME, list(result.entity_ids))
        assert len(vectors) == len(result.entity_ids) == 1
        assert vectors[0].id == result.entity_ids[0]


async def test_oversized_recovery_preserves_previously_published_snapshot(tmp_path, stub_ai):
    calls = []

    async def rejected_full_input(self, messages, **kwargs):
        body = json.loads(messages[-1].content)["data"]["items"][0]["content"]
        calls.append(len(body))
        if len(body) >= 200:
            raise LLMInvalidRequestError("anonymous 400")
        return offline._CANNED_EXTRACTION

    async with _engine(tmp_path) as engine:
        source = DocumentSource(
            content="x" * 200,
            descriptor=SourceDescriptor(
                source_type="article", data_source_id="demo", source_id="doc"
            ),
        )
        ref = await engine.ingest(source)
        await engine.extract(ref, _OPTIONS)
        before = await _active_snapshot(engine)
        for client in (BaseLLMClient, LLMRetryClient):
            stub_ai.setattr(client, "chat_with_schema", rejected_full_input)
        options = ExtractionOptions(
            contract="minimal",
            limits=ExtractionLimits(max_events_per_chunk=1),
            execution=ExtractionExecutionOptions(
                request_rejection_retries=0, request_recovery_min_chars=100
            ),
            max_retries=0,
        )
        with pytest.raises(ExtractionBatchFailure) as exc:
            await engine.extract(ref, options)
        assert calls == [200, 100, 100]
        assert exc.value.failures[0].code == "max_events_exceeded"
        adapter = engine._extract_adapter
        config = adapter._build_config(await adapter._resolve(ref), options)
        prepared = [
            SourceEvent(
                id=f"prepared-{index}",
                data_source_id="demo",
                source_type="ARTICLE",
                source_id="doc",
                chunk_id=ref.chunk_ids[0],
            )
            for index in range(2)
        ]
        with pytest.raises(StageInputError) as stale:
            await adapter.extractor._save_events(prepared, config)
        assert stale.value.code == "max_events_exceeded"
        assert await _active_snapshot(engine) == before


def _rich_event(body, *children, entity="cloth", entity_type="metric", ordinal=1):
    return {
        "title": "Measurement",
        "reason": "audit-only marker",
        "content": body,
        "references": [ordinal],
        "entities": [{"type": entity_type, "name": entity, "description": "measured value"}],
        "children": list(children),
    }


async def test_reopened_tree_preserves_typed_entities_but_no_nested_reason(tmp_path, stub_ai):
    items = [
        _rich_event(
            "First",
            _rich_event("Second", _rich_event("Third", entity="十二"), entity="2000kg"),
            entity="7",
        ),
        _rich_event("Fractional", entity="2000.5kg"),
        _rich_event("Year", entity="2000年"),
        _rich_event("Tens", entity="十九"),
        _rich_event("Compact", entity="2万元", entity_type="invoice_total"),
        _rich_event("Spaced", entity="2 万元", entity_type="invoice_total"),
    ]
    stub_ai.setattr(offline, "_CANNED_EXTRACTION", {"type": "response", "data": {"items": items}})
    async with _engine(tmp_path) as engine:
        ref = await _index(engine, 1)
        async with engine._session_factory() as session:
            session.add(
                EntityType(
                    id="invoice-type",
                    scope="source",
                    data_source_id="demo",
                    type="invoice_total",
                    name="Invoice total",
                    value_constraints={"type": "int", "unit": "万元"},
                )
            )
            await session.commit()
        result = await engine.extract(ref, ExtractionOptions(max_retries=0))
        assert len(result.event_ids) == 8
    async with _engine(tmp_path) as engine:
        async with engine._session_factory() as session:
            events = (
                await session.scalars(
                    select(SourceEvent).where(SourceEvent.id.in_(result.event_ids))
                )
            ).all()
            assert len(events) == 8
            assert max(event.level for event in events) == 2
            for event in events:
                assert "audit-only marker" not in str(event.extra_data)
                assert '"reason"' not in json.dumps(event.extra_data)
            links = (
                await session.scalars(
                    select(EventEntity).where(EventEntity.event_id.in_(result.event_ids))
                )
            ).all()
            assert {link.event_id for link in links} == set(result.event_ids)
            values = {row.name: row for row in await session.scalars(select(Entity))}
            assert values["7"].int_value == 7
            assert values["十二"].int_value == 12 and values["十九"].int_value == 19
            assert (values["2000kg"].int_value, values["2000kg"].value_unit) == (2000, "kg")
            assert values["2000.5kg"].float_value == Decimal("2000.5")
            assert values["2000年"].datetime_value.year == 2000
            for name in ("2万元", "2 万元"):
                value = values[name]
                assert (value.int_value, value.value_unit, value.value_raw) == (2, "万元", name)
        rows = await engine.read_evidence("doc", ref.chunk_ids)
        assert [len(event.entities) for row in rows for event in row.events] == [1] * 8
        repo = engine._repositories.events
        vectors = await repo.vector_store.get_many(repo.INDEX_NAME, list(result.event_ids))
        assert len(vectors) == 8
        for vector in vectors:
            extra = vector.payload["extra_data"]
            raw = (json.loads(extra) if isinstance(extra, str) else extra)["raw_data"]
            assert "audit-only marker" not in str(raw)
            assert '"reason"' not in json.dumps(raw)


async def test_workbook_filter_preserves_independent_child_after_reopen(tmp_path, stub_ai):
    rows = _rows()
    rows[2][4:6] = rows[6][4:6] = ["low", "high"]
    rows[3][3:6] = [12, 1.24, 1.96]
    async with _engine(tmp_path) as engine:
        await engine.ensure_data_source("Local")
        source = _document_source(tmp_path, rows=rows)
        chunks = await engine.chunk(await engine.parse(source), ChunkOptions(max_tokens=800))
        target = next(
            c for c in chunks.chunks if c.metadata.get("identity_value") == "windproof-60"
        )
        ref = await engine.index(
            chunks,
            SourceDescriptor(source_type="article", data_source_id="demo", source_id="doc"),
        )
        chunk_id = ref.client_key_to_chunk_id[target.client_key]
        async with engine._session_factory() as session:
            stored = await session.get(SourceChunk, chunk_id)
            sections = (
                await session.scalars(
                    select(ArticleSection)
                    .where(ArticleSection.id.in_(stored.references))
                    .order_by(ArticleSection.rank)
                )
            ).all()
            ordinal = next(i for i, row in enumerate(sections, 1) if "1.24" in row.content)
        items = [
            _rich_event(
                "Quantity: 99.", _rich_event("Weight: 12kg", ordinal=ordinal), ordinal=ordinal
            ),
            *[
                _rich_event(body, ordinal=ordinal)
                for body in ("Weight: 99kg", "1.2", "1.20", "2.0", "2")
            ],
        ]
        stub_ai.setattr(
            offline, "_CANNED_EXTRACTION", {"type": "response", "data": {"items": items}}
        )
        result = await engine.extract(
            PersistedChunkSelector(data_source_id="demo", chunk_ids=(chunk_id,)),
            ExtractionOptions(max_retries=0),
        )
        assert result.stats["validation_issue_counts"]["table_number_not_grounded"] == 4
    async with _engine(tmp_path) as engine:
        async with engine._session_factory() as session:
            events = (await session.scalars(select(SourceEvent))).all()
            assert {event.content for event in events} == {"Weight: 12kg", "1.2", "2.0"}
            assert all(event.parent_id is None and event.level == 0 for event in events)
