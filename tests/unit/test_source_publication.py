"""Publication and deletion must preserve the last complete view of every input."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select
from test_offline_pipeline import _config
from test_offline_pipeline import stub_ai as stub_ai

import aimlab.sag._operation_store as operation_store
import aimlab.sag._pipeline_adapters as adapters
from aimlab.sag import DataEngine
from aimlab.sag._stage_commit import _StageGate
from aimlab.sag.core.adapters import VectorRecord
from aimlab.sag.db import (
    Article,
    ArticleSection,
    ChatConversation,
    DataSource,
    Entity,
    EventEntity,
    SAGOperation,
    SourceChunk,
    SourceEvent,
)
from aimlab.sag.exceptions import OperationConflictError, StaleFenceError
from aimlab.sag.operations import (
    DeleteDataSourceRequest,
    DeleteSourceRequest,
    OperationContext,
    ProcessSourceRequest,
)
from aimlab.sag.partitions import PartitionWriter, PublishedPartition
from aimlab.sag.pipeline import (
    ArticleSource,
    ChunkOptions,
    ChunkSetRef,
    ConversationSource,
    ExtractionError,
    ExtractionOptions,
    IndexOptions,
    ParsedUnit,
    SourceDescriptor,
)
from aimlab.sag.pipeline import IndexError as PipelineIndexError
from aimlab.sag.readers import ContentQueries

pytestmark = pytest.mark.usefixtures("stub_ai")


def _context(token: int, *, isolated=True):
    return OperationContext(
        operation_id=f"command-{token}",
        idempotency_key=f"key-{token}",
        request_digest="a" * 64,
        owner_id="worker",
        fence_scope="P",
        fence_token=token,
        isolation="input" if isolated else None,
    )


def _article(content, *, partition="P", title="Report"):
    return ArticleSource(
        descriptor=SourceDescriptor(
            data_source_id=partition, source_id="A", source_type="article", title=title
        ),
        content=content,
        format_hint="markdown",
    )


def _process(token, body, policy="replace_current", *, isolated=True, **kwargs):
    return ProcessSourceRequest(
        context=_context(token, isolated=isolated),
        source=_article(body, title=f"Report {token}"),
        index_options=IndexOptions(replace_policy=policy),
        extraction_options=ExtractionOptions(contract="minimal"),
        **kwargs,
    )


def _delete(token, source="A", *, isolated=True):
    return DeleteSourceRequest(
        context=_context(token, isolated=isolated), data_source_id="P", source_id=source
    )


@pytest.mark.parametrize("batch_limit", [1, 500])
async def test_delete_only_retires_entities_unlinked_from_its_input(
    tmp_path, monkeypatch, batch_limit
):
    monkeypatch.setattr(operation_store, "_DELETE_BATCH_SIZE", batch_limit)
    children = [f"child-{i:04}" for i in range(batch_limit + 1)]
    linked = [f"entity-{key}" for key in children]
    links = [f"link-{key}" for key in children]
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        sessions = engine.resources.relational.session_factory()
        async with sessions.begin() as session:
            writer = PartitionWriter(session, "P")
            await writer.reserve("document")
            await writer.add("articles", id="A", title="document")
            fields = {
                "article_id": "A",
                "source_type": "ARTICLE",
                "source_id": "A",
                "title": "Event",
                "summary": "",
                "content": "Body",
            }
            await writer.add("events", id="root", **fields)
            for key in children:
                await writer.add("events", id=key, parent_id="root", level=1, **fields)
            await writer.add("types", id="type", type="item", name="Item")
            for key in [*linked, "independent"]:
                await writer.add(
                    "entities",
                    id=key,
                    entity_type_id="type",
                    type="item",
                    name=key,
                    normalized_name=key,
                )
            for edge, event, entity in zip(links, children, linked, strict=True):
                await writer.add("event_entities", id=edge, event_id=event, entity_id=entity)
            await writer.finish()

        vector = engine.resources.vector
        groups = {
            "entity_vectors": [*linked, "independent"],
            "event_vectors_wide": ["root", *children],
            "event_entity_vectors": links,
        }
        for index, keys in groups.items():
            vectors = {"vector": [0.25] * 32}
            if index == "event_vectors_wide":
                vectors = {"content_vector": [0.25] * 32, "title_vector": [0.25] * 32}
            records = [VectorRecord(key, {"data_source_id": "P"}, vectors) for key in keys]
            assert not (await vector.upsert(index, records)).failed_items

        async def check(deleted):
            async with sessions() as session:
                for model, index in zip((Entity, SourceEvent, EventEntity), groups, strict=True):
                    expected = (
                        set(groups[index])
                        if not deleted
                        else ({"independent"} if model == Entity else set())
                    )
                    assert set(await session.scalars(select(model.id))) == expected
                    assert {
                        row.id for row in await vector.get_many(index, groups[index])
                    } == expected

        await check(deleted=False)
        missing = await engine.delete_source(_delete(1, "B"))
        assert missing.result["deleted_entities"] == 0
        await check(deleted=False)
        removed = await engine.delete_source(_delete(2))
        assert removed.status == "succeeded", removed.failure_message
        assert removed.result["deleted_entities"] == len(linked)
        assert removed.result["deleted_events"] == len(children) + 1
        await check(deleted=True)


async def test_delete_handles_cycles_and_rejects_cascades_outside_the_target(tmp_path):
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        await engine._ensure_source()
        sessions = engine._session_factory
        async with sessions.begin() as session:
            session.add(DataSource(id="Q", name="other"))
            await session.flush()
            session.add_all(
                [
                    Article(id="A", title="target", data_source_id="P"),
                    Article(id="B", title="other", data_source_id="Q"),
                ]
            )
            await session.flush()
            rows = {}
            for key in ("parent", "child", "self", "loop1", "loop2", "other"):
                target = key != "other"
                rows[key] = SourceEvent(
                    id=key,
                    source_type="ARTICLE",
                    data_source_id="P" if target else "Q",
                    source_id="A" if target else "B",
                    article_id="A" if target else "B",
                    generation_id="retired" if key == "parent" else None,
                    title=key,
                    summary="",
                    content="body",
                )
                session.add(rows[key])
            await session.flush()
            rows["self"].parent_id = "self"
            rows["loop1"].parent_id = "loop2"
            rows["loop2"].parent_id = "loop1"
            rows["child"].parent_id = "parent"
            rows["other"].parent_id = "parent"

        with pytest.raises(OperationConflictError):
            await engine._cleanup_generation("A", "retired", tracked_in_manifest=False)
        before = await engine.source_state("A")
        refused = await engine.delete_source(_delete(1))
        assert refused.status == "failed" and refused.retryable is False
        assert await engine.source_state("A") == before
        async with sessions.begin() as session:
            other = await session.get(SourceEvent, "other")
            assert other.parent_id == "parent"
            other.parent_id = None
        with pytest.raises(OperationConflictError):
            await engine._cleanup_generation("A", "retired", tracked_in_manifest=False)
        deleted = await engine.delete_source(_delete(2))
        assert deleted.status == "succeeded" and deleted.result["deleted_events"] == 5
        async with sessions() as session:
            assert set(await session.scalars(select(SourceEvent.id))) == {"other"}


async def test_delete_receipt_distinguishes_tombstones_from_live_inputs(tmp_path):
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        await engine.ingest(_article("An existing article."))
        for token, source, existed in [(1, "B", False), (3, "A", True)]:
            first = _delete(token, source)
            receipt = await engine.delete_source(first)
            assert receipt.result["existed"] is existed
            assert (await engine.delete_source(first)).result == receipt.result
            again = await engine.delete_source(_delete(token + 1, source))
            assert again.result["existed"] is False


async def test_late_failure_cannot_reverse_delete_takeover(tmp_path):
    request = _process(1, "This article is being processed.")
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        await engine._ensure_source()
        store = engine._operations()
        await store.begin_process(request)
        claimed = await store.claim(request)
        assert (await engine.delete_source(_delete(2))).status == "succeeded"
        before = await engine.get_operation_status("command-1")
        assert before.failure_code == "stale_fence" and before.retryable is False
        after = await store.fail(
            "command-1",
            code="timeout",
            message="late timeout",
            retryable=True,
            owner_id=request.context.owner_id,
            execution_attempt=claimed.state.attempts,
        )
        assert after == before
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        assert await reopened.get_operation_status("command-1") == before
        with pytest.raises(StaleFenceError):
            await reopened.process_source(request)


@pytest.mark.parametrize("historical", [False, True])
async def test_range_delete_retires_accepted_command_before_first_claim(
    tmp_path, historical, monkeypatch
):
    previous = datetime(2025, 1, 2, 3, 4, 5)
    request = _process(1, "Pending")
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        await engine._ensure_source()
        await engine._operations().begin_process(request)
        assert (await engine.get_operation_status("command-1")).status == "accepted"
        deletion = DeleteDataSourceRequest(context=_context(2), data_source_id="P")
        assert (await engine.delete_data_source(deletion)).status == "succeeded"
        if historical:
            # Older engines persisted the new epoch without retiring accepted work.
            async with engine._session_factory.begin() as session:
                row = await session.get(SAGOperation, "command-1")
                row.status = "accepted"
                row.error_code = row.error_message = row.retryable = None
                row.created_time = row.updated_time = previous
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        with monkeypatch.context() as clock:
            if historical:
                # The stored value equals the sampled clock, but SQL onupdate runs later.
                clock.setattr(operation_store, "database_utcnow", AsyncMock(return_value=previous))
            receipt = await reopened.get_operation_status("command-1")
        if historical:
            assert receipt.updated_at == previous.replace(tzinfo=UTC)
        assert receipt.status == "failed" and receipt.attempts == 0
        assert receipt.failure_code == "stale_fence" and receipt.retryable is False
        assert (await reopened._operations().execution("command-1")).state == receipt
        with pytest.raises(StaleFenceError):
            await reopened.process_source(request)
        assert (await reopened.process_source(_process(3, "New document."))).status == "succeeded"


async def test_permanent_failure_survives_later_commands_and_restart(tmp_path):
    request = _process(
        1, "Too short.", chunk_options=ChunkOptions(min_content_length=200, empty_policy="error")
    )
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        original = await engine.process_source(request)
        assert original.status == "failed" and original.retryable is False
        assert (await engine.delete_source(_delete(2, "B"))).status == "succeeded"
        unrelated = await engine.get_operation_status("command-1")
        assert unrelated.failure_code == original.failure_code
        assert (await engine.delete_source(_delete(3))).status == "succeeded"
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        saved = await reopened.get_operation_status("command-1")
        assert saved.failure_code == original.failure_code
        assert saved.failure_message == original.failure_message
        assert saved.updated_at == original.updated_at
        assert saved.retryable is False
        assert saved.superseded_by == "command-3"
        assert (await reopened.get_operation_status(saved.superseded_by)).status == "succeeded"
        with pytest.raises(StaleFenceError):
            await reopened.process_source(request)


def _conversation(*, count=1):
    return ConversationSource(
        descriptor=SourceDescriptor(
            data_source_id="P", source_id="A", source_type="chat", title=f"Chat {count}"
        ),
        units=tuple(
            ParsedUnit(
                unit_key=f"message-{i}",
                content=f"An unrelated conversation on day {i}.",
                timestamp=datetime(2025, 1, i, tzinfo=UTC),
                speaker="Alice",
            )
            for i in range(1, count + 1)
        ),
    )


@pytest.mark.parametrize("chat_first", [True, False])
async def test_one_source_cannot_change_physical_carriers(tmp_path, chat_first):
    chat, article = _conversation(), _article("Article with a conflicting ID.")
    first, second = (chat, article) if chat_first else (article, chat)
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        original = await engine.ingest(first)
        before = await engine.source_state("A")
        with pytest.raises(PipelineIndexError) as rejected:
            await engine.ingest(second, index_options=IndexOptions(replace_policy="create_only"))
        assert rejected.value.code == "source_type_conflict"
        for token, policy in enumerate(("create_only", "reuse_if_same", "replace_current"), 1):
            request = ProcessSourceRequest(
                context=_context(token),
                source=second,
                index_options=IndexOptions(replace_policy=policy),
            )
            result = await engine.process_source(request)
            assert result.failure_code == "source_type_conflict" and result.retryable is False
        assert await engine.source_state("A") == before
        assert await engine.read_chunk("A", original.chunk_ids[0]) is not None


async def test_source_state_resolves_carrier_in_current_partition(tmp_path):
    async with (
        DataEngine(_config(tmp_path), data_source_id="P") as chat,
        DataEngine(_config(tmp_path), data_source_id="Q") as article,
    ):
        chat_ref = await chat.ingest(_conversation())
        before = await chat.source_state("A")
        assert before.source_type == "chat"
        await article.ingest(_article("A report in another partition.", partition="Q"))
        assert (await article.source_state("A")).source_type == "article"
        assert await chat.source_state("A") == before
        assert await chat.read_chunk("A", chat_ref.chunk_ids[0]) is not None


async def _published(engine):
    state = await engine.source_state("A")
    async with engine._session_factory() as session:
        article = await ContentQueries(session, {"P": ("A",)}).article("A")
        partition = PublishedPartition(session, "P", ["A"])
        assert await partition.count("articles") == 1
        snapshot = [(kind, rows) async for kind, rows in partition.snapshot()]
    return state, article, snapshot


async def test_direct_writes_cannot_replace_managed_or_deleted_input(tmp_path):
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        result = await engine.process_source(_process(1, "Published article.", isolated=False))
        old = result.result["chunk_ref"]["chunk_ids"][0]
        before = await _published(engine)
        with pytest.raises(PipelineIndexError, match="process_source") as conflict:
            await engine.ingest(
                _article("Conflicting article."),
                index_options=IndexOptions(replace_policy="replace_current"),
            )
        assert conflict.value.code == "managed_source_conflict"
        assert isinstance(conflict.value.__cause__, OperationConflictError)
        with pytest.raises(ExtractionError, match="process_source"):
            await engine.extract(ChunkSetRef.model_validate(result.result["chunk_ref"]))
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        assert await _published(reopened) == before
        assert (await reopened.read_chunk("A", old)).content == "Published article."
        assert (await reopened.delete_source(_delete(2, isolated=False))).status == "succeeded"
        with pytest.raises(PipelineIndexError, match="process_source"):
            await reopened.ingest(_article("A second direct write."))
        assert await reopened.source_state("A") is None


async def test_managed_policy_checks_published_content_and_resumes_own_candidate(tmp_path):
    request = _process(1, "A published report.", "create_only")

    async def cancel_after_index(event):
        if event.stage == "index" and event.type == "succeeded":
            raise asyncio.CancelledError

    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request, observer=cancel_after_index)
        assert (await engine.get_operation_status("command-1")).checkpoint == "chunked"
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        created = await reopened.process_source(request)
        assert created.status == "succeeded", created.failure_message
        before = await _published(reopened)
        for token, policy in enumerate(("create_only", "reuse_if_same"), start=2):
            result = await reopened.process_source(_process(token, "Different body.", policy))
            assert result.status == "failed" and result.retryable is False
            assert result.failure_code == (
                "source_already_exists" if policy == "create_only" else "chunk_version_conflict"
            )
            assert await _published(reopened) == before

        same = request.model_copy(update={"context": _context(4), "index_options": IndexOptions()})
        reused = await reopened.process_source(same)
        assert reused.status == "succeeded", reused.failure_message
        assert reused.generation_id == created.generation_id
        assert reused.result["chunk_ref"]["chunk_ids"] == created.result["chunk_ref"]["chunk_ids"]
        assert reused.result["chunk_ref"]["stats"]["relation_reused"] is True
        progress = reused.extraction_progress
        assert progress == reused.result["event_ref"]["stats"]["extraction_progress"]
        assert progress["resume_token"] == reused.operation_id
        assert progress["generation_attempts"] == 0 and progress["token_usage"] is None
        assert (await reopened.get_operation_status(created.operation_id)).result == created.result
        assert (await reopened.process_source(same)).result == reused.result
        assert await _published(reopened) == before


@pytest.mark.parametrize("legacy", [True, False])
async def test_candidate_publishes_article_and_counts_together(tmp_path, legacy):
    old = "The original report was approved yesterday."
    new = "# East\n\nThe east site was checked.\n\n# West\n\nThe west site was checked."
    request = _process(
        2, new, chunk_options=ChunkOptions(strategy="heading_strict", max_tokens=400)
    )
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        if legacy:
            ref = await engine.ingest(_article(old))
            await engine.extract(ref, ExtractionOptions(contract="minimal"))
            old_id = ref.chunk_ids[0]
        else:
            first = await engine.process_source(_process(1, old))
            old_id = first.result["chunk_ref"]["chunk_ids"][0]
        before = await _published(engine)
        assert before[0].chunk_count == 1 and before[1] == old
        mid = []

        async def interrupt(event):
            if event.stage == "index" and event.type == "succeeded":
                mid.append((event.completed, await engine.source_state("A")))
                raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request, observer=interrupt)
        assert mid == [(2, before[0])]
        assert await _published(engine) == before

    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        assert await _published(reopened) == before
        assert (await reopened.read_chunk("A", old_id)).content == old
        updated = await reopened.process_source(request)
        assert updated.status == "succeeded", updated.failure_message
        state, article, _snapshot = await _published(reopened)
        assert state.chunk_count == 2 and state.source_version != before[0].source_version
        assert "east site" in article and "west site" in article
        assert await reopened.read_chunk("A", old_id) is None


async def test_candidate_chat_metadata_changes_only_at_publication(tmp_path):
    request = ProcessSourceRequest(
        context=_context(1),
        source=_conversation(count=2),
        index_options=IndexOptions(replace_policy="replace_current"),
        extraction_options=ExtractionOptions(contract="minimal"),
    )

    async def metadata(engine):
        async with engine._session_factory() as session:
            chat = await session.get(ChatConversation, "A")
            return chat.title, chat.messages_count, chat.last_message_time

    async def interrupt(event):
        if event.stage == "index" and event.type == "succeeded":
            raise asyncio.CancelledError

    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        old = await engine.ingest(_conversation())
        before = await metadata(engine)
        assert before == ("Chat 1", 1, datetime(2025, 1, 1))
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request, observer=interrupt)
        assert await metadata(engine) == before
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        assert await metadata(reopened) == before
        assert await reopened.read_chunk("A", old.chunk_ids[0]) is not None
        result = await reopened.process_source(request)
        assert result.status == "succeeded", result.failure_message
        assert await metadata(reopened) == ("Chat 2", 2, datetime(2025, 1, 2))
        assert await reopened.read_chunk("A", old.chunk_ids[0]) is None


async def test_failed_managed_index_preserves_published_snapshot_after_reconcile(tmp_path):
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        first = await engine.process_source(_process(1, "The original published report."))
        old_id = first.result["chunk_ref"]["chunk_ids"][0]
        before = await _published(engine)
        invalid = _process(
            2,
            "Short.",
            chunk_options=ChunkOptions(min_content_length=200, empty_policy="return_empty"),
        )
        failed = await engine.process_source(invalid)
        assert failed.status == "failed" and failed.checkpoint == "indexed"
        await engine.reconcile_source("A")
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        assert await _published(reopened) == before
        assert (await reopened.read_chunk("A", old_id)).content == before[1]


async def test_pending_summary_uses_candidate_body_and_publishes_with_title(tmp_path, monkeypatch):
    from aimlab.sag.modules.extract.summarizer import ArticleSummary, SumyArticleSummarizer

    new_body = "The replacement report was reviewed today."
    request = _process(2, new_body).model_copy(
        update={
            "extraction_options": ExtractionOptions(contract="minimal", enable_article_summary=True)
        }
    )
    calls = []

    async def summarize(self, text, **kwargs):
        calls.append(text)
        return ArticleSummary(
            text="Replacement summary", algorithm="test", algorithm_version="1", content_hash="new"
        )

    monkeypatch.setattr(SumyArticleSummarizer, "summarize", summarize)
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        original = await engine.process_source(_process(1, "The original report."))
        assert original.status == "succeeded"
        before = await _published(engine)
        monkeypatch.setattr(
            engine, "_publish_generation_visibility", AsyncMock(side_effect=asyncio.CancelledError)
        )
        with pytest.raises(asyncio.CancelledError):
            await engine.process_source(request)
        assert (await engine.get_operation_status("command-2")).checkpoint == "extracted"
        assert calls and set(calls) == {new_body}
        assert await _published(engine) == before

    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        assert (await reopened.process_source(request)).status == "succeeded"
        async with reopened._session_factory() as session:
            article = await session.get(Article, "A")
            assert article.title == "Report 2" and article.content == new_body
            assert article.summary == "Replacement summary"
            assert article.extra_data["sag_summary"]["content_hash"] == "new"


async def test_first_direct_index_rolls_back_relations_and_can_retry_create_only(tmp_path):
    options = IndexOptions(replace_policy="create_only")
    article = _article("The first write can be retried.")
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        engine._index_adapter.embedding = AsyncMock()
        engine._index_adapter.embedding.batch_generate.side_effect = TimeoutError("offline")
        with pytest.raises(PipelineIndexError) as error:
            await engine.ingest(article, index_options=options)
        assert error.value.code == "index_rolled_back" and error.value.retryable
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        assert await reopened.source_state("A") is None
        async with reopened._session_factory() as session:
            for model in (Article, ArticleSection, SourceChunk):
                assert await session.scalar(select(model)) is None
        ref = await reopened.ingest(article, index_options=options)
        assert (await reopened.read_chunk("A", ref.chunk_ids[0])).content == article.content


async def test_first_direct_index_can_resume_unfinished_vector_cleanup(tmp_path, monkeypatch):
    options = IndexOptions(replace_policy="create_only")
    article = _article("A first write with a partially committed vector.")
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        repository = engine._repositories.source_chunks
        upsert = repository.upsert_documents

        async def fail_after_write(*args, **kwargs):
            await upsert(*args, **kwargs)
            raise TimeoutError("unconfirmed write")

        monkeypatch.setattr(repository, "upsert_documents", fail_after_write)
        monkeypatch.setattr(repository.vector_store, "delete", AsyncMock(side_effect=TimeoutError))
        with pytest.raises(PipelineIndexError) as error:
            await engine.ingest(article, index_options=options)
        assert error.value.code == "index_rollback_failed" and error.value.retryable
        assert (await engine.source_state("A")).status == "cleanup_pending"
        async with engine._session_factory() as session:
            pending_ids = list(await session.scalars(select(SourceChunk.id)))
            assert pending_ids
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        with pytest.raises(PipelineIndexError):
            await reopened.ingest(_article("A different article."), index_options=options)
        ref = await reopened.ingest(article, index_options=options)
        assert (await reopened.source_state("A")).status != "cleanup_pending"
        assert (await reopened.read_chunk("A", ref.chunk_ids[0])).content == article.content
        repository = reopened._repositories.source_chunks
        assert not await repository.vector_store.get_many(repository.INDEX_NAME, pending_ids)


@pytest.mark.parametrize("phase", ["snapshot", "embedding", "upsert"])
async def test_cancelled_direct_index_restores_first_write(tmp_path, monkeypatch, phase):
    options = IndexOptions(replace_policy="create_only")
    article = _article("A cancelled first write.")
    entered = asyncio.Event()

    async def pause(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        repository = engine._repositories.source_chunks
        if phase == "snapshot":
            capture = adapters.capture_vector_snapshots
            monkeypatch.setattr(adapters, "capture_vector_snapshots", pause)
        elif phase == "embedding":
            monkeypatch.setattr(engine._index_adapter.embedding, "batch_generate", pause)
        else:
            write = repository.upsert_documents

            async def pause_after_upsert(*args, **kwargs):
                await write(*args, **kwargs)
                await pause()

            monkeypatch.setattr(repository, "upsert_documents", pause_after_upsert)
        task = asyncio.create_task(engine.ingest(article, index_options=options))
        try:
            await asyncio.wait_for(entered.wait(), timeout=30)
            async with engine._session_factory() as session:
                candidate_ids = list(await session.scalars(select(SourceChunk.id)))
                assert candidate_ids
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=30)
        assert not await repository.vector_store.get_many(repository.INDEX_NAME, candidate_ids)
        assert await engine.source_state("A") is None
    if phase == "snapshot":
        monkeypatch.setattr(adapters, "capture_vector_snapshots", capture)
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        ref = await reopened.ingest(article, index_options=options)
        assert (await reopened.read_chunk("A", ref.chunk_ids[0])).content == article.content


async def test_network_admissions_overlap_and_cancellation_does_not_release_other_admissions():
    gate = _StageGate()
    admitted, waiting, writing = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def other_input():
        async with gate.hold(shared_admission=True):
            admitted.set()
            await asyncio.Event().wait()

    async def standalone():
        waiting.set()
        async with gate.hold(shared_admission=False):
            writing.set()

    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        async with gate.hold(shared_admission=True):
            other = tasks.create_task(other_input())
            await admitted.wait()
            tasks.create_task(standalone())
            await waiting.wait()
            other.cancel()
            with pytest.raises(asyncio.CancelledError):
                await other
            assert not writing.is_set()
        await writing.wait()


@pytest.mark.parametrize("mode", ["direct", "managed", "isolated"])
async def test_concurrent_delivery_survives_cancelled_first_writer(tmp_path, monkeypatch, mode):
    article = _article("Two independent deliveries of the same content.")
    started, queued, entered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async with DataEngine(_config(tmp_path), data_source_id="P") as engine:
        adapter = engine._index_adapter
        embed, guard = adapter.embedding.batch_generate, adapters.standalone_commit_guard

        async def pause_once(*args, **kwargs):
            if not started.is_set():
                started.set()
                await asyncio.Event().wait()
            return await embed(*args, **kwargs)

        @asynccontextmanager
        async def observe_guard(*args, **kwargs):
            queued.set()
            async with guard(*args, **kwargs):
                entered.set()
                yield

        async def reuse():
            if mode == "direct":
                return await engine.ingest(
                    article, index_options=IndexOptions(replace_policy="reuse_if_same")
                )
            result = await engine.process_source(
                _process(1, article.content, "create_only", isolated=mode == "isolated")
            )
            assert result.status == "succeeded", result.failure_message
            return ChunkSetRef.model_validate(result.result["chunk_ref"])

        monkeypatch.setattr(adapter.embedding, "batch_generate", pause_once)
        first = asyncio.create_task(
            engine.ingest(article, index_options=IndexOptions(replace_policy="create_only"))
        )
        tasks = [first]
        try:
            await asyncio.wait_for(started.wait(), timeout=30)
            monkeypatch.setattr(
                adapters if mode == "direct" else operation_store,
                "standalone_commit_guard",
                observe_guard,
            )
            second = asyncio.create_task(reuse())
            tasks.append(second)
            await asyncio.wait_for(queued.wait(), timeout=30)
            assert not entered.is_set()
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(first, timeout=30)
            ref = await asyncio.wait_for(second, timeout=30)
            assert entered.is_set()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    async with DataEngine(_config(tmp_path), data_source_id="P") as reopened:
        assert (await reopened.read_chunk("A", ref.chunk_ids[0])).content == article.content
        repo = reopened._repositories.source_chunks
        assert await repo.vector_store.get_many(repo.INDEX_NAME, list(ref.chunk_ids))
