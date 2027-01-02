from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from aimlab.sag.exceptions import ValidationError
from aimlab.sag.pipeline import (
    ChunkOptions,
    ChunkSetRef,
    ConversationSource,
    DocumentSource,
    EventDetail,
    EventEntityDetail,
    EventSetRef,
    ExternalSource,
    FileSource,
    ParsedUnit,
    ParseOptions,
    ParseStage,
    PipelineContext,
    RecordingSource,
    SearchOptions,
    SearchRequest,
    SearchScope,
    SourceDescriptor,
    SourceInput,
    SourceReaderRegistry,
    SourceType,
    StageInputError,
    TextSource,
    WriteStatus,
    chunk_embedding_inputs,
    event_embedding_inputs,
    relation_embedding_input,
)
from aimlab.sag.pipeline.chunk import ChunkStage


def test_native_embedding_inputs_preserve_text_roles() -> None:
    assert chunk_embedding_inputs("Heading", "Body") == ("Heading", "Body")
    assert chunk_embedding_inputs("", "Body") == ("Body", "Body")
    assert chunk_embedding_inputs("Heading", "") == ("Heading", "")
    assert chunk_embedding_inputs("Heading", None) == ("Heading", "Heading")
    body = "事" * 500
    assert event_embedding_inputs("Title", body + "尾") == ("Title", "Title\n\n" + body)
    assert event_embedding_inputs("T", "body", max_length=2) == ("T", "T\n\nbo")
    assert relation_embedding_input("Named", "e1", "n2") == "Named"
    assert relation_embedding_input(None, "e1", "n2") == "e1-n2"


def test_contract_json_round_trip_and_version_rejection() -> None:
    ref = ChunkSetRef(
        data_source_id="ds",
        source_type="article",
        source_id="source",
        source_version="sv",
        chunk_version="cv",
        chunk_ids=("c1",),
        client_key_to_chunk_id={"chunk-0": "c1"},
        relation_status=WriteStatus.SUCCEEDED,
        vector_status=WriteStatus.SKIPPED_BY_POLICY,
    )
    assert ChunkSetRef.model_validate_json(ref.model_dump_json()) == ref
    assert ref.chunk_count == 1
    assert "chunk_count" not in ref.model_dump()
    with pytest.raises(ValidationError, match="contract_version"):
        SourceDescriptor.model_validate({"contract_version": "2.0", "source_type": "article"})


def test_source_descriptor_rejects_values_wider_than_the_storage_contract() -> None:
    with pytest.raises(ValidationError):
        SourceDescriptor(source_type="article", data_source_id="d" * 37)
    with pytest.raises(ValidationError):
        SourceDescriptor(source_type="article", source_id="s" * 37)
    with pytest.raises(ValidationError):
        SourceDescriptor(source_type="article", external_id="e" * 192)
    with pytest.raises(ValidationError):
        SourceDescriptor(source_type="article", title="t" * 501)
    with pytest.raises(ValidationError):
        SourceDescriptor(source_type="article", creator_id="c" * 101)
    assert ParseOptions().max_chars == 25 * 1024 * 1024
    with pytest.raises(ValidationError):
        ParseOptions(max_chars=25 * 1024 * 1024 + 1)


def test_document_source_round_trips_canonical_markdown_and_original_file(
    tmp_path: Path,
) -> None:
    original = tmp_path / "costs.xls"
    original.write_bytes(b"workbook")
    source = DocumentSource(
        content="## 双层成本\n\n| 产品 | 金额 |\n| --- | --- |\n| 防风 | 63.1 |",
        original_file=FileSource(path=str(original), format_hint="xls"),
        original_sha256=sha256(b"workbook").hexdigest(),
        descriptor=SourceDescriptor(source_type=SourceType.TEXT),
    )

    restored = TypeAdapter(SourceInput).validate_python(source.model_dump(mode="json"))

    assert restored == source


def test_document_source_requires_original_file_and_digest_together(tmp_path: Path) -> None:
    original = tmp_path / "costs.xlsx"
    original.write_bytes(b"workbook")

    with pytest.raises(ValidationError):
        DocumentSource(content="# costs", original_file=FileSource(path=str(original)))
    with pytest.raises(ValidationError):
        DocumentSource(content="# costs", original_sha256=sha256(b"workbook").hexdigest())


def test_text_source_rejects_removed_caller_owned_table_structure() -> None:
    with pytest.raises(ValidationError, match="table_structure"):
        TextSource.model_validate(
            {
                "text": "| A |\n| --- |\n| value |\n",
                "table_structure": {"version": "1.0", "markdown_sha256": "0" * 64},
            }
        )


def test_event_set_ref_exposes_compatibility_counts_without_serializing_them() -> None:
    ref = EventSetRef(
        data_source_id="ds",
        source_type="article",
        source_id="source",
        source_version="sv",
        chunk_version="cv",
        extract_version="ev",
        chunk_ids=("c1",),
        event_ids=("e1", "e2"),
        entity_ids=("n1", "n2", "n3"),
        relation_status=WriteStatus.SUCCEEDED,
        vector_status=WriteStatus.SUCCEEDED,
    )

    assert ref.event_count == 2
    assert ref.entity_count == 3
    assert "event_count" not in ref.model_dump()
    assert "entity_count" not in ref.model_dump()

    restored = EventSetRef.model_validate_json(ref.model_dump_json())
    assert restored.event_count == 2
    assert restored.entity_count == 3


def test_event_detail_is_portable_and_round_trips_with_entities() -> None:
    now = datetime.now(UTC)
    detail = EventDetail(
        id="event",
        data_source_id="ds",
        source_type="article",
        source_id="source",
        chunk_id="chunk",
        level=0,
        rank=1,
        title="Acme funding",
        summary="Acme raised funding.",
        content="Acme raised 7.5 million dollars.",
        references=["chunk"],
        entities=(
            EventEntityDetail(
                id="entity",
                type="organization",
                name="Acme",
                description="Funding recipient",
            ),
        ),
        created_time=now,
        updated_time=now,
    )

    assert EventDetail.model_validate_json(detail.model_dump_json()) == detail
    payload = detail.model_dump()
    assert payload["entities"][0]["name"] == "Acme"
    assert all(key not in payload for key in ("orm_session", "provider_client"))


def test_options_and_requests_are_frozen() -> None:
    options = SearchOptions(strategy="vector", return_type="chunk")
    request = SearchRequest(
        query="hello",
        scope=SearchScope(data_source_ids=("ds",)),
        options=options,
    )
    assert request.contract_version == "2.0"
    assert SearchRequest.model_validate_json(request.model_dump_json()) == request
    with pytest.raises(ValidationError, match="contract_version"):
        SearchRequest.model_validate(
            {
                **request.model_dump(),
                "contract_version": "1.0",
            }
        )
    with pytest.raises(ValidationError):
        options.top_k = 99  # type: ignore[misc]
    with pytest.raises(ValidationError):
        request.query = "changed"  # type: ignore[misc]


def test_search_scope_requires_data_source_and_aware_ordered_time() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError):
        SearchScope(data_source_ids=())
    with pytest.raises(ValidationError):
        SearchScope(data_source_ids=("ds",), start_time=datetime.now())
    with pytest.raises(ValidationError):
        SearchScope(data_source_ids=("ds",), start_time=now, end_time=now - timedelta(seconds=1))

    scope = SearchScope(
        data_source_ids=("ds", "ds"),
        source_ids=("source", "source"),
        creator_ids=("creator", "creator"),
        source_types=("article", "article"),
        start_time=now.astimezone(timezone(timedelta(hours=8))),
    )
    assert scope.data_source_ids == ("ds",)
    assert scope.source_ids == ("source",)
    assert scope.creator_ids == ("creator",)
    assert scope.source_types == ("article",)
    assert scope.start_time and scope.start_time.utcoffset() == timedelta(0)


def test_search_contract_bounds_query_scope_and_identifier_sizes() -> None:
    assert SearchScope.MAX_DATA_SOURCES == 100
    assert SearchRequest.MAX_QUERY_CHARACTERS == 4_000
    namespaces = tuple(f"ds-{index}" for index in range(100))
    query = "🔎" * 4_000
    request = SearchRequest(
        query=query,
        scope=SearchScope(data_source_ids=namespaces),
        options=SearchOptions(strategy="vector"),
    )
    assert request.scope.data_source_ids == namespaces and request.query == query
    assert "MAX_DATA_SOURCES" not in request.scope.model_dump()
    assert "MAX_QUERY_CHARACTERS" not in request.model_dump()
    with pytest.raises(ValidationError):
        SearchRequest(
            query="q" * 4_001,
            scope=SearchScope(data_source_ids=("ds",)),
            options=SearchOptions(strategy="vector"),
        )
    with pytest.raises(ValidationError):
        SearchScope(data_source_ids=tuple(f"ds-{index}" for index in range(101)))
    published = tuple(f"source-{index}" for index in range(1_001))
    scope = SearchScope(data_source_ids=("ds",), source_ids=(*published, " source-0 "))
    assert scope.source_ids == published
    with pytest.raises(ValidationError):
        SearchScope(
            data_source_ids=("ds",),
            creator_ids=tuple(f"creator-{index}" for index in range(1_001)),
        )
    with pytest.raises(ValidationError):
        SearchScope(data_source_ids=("d" * 37,))
    with pytest.raises(ValidationError):
        SearchScope(data_source_ids=("ds",), source_ids=("s" * 101,))


async def test_file_path_default_fits_the_external_id_limit(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    stage = ParseStage()
    short = tmp_path / ("a" * max(1, 191 - len(str(tmp_path)) - 4) + ".md")
    long = short.with_name("b" + short.name)
    short.write_text("short path", encoding="utf-8")
    long.write_text("long path", encoding="utf-8")
    parsed = await stage.run(FileSource(path=short.name))
    assert parsed.descriptor.external_id == short.name
    if len(str(short)) == 191:
        assert (await stage.run(FileSource(path=str(short)))).descriptor.external_id == str(short)

    assert len(str(long)) >= 192
    expected = "path-sha256:" + sha256(str(long).encode("utf-8")).hexdigest()
    for explicit in (None, SourceDescriptor(source_type="article")):
        parsed = await stage.run(FileSource(path=str(long), descriptor=explicit))
        assert parsed.descriptor.external_id == expected
        assert parsed.descriptor.title == long.stem

    supplied = SourceDescriptor(source_type="article", external_id="caller-id")
    parsed = await stage.run(FileSource(path=str(long), descriptor=supplied))
    assert parsed.descriptor.external_id == supplied.external_id


async def test_parse_markdown_html_and_plain_text_have_blocks(tmp_path) -> None:
    stage = ParseStage()
    markdown = await stage.run(TextSource(text="# Title\nbody"), ParseOptions())
    html = await stage.run(
        TextSource(text="<h1>Title</h1><p>body</p>", format_hint="html"), ParseOptions()
    )
    text_file = tmp_path / "note.txt"
    text_file.write_text("plain body", encoding="utf-8")
    plain = await stage.run(FileSource(path=str(text_file)), ParseOptions())

    assert markdown.blocks and markdown.blocks[0].heading == "Title"
    assert html.blocks and html.title == "Title"
    assert plain.blocks and plain.format == "text"


async def test_office_format_requires_an_injected_converter(tmp_path) -> None:
    path = tmp_path / "deck.pptx"
    path.write_bytes(b"not-a-real-pptx")
    with pytest.raises(Exception, match="converter"):
        await ParseStage().run(FileSource(path=str(path)), ParseOptions())


async def test_non_regular_file_reaches_custom_converter(tmp_path) -> None:
    # A FIFO/device path is not path.is_file(), but a custom converter owns the read
    # and must still be invoked instead of being rejected up front.
    stream = tmp_path / "stream.csv"
    if hasattr(os, "mkfifo"):
        os.mkfifo(stream)
    else:
        # Windows has no mkfifo. A directory also exists but is not a regular file.
        stream.mkdir()
    assert stream.exists() and not stream.is_file()

    class StreamReader:
        def __init__(self) -> None:
            self.called = False

        async def read(self, source, options):
            del source, options
            self.called = True
            return TextSource(text="# Stream\nbody")

    reader = StreamReader()
    registry = SourceReaderRegistry()
    registry.register("stream", reader)
    parsed = await ParseStage().run(
        FileSource(path=str(stream)),
        ParseOptions(converter="stream"),
        context=PipelineContext(source_readers=registry),
    )
    assert reader.called
    assert parsed.blocks


async def test_host_reader_returns_portable_payload_without_host_model_leaking() -> None:
    class Reader:
        async def read(self, source, options):
            del source, options
            return TextSource(text="# Portable\nreader body")

    registry = SourceReaderRegistry()
    registry.register("article", Reader())
    parsed = await ParseStage().run(
        ExternalSource(source_type="article", locator="host-object-1"),
        context=PipelineContext(source_readers=registry),
    )
    assert parsed.title == "Portable"
    assert parsed.blocks


async def test_conversation_order_and_recording_chunk_references_are_deterministic() -> None:
    later = datetime(2024, 1, 2, tzinfo=UTC)
    earlier = datetime(2024, 1, 1, tzinfo=UTC)
    parsed_chat = await ParseStage().run(
        ConversationSource(
            units=(
                ParsedUnit(unit_key="later", content="later", timestamp=later),
                ParsedUnit(unit_key="earlier", content="earlier", timestamp=earlier),
            )
        )
    )
    assert [unit.unit_key for unit in parsed_chat.units] == ["earlier", "later"]

    parsed_recording = await ParseStage().run(
        RecordingSource(
            units=(
                ParsedUnit(unit_key="b", content="second", start_ms=1000, end_ms=1800),
                ParsedUnit(unit_key="a", content="first", start_ms=0, end_ms=900),
            )
        )
    )
    options = ChunkOptions(strategy="token_window", max_tokens=64)
    first = await ChunkStage().run(parsed_recording, options, context=PipelineContext())
    second = await ChunkStage().run(parsed_recording, options, context=PipelineContext())
    assert first.chunk_version == second.chunk_version
    assert first.chunks == second.chunks
    assert [ref.key for ref in first.chunks[0].references] == ["a", "b"]
    assert first.chunks[0].references[0].reference_type == "time_range"


async def test_descriptor_conflict_fails_before_chunking() -> None:
    source = TextSource(
        text="body",
        descriptor=SourceDescriptor(source_type=SourceType.ARTICLE),
    )
    with pytest.raises(StageInputError, match="冲突"):
        await ParseStage().run(source)


async def test_concurrent_parse_chunk_calls_do_not_share_state() -> None:
    async def run(index: int) -> tuple[str, str]:
        parsed = await ParseStage().run(TextSource(text=f"# T{index}\nbody {index}"))
        chunked = await ChunkStage().run(parsed, context=PipelineContext())
        return parsed.title or "", chunked.chunk_version

    results = await asyncio.gather(*(run(index) for index in range(100)))
    assert len({title for title, _ in results}) == 100
    assert len({version for _, version in results}) == 100
