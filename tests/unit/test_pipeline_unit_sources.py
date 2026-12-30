"""Reader and chunk contracts for time-stamped and recorded units."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from aimlab.sag.exceptions import ValidationError
from aimlab.sag.modules.load.chunking.tokenizer import TokenizerTokenEstimator
from aimlab.sag.pipeline import (
    ChunkOptions,
    ChunkStage,
    ConversationSource,
    ExternalSource,
    ParsedConversation,
    ParsedRecording,
    ParsedUnit,
    ParseOptions,
    ParseStage,
    PipelineContext,
    RecordingSource,
    SourceDescriptor,
    SourceReaderRegistry,
    SourceReadError,
    TextSource,
)


@pytest.mark.parametrize(
    ("source_class", "source_type", "parsed_class"),
    [
        (ConversationSource, "chat", ParsedConversation),
        (RecordingSource, "recording", ParsedRecording),
    ],
)
async def test_locator_loads_units_once_and_inline_sources_skip_the_reader(
    source_class, source_type, parsed_class
) -> None:
    descriptor = SourceDescriptor(source_type=source_type, source_id="session")
    unit = ParsedUnit(unit_key="A", content="Hello")
    inline = source_class(units=(unit,), locator="meeting")
    reader = AsyncMock()
    reader.read.return_value = inline
    registry = SourceReaderRegistry()
    registry.register(source_type, reader)
    context = PipelineContext(source_readers=registry)
    source = source_class(locator="meeting", descriptor=descriptor)
    parsed = await ParseStage().run(source, context=context)
    reader.read.assert_awaited_once_with(source, ParseOptions())
    assert isinstance(parsed, parsed_class)
    assert parsed.descriptor == descriptor
    (chunk,) = (await ChunkStage().run(parsed)).chunks
    assert chunk.content == "Hello" and chunk.references[0].key == "A"
    await ParseStage().run(inline, context=context)
    reader.read.assert_awaited_once()

    custom = AsyncMock()
    custom.read.return_value = parsed
    registry.register("demo", custom)
    for locator in (source, ExternalSource(source_type=source_type, locator="meeting")):
        result = await ParseStage().run(locator, ParseOptions(reader="demo"), context=context)
        assert result == parsed
    assert custom.read.await_count == 2 and reader.read.await_count == 1


async def test_parsed_unit_result_preserves_the_callers_source_id() -> None:
    reader = AsyncMock()
    reader.read.return_value = ParsedConversation(
        descriptor=SourceDescriptor(source_type="chat", title="Reader's title"),
        units=(ParsedUnit(unit_key="A", content="Hello"),),
    )
    registry = SourceReaderRegistry()
    registry.register("chat", reader)
    source = ConversationSource(
        locator="meeting", descriptor=SourceDescriptor(source_type="chat", source_id="meeting-id")
    )
    result = await ParseStage().run(source, context=PipelineContext(source_readers=registry))
    assert result.descriptor.source_id == "meeting-id"
    assert result.descriptor.title == "Reader's title"


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        (TextSource(text="wrong type"), "invalid_reader_result"),
        (RecordingSource(locator="meeting"), "invalid_reader_result"),
        (ConversationSource(locator="meeting"), "recursive_reader_result"),
        (
            ParsedConversation(descriptor=SourceDescriptor(source_type="chat"), units=()),
            "empty_source",
        ),
        (ConversationSource(units=(ParsedUnit(unit_key="A", content=" "),)), "empty_source"),
    ],
)
async def test_invalid_locator_payload_fails_during_parse(payload, code: str) -> None:
    reader = AsyncMock()
    reader.read.return_value = payload
    registry = SourceReaderRegistry()
    registry.register("demo", reader)
    with pytest.raises(SourceReadError) as error:
        await ParseStage().run(
            ConversationSource(locator="meeting"),
            ParseOptions(reader="demo"),
            context=PipelineContext(source_readers=registry),
        )
    assert error.value.code == code
    reader.read.assert_awaited_once()


async def test_locator_requires_a_reader() -> None:
    with pytest.raises(SourceReadError) as error:
        await ParseStage().run(RecordingSource(locator="meeting"))
    assert error.value.code == "source_reader_required"


@pytest.mark.parametrize("clock", ["relative", "absolute", "both"])
async def test_recording_time_window_uses_the_available_clock(clock: str) -> None:
    units = tuple(
        ParsedUnit(
            unit_key=str(seconds),
            content=f"unit {seconds}",
            start_ms=seconds * 1000 if clock != "absolute" else None,
            end_ms=seconds * 1000 + 1000 if clock != "absolute" else None,
            timestamp=datetime.fromtimestamp(seconds, UTC) if clock != "relative" else None,
        )
        for seconds in (600, 5, 0)
    )
    parsed = await ParseStage().run(RecordingSource(units=units))
    result = await ChunkStage().run(
        parsed, ChunkOptions(strategy="time_window", time_window_seconds=5)
    )
    assert [[ref.key for ref in chunk.references] for chunk in result.chunks] == [
        ["0", "5"],
        ["600"],
    ]
    if clock != "absolute":
        assert [(c.metadata["start_ms"], c.metadata["end_ms"]) for c in result.chunks] == [
            (0, 6000),
            (600000, 601000),
        ]


@pytest.mark.parametrize("source_class", [ConversationSource, RecordingSource])
async def test_overlap_changes_the_text_and_cites_only_contributing_units(source_class) -> None:
    units = tuple(
        ParsedUnit(
            unit_key=str(index),
            content=f"unit{index} " + "x " * 17 + f"tail{index}",
            start_ms=1000 * index,
            end_ms=1000 * index + 900,
        )
        for index in range(3)
    )
    parsed = await ParseStage().run(source_class(units=units))
    zero, eight = [
        await ChunkStage().run(
            parsed, ChunkOptions(strategy="overlap", max_tokens=32, overlap_tokens=amount)
        )
        for amount in (0, 8)
    ]
    assert [chunk.content for chunk in zero.chunks] == [unit.content for unit in units]
    assert [chunk.raw_content for chunk in eight.chunks] == [unit.content for unit in units]
    assert [[ref.key for ref in chunk.references] for chunk in eight.chunks] == [
        ["0"],
        ["0", "1"],
        ["1", "2"],
    ]
    assert eight.chunks[1].metadata["start_ms"] == 0
    assert eight.chunks[2].metadata["end_ms"] == 2900
    estimator = TokenizerTokenEstimator()
    for index, chunk in enumerate(eight.chunks[1:], start=1):
        prefix, body = chunk.content.split("\n")
        assert body == units[index].content
        assert prefix.endswith(f"tail{index - 1}") and units[index - 1].content.endswith(prefix)
        assert 0 < estimator.estimate_tokens(prefix) == chunk.metadata["overlap_tokens"] <= 8
        assert chunk.token_count == estimator.estimate_tokens(chunk.content) <= 32


async def test_token_window_includes_unit_separators_and_splits_long_utterances() -> None:
    units = tuple(ParsedUnit(unit_key=str(i), content="OK") for i in range(45))
    long = ParsedUnit(unit_key="long", content="运行正常🛠️" * 40)
    parsed = await ParseStage().run(ConversationSource(units=(*units, long)))
    chunks = await ChunkStage().run(parsed, ChunkOptions(strategy="token_window", max_tokens=32))
    estimator = TokenizerTokenEstimator()
    assert all(
        chunk.token_count == estimator.estimate_tokens(chunk.content) <= 32
        for chunk in chunks.chunks
    )
    assert "".join(chunk.raw_content.replace("\n", "") for chunk in chunks.chunks) == (
        "OK" * len(units) + long.content
    )
    assert chunks.units == (*units, long)


@pytest.mark.parametrize("strategy", ["standard", "token_window", "time_window", "heading_strict"])
def test_nonzero_overlap_requires_explicit_strategy(strategy: str) -> None:
    with pytest.raises(ValidationError, match="overlap"):
        ChunkOptions(strategy=strategy, max_tokens=32, overlap_tokens=8)
