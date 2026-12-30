"""Deterministic in-memory Chunking stage."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from aimlab.sag._safe_error import safe_error_summary
from aimlab.sag.modules.load.chunking import (
    BlockType,
    InputDocument,
    MarkdownArticleSectionBuilder,
    MarkdownHeadingStrictChunker,
    MarkdownSourceChunkAssembler,
    StructuredBlock,
)
from aimlab.sag.modules.load.chunking.tabular import project_table_record_groups
from aimlab.sag.modules.load.chunking.tokenizer import TokenizerTokenEstimator
from aimlab.sag.modules.load.chunking.tokenizer.budget import (
    fitting_prefix,
    split_text,
    text_budget,
)
from aimlab.sag.pipeline._utils import content_hash
from aimlab.sag.pipeline.context import PipelineContext
from aimlab.sag.pipeline.contracts import (
    ChunkItem,
    ChunkSet,
    ChunkStats,
    ParsedConversation,
    ParsedDocument,
    ParsedRecording,
    ParsedSource,
    ParsedUnit,
    SectionItem,
    SourceReference,
)
from aimlab.sag.pipeline.errors import ChunkingError, StageInputError
from aimlab.sag.pipeline.events import (
    StageEvent,
    StageEventType,
    StageName,
    notify_observer,
)
from aimlab.sag.pipeline.options import ChunkOptions, EmptyPolicy

CHUNKER_IMPLEMENTATION_VERSION = "explicit-6-token-windows"
TABLE_CHUNKER_IMPLEMENTATION_VERSION = "markdown-table-2"


@dataclass(frozen=True, slots=True)
class _UnitPart:
    order: int
    unit: ParsedUnit
    rendered: str
    raw: str


class ChunkStage:
    async def run(
        self,
        parsed: ParsedSource,
        options: ChunkOptions | None = None,
        *,
        context: PipelineContext | None = None,
    ) -> ChunkSet:
        options = options or ChunkOptions()
        context = context or PipelineContext()
        await context.raise_if_cancelled(StageName.CHUNK)
        await notify_observer(
            context.observer,
            StageEvent(run_id=context.run_id, stage=StageName.CHUNK, type=StageEventType.STARTED),
        )
        try:
            chunks = await self._chunk(parsed, options)
            if not chunks and options.empty_policy == EmptyPolicy.ERROR:
                raise StageInputError(
                    "解析结果没有可切分内容",
                    stage="chunk",
                    code="empty_source",
                    run_id=context.run_id,
                )
            source_version = self._source_version(parsed)
            version_payload = {
                "source_version": source_version,
                "options": options.model_dump(mode="json"),
                "implementation": CHUNKER_IMPLEMENTATION_VERSION,
            }
            # heading_strict preserves the original parsed blocks and does not run
            # the normal table chunker, so it must not claim table metadata.
            has_table = (
                isinstance(parsed, ParsedDocument)
                and options.strategy != "heading_strict"
                and any(block.block_type.lower() == "table" for block in parsed.blocks)
            )
            if has_table:
                version_payload["table_implementation"] = TABLE_CHUNKER_IMPLEMENTATION_VERSION
            chunk_version = content_hash(version_payload)
            units = (
                parsed.units if isinstance(parsed, (ParsedConversation, ParsedRecording)) else ()
            )
            total_tokens = sum(item.token_count or 0 for item in chunks)
            result = ChunkSet(
                descriptor=parsed.descriptor,
                source_version=source_version,
                chunk_version=chunk_version,
                chunks=tuple(chunks),
                units=units,
                stats=ChunkStats(
                    input_units=len(parsed.blocks)
                    if isinstance(parsed, ParsedDocument)
                    else len(units),
                    chunk_count=len(chunks),
                    token_count=total_tokens,
                ),
                metadata={
                    "chunker_implementation": CHUNKER_IMPLEMENTATION_VERSION,
                    **(
                        {"table_chunker_implementation": TABLE_CHUNKER_IMPLEMENTATION_VERSION}
                        if has_table
                        else {}
                    ),
                },
            )
        except (ChunkingError, StageInputError) as exc:
            await notify_observer(
                context.observer,
                StageEvent(
                    run_id=context.run_id,
                    stage=StageName.CHUNK,
                    type=StageEventType.FAILED,
                    error=str(exc),
                ),
            )
            raise
        except Exception as exc:
            error = ChunkingError(
                safe_error_summary(exc, label="切块失败"),
                stage="chunk",
                code="chunking_failed",
                run_id=context.run_id,
                cause_summary=type(exc).__name__,
            )
            await notify_observer(
                context.observer,
                StageEvent(
                    run_id=context.run_id,
                    stage=StageName.CHUNK,
                    type=StageEventType.FAILED,
                    error=str(error),
                ),
            )
            raise error from exc
        await notify_observer(
            context.observer,
            StageEvent(
                run_id=context.run_id,
                stage=StageName.CHUNK,
                type=StageEventType.SUCCEEDED,
                completed=len(result.chunks),
                total=len(result.chunks),
            ),
        )
        return result

    async def _chunk(self, parsed: ParsedSource, options: ChunkOptions) -> list[ChunkItem]:
        if isinstance(parsed, ParsedDocument):
            if options.strategy in {"time_window", "token_window"}:
                raise StageInputError(
                    f"文档来源不支持 {options.strategy}",
                    stage="chunk",
                    code="invalid_chunk_strategy",
                )
            return await self._chunk_document(parsed, options)
        if isinstance(parsed, (ParsedConversation, ParsedRecording)):
            return self._chunk_units(parsed, options)
        raise StageInputError(
            f"未知 ParsedSource: {type(parsed).__name__}",
            stage="chunk",
            code="unsupported_parsed_source",
        )

    async def _chunk_document(
        self, parsed: ParsedDocument, options: ChunkOptions
    ) -> list[ChunkItem]:
        doc = InputDocument(content=parsed.body, is_markdown=True, metadata=dict(parsed.metadata))
        blocks = [
            StructuredBlock(
                block_id=block.block_key,
                block_type=BlockType(block.block_type.upper()),
                raw_content=block.raw_content if block.raw_content is not None else block.content,
                heading=block.heading,
                start_index=block.start_index,
                end_index=block.end_index,
                metadata=dict(block.metadata),
            )
            for block in parsed.blocks
        ]
        if parsed.table_structure is not None:
            blocks = project_table_record_groups(blocks, parsed.table_structure)
        if options.strategy == "heading_strict":
            return self._chunk_document_heading_strict(self._heading_strict_blocks(blocks), options)

        assembler = MarkdownSourceChunkAssembler(
            source_chunk_max_tokens=options.max_tokens,
            overlap_tokens=options.overlap_tokens,
        )
        sections = await MarkdownArticleSectionBuilder(
            section_max_tokens=max(32, min(512, assembler.text_max_tokens // 4)),
            source_chunk_max_tokens=assembler.text_max_tokens,
        ).build_sections(doc, blocks)
        drafts = assembler.assemble_chunks(doc, sections)
        estimator = TokenizerTokenEstimator()
        items: list[ChunkItem] = []
        previous_text = ""
        for draft in drafts:
            if len(draft.content.strip()) < options.min_content_length and not draft.metadata.get(
                "keep_if_short", False
            ):
                previous_text = ""
                continue
            # 从 pipeline 产出的 SectionDraft 构建 SectionItem 列表
            section_items: list[SectionItem] = []
            for order in draft.section_order_indices:
                if order >= len(sections):
                    continue
                sec = sections[order]
                section_items.append(
                    SectionItem(
                        order_index=sec.order_index,
                        render_group_index=sec.render_group_index,
                        heading=sec.heading,
                        content=sec.content,
                        raw_content=sec.raw_content,
                        section_type=sec.section_type,
                        metadata=dict(sec.metadata),
                    )
                )
            section_refs = []
            for order in draft.section_order_indices:
                if order >= len(sections):
                    continue
                section_metadata = sections[order].metadata
                block_key = str(
                    section_metadata.get("reference_key")
                    or section_metadata.get("block_id")
                    or f"section-{order}"
                )
                section_refs.append(
                    SourceReference(
                        reference_type="block",
                        key=block_key,
                        order=order,
                        metadata={
                            key: section_metadata[key]
                            for key in (
                                "record_group_id",
                                "table_index",
                                "cell_range",
                                "identity_cells",
                                "sheet_name",
                            )
                            if key in section_metadata
                        },
                    )
                )
            content = draft.content
            # Mixed chunks may include images, code or formulas after an
            # initial text section. Never carry these across a boundary.
            if all(section.section_type == BlockType.TEXT.value for section in section_items):
                overlap = self._overlap(previous_text, content, options, estimator)
                previous_text = content
                if overlap:
                    content = f"{overlap}\n{content}"
            else:
                previous_text = ""
            items.append(
                ChunkItem(
                    client_key=f"chunk-{len(items)}",
                    rank=len(items),
                    heading=draft.heading,
                    content=content,
                    raw_content=draft.raw_content,
                    chunk_type=draft.chunk_type,
                    references=tuple(section_refs),
                    sections=tuple(section_items),
                    token_count=estimator.estimate_tokens(content),
                    metadata=draft.metadata,
                )
            )
        return items

    @staticmethod
    def _heading_strict_blocks(blocks: list[StructuredBlock]) -> list[StructuredBlock]:
        """Keep legacy table-in-heading behavior while preserving IMAGE blocks.

        The table-aware parser emits TABLE/CODE/FORMULA blocks so normal
        chunking can keep their provenance and boundaries. ``heading_strict``
        historically viewed a whole heading region as one text block, so merge
        TABLE/CODE/FORMULA blocks back into the adjacent TEXT block for this
        strategy only. IMAGE blocks stay separate so their enriched semantic
        text and references are retained.
        """
        normalized: list[StructuredBlock] = []
        pending: StructuredBlock | None = None

        def starts_new_heading_region(block: StructuredBlock) -> bool:
            """块自带标题行时视为新标题区,即使标题文本与上一块相同也不合并。"""
            return block.raw_content.lstrip().startswith("#")

        def flush() -> None:
            nonlocal pending
            if pending is not None:
                normalized.append(pending)
                pending = None

        def merge_text(block: StructuredBlock, *, contains_table: bool = False) -> None:
            nonlocal pending
            if pending is None:
                pending = block
                return
            metadata = dict(pending.metadata)
            merged_ids = list(metadata.get("heading_strict_merged_block_ids", [pending.block_id]))
            merged_ids.append(block.block_id)
            metadata["heading_strict_merged_block_ids"] = merged_ids
            if contains_table or metadata.get("contains_table"):
                metadata["contains_table"] = True
            pending = StructuredBlock(
                block_id=pending.block_id,
                block_type=BlockType.TEXT,
                raw_content=f"{pending.raw_content}{block.raw_content}",
                heading=pending.heading,
                start_index=pending.start_index,
                end_index=block.end_index,
                metadata=metadata,
            )

        for block in blocks:
            if block.block_type == BlockType.IMAGE:
                flush()
                normalized.append(block)
                continue

            if block.block_type in {BlockType.TABLE, BlockType.CODE, BlockType.FORMULA}:
                as_text = StructuredBlock(
                    block_id=block.block_id,
                    block_type=BlockType.TEXT,
                    raw_content=block.raw_content,
                    heading=block.heading,
                    start_index=block.start_index,
                    end_index=block.end_index,
                    metadata=dict(block.metadata),
                )
                if pending is not None and pending.block_type == BlockType.TEXT:
                    merge_text(
                        as_text,
                        contains_table=(block.block_type == BlockType.TABLE),
                    )
                else:
                    flush()
                    pending = as_text
                continue

            if (
                pending is not None
                and pending.block_type == BlockType.TEXT
                and block.block_type == BlockType.TEXT
                and pending.heading == block.heading
                and not starts_new_heading_region(block)
            ):
                merge_text(block)
            else:
                flush()
                pending = block

        flush()
        return normalized

    @staticmethod
    def _chunk_document_heading_strict(
        blocks: list[StructuredBlock],
        options: ChunkOptions,
    ) -> list[ChunkItem]:
        """按每个原始 Markdown 标题 block 切块，不做句子或 token 级二次切分。"""
        estimator = TokenizerTokenEstimator()
        drafts = MarkdownHeadingStrictChunker().split_blocks(blocks)
        items: list[ChunkItem] = []
        for draft in drafts:
            if len(draft.content.strip()) < options.min_content_length and not draft.metadata.get(
                "keep_if_short", False
            ):
                continue
            block_order = draft.section_order_indices[0]
            block = blocks[block_order]
            sections = (
                (
                    SectionItem(
                        order_index=block_order,
                        render_group_index=block_order,
                        heading=block.heading,
                        content=draft.content,
                        raw_content=draft.raw_content,
                        section_type=draft.chunk_type,
                        metadata=dict(block.metadata),
                    ),
                )
                if block.block_type == BlockType.IMAGE
                else ()
            )
            items.append(
                ChunkItem(
                    client_key=f"chunk-{len(items)}",
                    rank=len(items),
                    heading=draft.heading,
                    content=draft.content,
                    raw_content=draft.raw_content,
                    chunk_type=draft.chunk_type,
                    references=(
                        SourceReference(
                            reference_type="block",
                            key=block.block_id,
                            order=block_order,
                        ),
                    ),
                    sections=sections,
                    token_count=estimator.estimate_tokens(draft.content),
                    metadata=draft.metadata,
                )
            )
        return items

    def _chunk_units(
        self,
        parsed: ParsedConversation | ParsedRecording,
        options: ChunkOptions,
    ) -> list[ChunkItem]:
        estimator = TokenizerTokenEstimator()
        strategy = options.strategy
        if strategy == "standard":
            strategy = "token_window" if isinstance(parsed, ParsedRecording) else "time_window"
        if strategy not in {"time_window", "token_window", "overlap"}:
            raise StageInputError(
                f"会话/录音来源不支持 {options.strategy}",
                stage="chunk",
                code="invalid_chunk_strategy",
            )

        recording = isinstance(parsed, ParsedRecording)
        body_budget = text_budget(options.max_tokens, options.overlap_tokens)
        parts: list[_UnitPart] = []
        for order, unit in enumerate(parsed.units):
            rendered = self._render_unit(unit)
            raw = unit.raw_content if unit.raw_content is not None else unit.content
            # The complete source unit is persisted once in ChunkSet.units.
            # A split fragment keeps the same reference and its own excerpt.
            label_length = len(rendered) - len(unit.content)
            for part in split_text(rendered, body_budget, estimator):
                excerpt = raw if part == rendered else part[label_length:]
                parts.append(_UnitPart(order, unit, part, excerpt))
                label_length = max(0, label_length - len(part))

        items: list[ChunkItem] = []
        previous: list[_UnitPart] = []
        previous_body = ""
        start = 0

        def fits(size: int) -> bool:
            if strategy == "time_window" and self._outside_window(
                parts[start].unit,
                parts[start + size - 1].unit,
                options.time_window_seconds,
                recording,
            ):
                return False
            body = self._join_parts(parts[start : start + size]).strip()
            budget = body_budget if previous else options.max_tokens
            return estimator.estimate_tokens(body) <= budget

        while start < len(parts):
            size = max(1, fitting_prefix(len(parts) - start, fits))
            group = parts[start : start + size]
            start += size
            body = self._join_parts(group).strip()
            if len(body) < options.min_content_length:
                previous, previous_body = [], ""
                continue
            overlap = self._overlap(previous_body, body, options, estimator)
            content = f"{overlap}\n{body}" if overlap else body
            # A tail can span multiple short utterances. Cite only the units
            # whose text was actually included, without duplicating message IDs.
            included = self._overlapping_parts(previous, overlap) + group
            referenced = {part.order: part.unit for part in included}
            refs = tuple(
                SourceReference(
                    reference_type="time_range" if recording else "unit",
                    key=unit.unit_key,
                    order=order,
                    start_ms=unit.start_ms,
                    end_ms=unit.end_ms,
                    metadata={
                        "external_id": unit.external_id,
                        "speaker": unit.speaker,
                        "role": unit.role,
                    },
                )
                for order, unit in referenced.items()
            )
            items.append(
                ChunkItem(
                    client_key=f"chunk-{len(items)}",
                    rank=len(items),
                    content=content,
                    raw_content=self._join_parts(group, raw=True),
                    chunk_type="RECORDING" if recording else "CHAT",
                    references=refs,
                    token_count=estimator.estimate_tokens(content),
                    metadata={
                        "strategy": strategy,
                        "start_time": self._iso(included[0].unit.timestamp),
                        "end_time": self._iso(group[-1].unit.timestamp),
                        "start_ms": included[0].unit.start_ms,
                        "end_ms": group[-1].unit.end_ms,
                        **(
                            {"overlap_tokens": estimator.estimate_tokens(overlap)}
                            if overlap
                            else {}
                        ),
                    },
                )
            )
            previous, previous_body = group, body
        return items

    @staticmethod
    def _join_parts(parts: list[_UnitPart], *, raw: bool = False) -> str:
        return "".join(
            ("\n" if index and part.order != parts[index - 1].order else "")
            + (part.raw if raw else part.rendered)
            for index, part in enumerate(parts)
        )

    @staticmethod
    def _outside_window(first: ParsedUnit, unit: ParsedUnit, seconds: int, recording: bool) -> bool:
        if recording and first.start_ms is not None and unit.start_ms is not None:
            return unit.start_ms - first.start_ms > seconds * 1000
        if first.timestamp is not None and unit.timestamp is not None:
            return (unit.timestamp - first.timestamp).total_seconds() > seconds
        # Do not bridge two different clocks when neither provides a shared
        # origin. Fully undated messages continue to use the token budget.
        return (recording and (first.start_ms is None) != (unit.start_ms is None)) or (
            (first.timestamp is None) != (unit.timestamp is None)
        )

    @staticmethod
    def _overlapping_parts(previous: list[_UnitPart], overlap: str) -> list[_UnitPart]:
        if not overlap:
            return []
        remaining = len(overlap)
        for index in range(len(previous) - 1, -1, -1):
            text = previous[index].rendered
            remaining -= len(text.rstrip() if index == len(previous) - 1 else text)
            if index and previous[index - 1].order != previous[index].order:
                remaining -= 1  # separator between units
            if remaining <= 0:
                return previous[index:]
        return previous

    @staticmethod
    def _render_unit(unit: ParsedUnit) -> str:
        label = unit.speaker or unit.role
        return f"{label}: {unit.content}" if label else unit.content

    @staticmethod
    def _iso(value: datetime | None) -> str | None:
        return value.isoformat() if value else None

    @staticmethod
    def _overlap(
        previous: str, content: str, options: ChunkOptions, estimator: TokenizerTokenEstimator
    ) -> str:
        if not previous or not options.overlap_tokens:
            return ""
        length = fitting_prefix(
            len(previous),
            lambda count: estimator.estimate_tokens(previous[-count:]) <= options.overlap_tokens,
        )
        if not length:
            return ""
        # Tokenization at the join may differ from the sum of the individual
        # counts. Shrink the repeated tail only, preserving all new content.
        if estimator.estimate_tokens(f"{previous[-length:]}\n{content}") > options.max_tokens:
            length = fitting_prefix(
                length,
                lambda count: (
                    estimator.estimate_tokens(previous[-count:]) <= options.overlap_tokens
                    and estimator.estimate_tokens(f"{previous[-count:]}\n{content}")
                    <= options.max_tokens
                ),
            )
        return previous[-length:] if length else ""

    @staticmethod
    def _source_version(parsed: ParsedSource) -> str:
        if isinstance(parsed, ParsedDocument):
            content: object = {
                "kind": parsed.kind,
                "body": parsed.body,
                "title": parsed.title,
                "blocks": [block.model_dump(mode="json") for block in parsed.blocks],
                "metadata": parsed.metadata,
                "table_structure": (
                    parsed.table_structure.model_dump(mode="json")
                    if parsed.table_structure is not None
                    else None
                ),
            }
        else:
            content = {
                "kind": parsed.kind,
                "units": [unit.model_dump(mode="json") for unit in parsed.units],
                "metadata": parsed.metadata,
            }
        return content_hash(content)
