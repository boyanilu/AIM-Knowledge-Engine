"""Command-line example for extracting events and searching persisted events.

Configure the engine through environment variables or an env file. The minimum
configuration is documented in the repository ``.env.example``.

Examples::

    python examples/05_extract_and_search.py extract article.md --env-file .env
    python examples/05_extract_and_search.py search "Who led the round?" \
        --scope extracted_events.json --env-file .env

The extract command writes both the portable events and the search scope to a
JSON manifest. The search command can consume that manifest directly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.exceptions import SagError
from aimlab.sag.pipeline import (
    ChunkOptions,
    ExtractionLimits,
    ExtractionOptions,
    QueryProcessingOptions,
    RankingOptions,
    SearchOptions,
    SearchRequest,
    SearchScope,
    SelectionOptions,
)

DEFAULT_MANIFEST = Path("extracted_events.json")
SEARCH_STRATEGIES = (
    "vector",
    "atomic",
    "full_expand",
    "pruned_expand_llm",
    "pruned_expand_rerank",
    "pruned_expand_rff",
)
CHUNK_STRATEGIES = ("standard", "heading_strict", "overlap")
STRUCTURED_OUTPUT_MODES = ("json_schema", "json_object", "prompt_only")
ENTITY_EXTRACTION_MODES = ("disabled", "rewrite", "llm", "lexical")
RANKING_METHODS = ("vector", "weighted", "rrf", "rerank", "llm")
LLM_PROMPT_NAMES = ("llm_rank_events", "select_useful_relations_local")
# 与 pruned_expand_llm 的 profile 默认值一致，只有偏离它时才需要下发 ranking 覆盖。
DEFAULT_LLM_PROMPT_NAME = LLM_PROMPT_NAMES[0]


def _configure_logging(config: EngineConfig) -> None:
    logging.basicConfig(
        level=config.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    if config.log_level != "DEBUG":
        for logger_name in ("elastic_transport.transport", "httpx", "httpcore"):
            logging.getLogger(logger_name).setLevel(logging.WARNING)


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--env-file",
        metavar="PATH",
        help="load engine configuration from an env file (process variables take precedence)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract structured events from a document and search those events."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser(
        "extract",
        help="ingest a document and extract structured events",
    )
    extract_parser.add_argument("source", type=Path, help="source document path")
    extract_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"JSON manifest path (default: {DEFAULT_MANIFEST})",
    )
    extract_parser.add_argument(
        "--custom-prompt",
        help="additional extraction instruction passed to the LLM",
    )
    extract_parser.add_argument(
        "--background",
        help="background context used while extracting the document",
    )
    extract_parser.add_argument(
        "--max-events-per-chunk",
        type=int,
        default=20,
        metavar="N",
        help="maximum events extracted from each chunk (default: 20)",
    )
    extract_parser.add_argument(
        "--structured-output",
        choices=STRUCTURED_OUTPUT_MODES,
        default=None,
        help=(
            "override the LLM structured-output mode for this run "
            "(default: engine config, LLM_STRUCTURED_OUTPUT_MODE / "
            "LLMConfig.structured_output_mode)"
        ),
    )
    extract_parser.add_argument(
        "--chunk-strategy",
        choices=CHUNK_STRATEGIES,
        default="heading_strict",
        help="document chunking strategy (default: heading_strict)",
    )
    extract_parser.add_argument(
        "--chunk-max-tokens",
        type=int,
        default=800,
        metavar="N",
        help="maximum tokens per chunk (default: 800)",
    )
    extract_parser.add_argument(
        "--chunk-overlap-tokens",
        type=int,
        default=0,
        metavar="N",
        help="overlap tokens between chunks when using --chunk-strategy=overlap (default: 0)",
    )
    _add_config_argument(extract_parser)

    search_parser = subparsers.add_parser(
        "search",
        help="search events already persisted by an extract command",
    )
    search_parser.add_argument("query", help="natural-language search query")
    scope_group = search_parser.add_mutually_exclusive_group(required=True)
    scope_group.add_argument(
        "--scope",
        type=Path,
        metavar="MANIFEST",
        help="JSON manifest written by the extract command",
    )
    scope_group.add_argument(
        "--data-source-id",
        action="append",
        metavar="ID",
        help="data source to search; may be provided more than once",
    )
    search_parser.add_argument(
        "--source-id",
        action="append",
        default=[],
        metavar="ID",
        help="optional source restriction; may be provided more than once",
    )
    search_parser.add_argument(
        "--strategy",
        choices=SEARCH_STRATEGIES,
        default="pruned_expand_rff",
        help="search strategy (default: pruned_expand_rff)",
    )
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        metavar="N",
        help="maximum number of events to return (default: 5)",
    )
    search_parser.add_argument(
        "--return-type",
        choices=("event", "chunk"),
        default="event",
        help="return event or chunk hits (default: event)",
    )
    search_parser.add_argument(
        "--entity-extraction",
        choices=ENTITY_EXTRACTION_MODES,
        help="override query entity extraction; 'llm' lets the LLM pick key entities",
    )
    search_parser.add_argument(
        "--ranking-method",
        choices=RANKING_METHODS,
        help="override ranking method; 'llm' ranks candidates with the LLM",
    )
    search_parser.add_argument(
        "--llm-prompt-name",
        choices=LLM_PROMPT_NAMES,
        default=DEFAULT_LLM_PROMPT_NAME,
        help=(
            "prompt used by --ranking-method=llm; 'select_useful_relations_local' "
            "reproduces the SAG-Benchmark relation selection prompt "
            "(default: llm_rank_events)"
        ),
    )
    search_parser.add_argument(
        "--structured-output",
        choices=STRUCTURED_OUTPUT_MODES,
        default=None,
        help=(
            "request-level structured-output mode override for this search "
            "(default: engine config, LLM_STRUCTURED_OUTPUT_MODE / "
            "LLMConfig.structured_output_mode)"
        ),
    )
    search_parser.add_argument(
        "--llm-selection",
        action="store_true",
        help="enable LLM selection to pick the most relevant events",
    )
    search_parser.add_argument(
        "--selection-prompt",
        metavar="TEXT",
        help="custom instruction for LLM selection (implies --llm-selection)",
    )
    search_parser.add_argument(
        "--selection-rationale",
        action="store_true",
        help="include the LLM selection rationale in results (implies --llm-selection)",
    )
    search_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="write the full SearchResult JSON to this path (default: only print the top hits)",
    )
    _add_config_argument(search_parser)

    return parser


def _write_json(payload: dict[str, Any], path: Path | None) -> None:
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if path is None:
        print(content, end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _console_safe(value: object) -> str:
    text = str(value)
    encoding = sys.stderr.encoding or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding)


def _print_top_events(result: Any, limit: int = 3) -> None:
    events = result.events[:limit]
    print(f"Top {len(events)} events:", file=sys.stderr)
    for rank, event in enumerate(events, start=1):
        score = f"{event.score:.6f}" if event.score is not None else "n/a"
        title = _console_safe(event.title or "(untitled)")
        content = _console_safe(" ".join(event.content.split()))
        if len(content) > 240:
            content = content[:237] + "..."
        print(f"{rank}. score={score} id={event.id}", file=sys.stderr)
        print(f"   title: {title}", file=sys.stderr)
        print(f"   content: {content}", file=sys.stderr)


def _print_top_chunks(result: Any, limit: int = 3) -> None:
    chunks = result.chunks[:limit]
    print(f"Top {len(chunks)} chunks:", file=sys.stderr)
    for rank, chunk in enumerate(chunks, start=1):
        score = f"{chunk.score:.6f}" if chunk.score is not None else "n/a"
        title = _console_safe(chunk.title or "(untitled)")
        content = _console_safe(" ".join(chunk.content.split()))
        if len(content) > 240:
            content = content[:237] + "..."
        print(f"{rank}. score={score} id={chunk.id}", file=sys.stderr)
        print(f"   title: {title}", file=sys.stderr)
        print(f"   content: {content}", file=sys.stderr)


def _load_scope(path: Path) -> SearchScope:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"scope manifest does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"scope manifest is not valid JSON: {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"scope manifest must contain a JSON object: {path}")
    scope_payload = payload.get("scope", payload)
    return SearchScope.model_validate(scope_payload)


async def extract_events(args: argparse.Namespace) -> None:
    source = args.source.resolve()
    if not source.is_file():
        raise ValueError(f"source document does not exist: {source}")
    if source == args.output.resolve():
        raise ValueError("output manifest must not overwrite the source document")

    config = EngineConfig.from_env(env_file=args.env_file)
    if args.structured_output is not None:
        config.llm.structured_output_mode = args.structured_output
    _configure_logging(config)
    options = ExtractionOptions(
        custom_prompt=args.custom_prompt,
        background=args.background,
        limits=ExtractionLimits(max_events_per_chunk=args.max_events_per_chunk),
    )
    try:
        chunk_options = ChunkOptions(
            strategy=args.chunk_strategy,
            max_tokens=args.chunk_max_tokens,
            overlap_tokens=args.chunk_overlap_tokens,
        )
    except ValueError as exc:
        raise ValueError(f"invalid chunking options: {exc}") from exc

    async with DataEngine(config) as engine:
        chunks = await engine.ingest(
            source,
            background=args.background,
            chunk_options=chunk_options,
        )
        event_ref = await engine.extract(chunks, options)
        events = await engine.load_events(event_ref)

    scope = SearchScope(
        data_source_ids=(event_ref.data_source_id,),
        source_ids=(event_ref.source_id,),
    )
    payload = {
        "scope": scope.model_dump(mode="json"),
        "reference": event_ref.model_dump(mode="json"),
        "events": [event.model_dump(mode="json") for event in events],
    }
    _write_json(payload, args.output)
    print(
        f"Extracted {event_ref.event_count} events and {event_ref.entity_count} entities. "
        f"Manifest: {args.output.resolve()}",
        file=sys.stderr,
    )


async def search_events(args: argparse.Namespace) -> None:
    if args.scope is not None:
        if args.source_id:
            raise ValueError("--source-id cannot be combined with --scope")
        scope = _load_scope(args.scope)
    else:
        scope = SearchScope(
            data_source_ids=tuple(args.data_source_id),
            source_ids=tuple(args.source_id),
        )

    config = EngineConfig.from_env(env_file=args.env_file)
    _configure_logging(config)

    option_kwargs: dict[str, Any] = {
        "strategy": args.strategy,
        "top_k": args.top_k,
        "return_type": args.return_type,
        "structured_output_mode": args.structured_output,
    }
    if args.entity_extraction is not None:
        option_kwargs["query"] = QueryProcessingOptions(entity_extraction=args.entity_extraction)
    if args.ranking_method is not None:
        ranking: dict[str, Any] = {"method": args.ranking_method}
        if args.ranking_method == "llm":
            ranking["llm_prompt_name"] = args.llm_prompt_name
            ranking["llm_include_content"] = True
            ranking["on_timeout"] = "fallback_to_score"
        option_kwargs["ranking"] = RankingOptions(**ranking)
    elif args.llm_prompt_name != DEFAULT_LLM_PROMPT_NAME:
        option_kwargs["ranking"] = RankingOptions(llm_prompt_name=args.llm_prompt_name)
    enable_selection = (
        args.llm_selection or args.selection_prompt is not None or args.selection_rationale
    )
    if enable_selection:
        option_kwargs["selection"] = SelectionOptions(
            enabled=True,
            custom_prompt=args.selection_prompt,
            include_selection_rationale=args.selection_rationale,
        )

    request = SearchRequest(
        query=args.query,
        scope=scope,
        options=SearchOptions(**option_kwargs),
    )
    async with DataEngine(config) as engine:
        result = await engine.search(request)

    if args.output is not None:
        _write_json(result.model_dump(mode="json"), args.output)
        destination = str(args.output.resolve())
    else:
        destination = "(not written; pass -o to save)"
    if args.return_type == "chunk":
        print(f"Found {len(result.chunks)} chunks. Result: {destination}", file=sys.stderr)
        _print_top_chunks(result)
    else:
        print(f"Found {len(result.events)} events. Result: {destination}", file=sys.stderr)
        _print_top_events(result)


async def run(args: argparse.Namespace) -> None:
    if args.command == "extract":
        await extract_events(args)
    else:
        await search_events(args)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except (OSError, SagError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
