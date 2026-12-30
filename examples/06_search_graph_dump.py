"""Save a search result and its graph under .zleap/search_debug/.

From the engine worktree, use an indexed source and the settings in api.md.

    uv run --no-sync python examples/06_search_graph_dump.py --data-source-id SOURCE_ID --query "Acme"

The default pruned_expand_rff strategy requires lexical search. For a vector-only
backend, pass --strategy vector and expect no graph or paths.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.pipeline import (
    GraphSearchOptions,
    RankingOptions,
    SearchOptions,
    SearchOutputOptions,
    SearchRequest,
    SearchResult,
    SearchScope,
)

# Include search diagnostics from loggers outside the pipeline.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)

OUTPUT_DIR = Path(".zleap") / "search_debug"

STRATEGIES = ("vector", "atomic", "full_expand", "pruned_expand_llm", "pruned_expand_rff")

# Ranking options for the profiles used in this example.
_ALLOWED_RANKING: dict[str, frozenset[str]] = {
    "vector": frozenset({"vector"}),
    "atomic": frozenset({"vector", "llm"}),
    "full_expand": frozenset({"vector", "weighted", "rrf", "rerank", "llm"}),
    "pruned_expand_llm": frozenset({"vector", "weighted", "rrf", "rerank", "llm"}),
    "pruned_expand_rff": frozenset({"vector", "weighted", "rrf", "rerank", "llm"}),
}

_MAX_HOPS_STRATEGY = "full_expand"

_ALLOWS_PATHS = frozenset({"atomic", "full_expand", "pruned_expand_llm", "pruned_expand_rff"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save a search result and graph under .zleap/search_debug/"
    )
    parser.add_argument("--data-source-id", required=True, help="Bound data source ID")
    parser.add_argument("--query", required=True, help="Search query")
    parser.add_argument("--return-type", choices=("event", "chunk"), default="event")
    parser.add_argument("--strategy", choices=STRATEGIES, default="pruned_expand_rff")
    parser.add_argument(
        "--ranking",
        choices=("vector", "weighted", "rrf", "rerank", "llm"),
        default=None,
        help="Ranking method (defaults to the selected profile)",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Maximum number of hits (default 10)")
    parser.add_argument(
        "--max-hops",
        type=int,
        default=None,
        help=f"Graph hops ({_MAX_HOPS_STRATEGY} only)",
    )
    parser.add_argument(
        "--include-chunk",
        action="store_true",
        help="Include source chunks with event results",
    )
    parser.add_argument(
        "--include-event",
        action="store_true",
        help="Include related events with chunk results",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Configuration file (defaults to the engine worktree .env)",
    )
    return parser.parse_args()


def locate_env_file(args: argparse.Namespace) -> Path | None:
    """Use the explicit file or this engine worktree's .env."""
    if args.env_file:
        return Path(args.env_file)
    local = Path(__file__).resolve().parents[1] / ".env"
    return local if local.is_file() else None


def summarize(result, args: argparse.Namespace) -> str:
    lines: list[str] = []
    lines.append(f"query        : {result.original_query}")
    lines.append(f"return_type  : {args.return_type}")
    ranking_stats = result.stats.get("ranking")
    actual_ranking = ranking_stats.get("method") if isinstance(ranking_stats, dict) else None
    lines.append(f"strategy     : {args.strategy}   ranking: {actual_ranking or args.ranking}")
    lines.append(f"events       : {len(result.events)}   chunks: {len(result.chunks)}")

    graph = result.graph
    if graph is None:
        lines.append("graph        : (unavailable)")
    else:
        nodes = graph.nodes if hasattr(graph, "nodes") else ()
        clues = graph.clues if hasattr(graph, "clues") else ()
        by_type: dict[str, int] = {}
        for node in nodes:
            by_type[node.type] = by_type.get(node.type, 0) + 1
        counts = "  ".join(f"{t}:{n}" for t, n in sorted(by_type.items()))
        final = sum(1 for c in clues if c.visibility == "final")
        lines.append(
            f"graph        : {len(nodes)} nodes [{counts}]   {len(clues)} edges (final:{final})"
        )

    keys = list(result.paths.shortest_paths) if result.paths is not None else []
    lines.append(f"paths        : {len(keys)} answer nodes {keys}")
    return "\n".join(lines)


async def run_search(args: argparse.Namespace) -> SearchResult:
    env_file = locate_env_file(args)
    config = EngineConfig.from_env(env_file=str(env_file) if env_file else None)
    print(f"env={env_file or '<process environment>'}")
    print(f"relational={config.relational.provider}  vector={config.vector.provider}")

    overrides: dict[str, object] = {}
    if args.max_hops is not None:
        overrides["graph"] = GraphSearchOptions(max_hops=args.max_hops)
    options = SearchOptions(
        strategy=args.strategy,
        top_k=args.top_k,
        return_type=args.return_type,
        ranking=RankingOptions(method=args.ranking),
        output=SearchOutputOptions(
            return_graph=True,
            return_paths=args.strategy in _ALLOWS_PATHS,
            include_chunk=args.include_chunk,
            include_event=args.include_event,
        ),
        **overrides,
    )
    request = SearchRequest(
        query=args.query,
        scope=SearchScope(data_source_ids=(args.data_source_id,)),
        options=options,
    )

    async with DataEngine(config, data_source_id=args.data_source_id) as engine:
        result = await engine.search(request)
    return result


def save(result, args: argparse.Namespace) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ranking_stats = result.stats.get("ranking")
    actual_ranking = ranking_stats.get("method") if isinstance(ranking_stats, dict) else None
    ranking_tag = actual_ranking or args.ranking or "default"
    source_tag = hashlib.sha256(args.data_source_id.encode("utf-8")).hexdigest()[:12]
    prefix = f"{args.strategy}_{args.return_type}_{ranking_tag}_{source_tag}_{stamp}_"
    payload = result.model_dump(mode="json")
    payload["_meta"] = {
        "data_source_id": args.data_source_id,
        "return_type": args.return_type,
        "strategy": args.strategy,
        "ranking": args.ranking,
        "ranking_resolved": actual_ranking,
        "top_k": args.top_k,
    }
    data = json.dumps(payload, ensure_ascii=False, indent=2)
    # Create exclusively and retry name collisions, including across processes.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=OUTPUT_DIR, prefix=prefix, suffix=".json", delete=False
    ) as output:
        output.write(data)
    return OUTPUT_DIR / Path(output.name).name


def main() -> int:
    args = parse_args()
    if args.ranking is not None and args.ranking not in _ALLOWED_RANKING[args.strategy]:
        print(
            f"{args.strategy} does not support ranking {args.ranking!r}. "
            f"Choose from {sorted(_ALLOWED_RANKING[args.strategy])}.",
            file=sys.stderr,
        )
        return 2
    if args.max_hops is not None and args.strategy != _MAX_HOPS_STRATEGY:
        print(
            f"--max-hops requires --strategy {_MAX_HOPS_STRATEGY}.",
            file=sys.stderr,
        )
        return 2
    if args.include_chunk and args.return_type != "event":
        print(
            "--include-chunk requires --return-type=event.",
            file=sys.stderr,
        )
        return 2
    if args.include_event and args.return_type != "chunk":
        print(
            "--include-event requires --return-type=chunk.",
            file=sys.stderr,
        )
        return 2

    try:
        result = asyncio.run(run_search(args))
    except Exception as exc:
        print(f"Search failed with {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(summarize(result, args))
    path = save(result, args)
    print(f"\nSaved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
