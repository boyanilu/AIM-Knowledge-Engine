"""搜索调试脚本：对给定信息源跑一次搜索（返回事项 / chunk），保存完整结果（含图谱）。

用途
----
验证 ``return_type="event" | "chunk"`` 时 ``SearchResult`` 的完整输出，特别是
``graph``（节点/边）与 ``paths`` 路径分析结果。

用法（配置见 examples/03_from_env.py；脚本会自动探测仓库根的 ``.env`` 文件，也可用
``--env-file`` 显式指定）：:

    # 最小：信息源 id + 问题，其余取默认（策略 pruned_expand_rff，返回 event，排序 rrf）
    python examples/06_search_graph_dump.py --data-source-id <ds_id> --query "问题"

    # 完整：指定 return type / 策略 / 排序方法
    python examples/06_search_graph_dump.py \\
        --data-source-id <ds_id> --query "问题" \\
        --return-type chunk --strategy pruned_expand_llm --ranking llm

    # 多跳：原 sag_bench_hop 已删除，改为 full_expand + --max-hops
    python examples/06_search_graph_dump.py \\
        --data-source-id <ds_id> --query "问题" \\
        --strategy full_expand --max-hops 2

结果保存到 ``.zleap/search_debug/<策略>_<return_type>_<排序>_<时间戳>.json``。
该目录位于仓库 gitignore 覆盖的 ``.zleap/`` 下，保存内容不会进入 git 记录。

注意
----
- ``vector`` 不出图谱（``allow_graph_output=False``）：请求的 ``return_graph`` 会被
  引擎剥离并记 warning，``result.graph`` 为 None，其余字段照常输出。
- 路径分析（``return_paths``）除 ``vector`` 外都支持；``vector`` 的 profile 设了
  ``allow_paths=False``。``atomic`` 与四个图策略共享 ``base.py`` 骨架，同样出图谱与路径。
- ``pruned_expand_rff`` 需要 BM25 能力（LanceDB / Elasticsearch 向量后端）；pgvector 上会抛
  ``MissingCapabilityError``。其余策略对图输出无此要求。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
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

# 默认日志系统不挂 aimlab.sag.* 子树（utils/logger.py 只配 pipeline logger），
# 这里给 root 加 INFO handler，让 production.py 的 [PRODUCTION] 日志能露出。
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)

# 输出目录：.zleap 已 gitignore，保存内容不进 git。
OUTPUT_DIR = Path(".zleap") / "search_debug"

STRATEGIES = ("vector", "atomic", "full_expand", "pruned_expand_llm", "pruned_expand_rff")

# 各策略 profile 允许的排序方法（与 modules/search/profiles.py 的 policy 对齐）。
_ALLOWED_RANKING: dict[str, frozenset[str]] = {
    "vector": frozenset({"vector"}),
    "atomic": frozenset({"vector", "llm"}),
    "full_expand": frozenset({"vector", "weighted", "rrf", "rerank", "llm"}),
    "pruned_expand_llm": frozenset({"vector", "weighted", "rrf", "rerank", "llm"}),
    "pruned_expand_rff": frozenset({"vector", "weighted", "rrf", "rerank", "llm"}),
}

# 多跳只能通过 full_expand + graph.max_hops 表达（原 sag_bench_hop 已删除）。
_MAX_HOPS_STRATEGY = "full_expand"

# 只有 vector 的 policy 设了 allow_paths=False，其余策略可出路径分析。
_ALLOWS_PATHS = frozenset({"atomic", "full_expand", "pruned_expand_llm", "pruned_expand_rff"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="搜索并保存完整结果（含图谱）到 .zleap/search_debug/"
    )
    parser.add_argument(
        "--data-source-id", required=True, help="信息源 id（DataEngine.data_source_id）"
    )
    parser.add_argument("--query", required=True, help="搜索问题")
    parser.add_argument("--return-type", choices=("event", "chunk"), default="event")
    parser.add_argument("--strategy", choices=STRATEGIES, default="pruned_expand_rff")
    parser.add_argument(
        "--ranking",
        choices=("vector", "weighted", "rrf", "rerank", "llm"),
        default=None,
        help="排序方法；缺省走 profile 默认（pruned_expand_llm=llm, pruned_expand_rff=rrf 等）",
    )
    parser.add_argument("--top-k", type=int, default=10, help="返回条数（默认 10）")
    parser.add_argument(
        "--max-hops",
        type=int,
        default=None,
        help=f"图扩展跳数（仅 {_MAX_HOPS_STRATEGY}；缺省用 profile 默认值）",
    )
    parser.add_argument(
        "--include-chunk",
        action="store_true",
        help="event 路由下，每个 event 附带来源 chunk 详情（仅 return_type=event）",
    )
    parser.add_argument(
        "--include-event",
        action="store_true",
        help="chunk 路由下，每个 chunk 附带关联 event 详情（仅 return_type=chunk）",
    )
    parser.add_argument(
        "--env-file", type=str, default=None, help=".env 文件路径（缺省自动探测 cwd 与仓库根）"
    )
    return parser.parse_args()


def locate_env_file(args: argparse.Namespace) -> Path | None:
    """定位 .env：显式指定优先，其次 cwd，再仓库根（packages/sag/examples → 上三层）。"""
    if args.env_file:
        return Path(args.env_file)
    for candidate in (Path(".env"), Path(__file__).resolve().parents[3] / ".env"):
        if candidate.is_file():
            return candidate
    return None


def summarize(result, args: argparse.Namespace) -> str:
    """在 dump 前从对象统计图谱构成，便于终端概览。"""
    lines: list[str] = []
    lines.append(f"query        : {result.original_query}")
    lines.append(f"return_type  : {args.return_type}")
    ranking_stats = result.stats.get("ranking")
    actual_ranking = ranking_stats.get("method") if isinstance(ranking_stats, dict) else None
    lines.append(f"strategy     : {args.strategy}   ranking: {actual_ranking or args.ranking}")
    lines.append(f"events       : {len(result.events)}   chunks: {len(result.chunks)}")

    graph = result.graph
    if graph is None:
        lines.append("graph        : (未启用 return_graph)")
    else:
        nodes = graph.nodes if hasattr(graph, "nodes") else ()
        clues = graph.clues if hasattr(graph, "clues") else ()
        by_type: dict[str, int] = {}
        for node in nodes:
            by_type[node.type] = by_type.get(node.type, 0) + 1
        counts = "  ".join(f"{t}:{n}" for t, n in sorted(by_type.items()))
        final = sum(1 for c in clues if c.visibility == "final")
        lines.append(
            f"graph        : {len(nodes)} 节点 [{counts}]   {len(clues)} 边 (final:{final})"
        )

    # 路径分析结果：chunk 模式下以 chunk_id 为键，event 模式下以 event_id 为键。
    keys = list(result.paths.shortest_paths) if result.paths is not None else []
    lines.append(f"paths        : {len(keys)} 个答案节点 → {keys}")
    return "\n".join(lines)


async def run_search(args: argparse.Namespace) -> SearchResult:
    env_file = locate_env_file(args)
    config = EngineConfig.from_env(env_file=str(env_file) if env_file else None)
    print(f"env={env_file or '<进程环境变量>'}")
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
    name = f"{args.strategy}_{args.return_type}_{ranking_tag}_{stamp}.json"
    path = OUTPUT_DIR / name
    payload = result.model_dump(mode="json")
    payload["_meta"] = {
        "data_source_id": args.data_source_id,
        "return_type": args.return_type,
        "strategy": args.strategy,
        "ranking": args.ranking,
        "ranking_resolved": actual_ranking,
        "top_k": args.top_k,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> int:
    args = parse_args()
    if args.ranking is not None and args.ranking not in _ALLOWED_RANKING[args.strategy]:
        print(
            f"错误：策略 {args.strategy} 不允许排序方法 {args.ranking!r}；"
            f"允许 {sorted(_ALLOWED_RANKING[args.strategy])}",
            file=sys.stderr,
        )
        return 2
    if args.max_hops is not None and args.strategy != _MAX_HOPS_STRATEGY:
        print(
            f"错误：--max-hops 仅适用于策略 {_MAX_HOPS_STRATEGY}，当前为 {args.strategy}。",
            file=sys.stderr,
        )
        return 2
    if args.include_chunk and args.return_type != "event":
        print(
            "错误：--include-chunk 仅在 --return-type=event 时生效。",
            file=sys.stderr,
        )
        return 2
    if args.include_event and args.return_type != "chunk":
        print(
            "错误：--include-event 仅在 --return-type=chunk 时生效。",
            file=sys.stderr,
        )
        return 2

    try:
        result = asyncio.run(run_search(args))
    except Exception as exc:  # SagError 及底层错误统一拦截，便于调试
        print(f"搜索失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(summarize(result, args))
    path = save(result, args)
    print(f"\n[已保存] {path}  （.zleap/ 已 gitignore，内容不进 git）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
