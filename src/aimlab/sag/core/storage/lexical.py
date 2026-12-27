"""Match clauses used by SQL-backed BM25 adapters."""

from __future__ import annotations

from typing import Any


def split_lexical(
    query: dict[str, Any] | None,
) -> tuple[str, list[tuple[str, float]]] | None:
    """提取词法子句,返回 (查询文本, [(字段, 权重)]);无词法子句返回 ``None``。

    支持 ``multi_match``(含 ``title^2`` 权重)与 ``match``(含嵌套 dict 形式),
    可出现在顶层或 ``bool.must`` 里;其余子句(term/terms/range…)留给
    ``_translate_filter`` 作过滤。参考 LanceDB 的 ``_split_lexical`` 语义。
    """

    def _parse(node: dict[str, Any]) -> tuple[str, list[tuple[str, float]]] | None:
        if "multi_match" in node:
            mm = node["multi_match"]
            fields: list[tuple[str, float]] = []
            for raw in mm.get("fields") or []:
                name, _, boost = str(raw).partition("^")
                if name:
                    fields.append((name, float(boost) if boost else 1.0))
            text = mm.get("query")
            # Keep a text request distinct from a pure filter even when every field is empty.
            return (str(text), fields) if text else None
        if "match" in node:
            ((f, v),) = node["match"].items()
            text = v.get("query") if isinstance(v, dict) else v
            return (str(text), [(f, 1.0)]) if text else None
        return None

    if not query:
        return None
    found = _parse(query)
    if found:
        return found
    if "bool" in query:
        must = query["bool"].get("must", [])
        must = must if isinstance(must, list) else [must]
        for child in must:
            if isinstance(child, dict) and (parsed := _parse(child)):
                return parsed
    return None
