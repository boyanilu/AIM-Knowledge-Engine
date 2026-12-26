from __future__ import annotations

import ast
from pathlib import Path

PIPELINE_ROOT = Path(__file__).parents[2] / "src" / "aimlab" / "sag" / "pipeline"
ENGINE = PIPELINE_ROOT.parent / "engine.py"


def test_pipeline_has_no_orm_provider_or_host_imports() -> None:
    forbidden = (
        "aimlab.sag.db",
        "elasticsearch",
        "lancedb",
        "dataflow",
    )
    violations: list[str] = []
    for path in PIPELINE_ROOT.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            name = None
            if isinstance(node, ast.ImportFrom):
                name = node.module
            elif isinstance(node, ast.Import) and node.names:
                name = node.names[0].name
            if name and name.startswith(forbidden):
                violations.append(f"{path.name}:{node.lineno}:{name}")
    assert violations == []


def test_engine_has_no_last_stage_result_state() -> None:
    source = ENGINE.read_text(encoding="utf-8")
    assert "_last_chunk_ids" not in source
    assert "_load_result" not in source
    assert "async def extract(self, *," not in source
