"""Core clients consume injected configuration and never read process environment."""

from __future__ import annotations

import ast
from pathlib import Path

CORE_ROOT = Path(__file__).parents[2] / "src" / "aimlab" / "sag" / "core"
AI_ROOT = CORE_ROOT / "ai"


def test_core_does_not_read_environment_configuration() -> None:
    violations: list[str] = []
    for path in CORE_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "from_env"
            ):
                violations.append(f"{path.relative_to(CORE_ROOT)}:{node.lineno}:from_env")
            if isinstance(node, ast.ImportFrom) and node.module == "os":
                for name in node.names:
                    if name.name in {"environ", "getenv"}:
                        violations.append(
                            f"{path.relative_to(CORE_ROOT)}:{node.lineno}:os.{name.name}"
                        )
            if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
                continue
            if node.value.id == "os" and node.attr in {"environ", "getenv"}:
                violations.append(f"{path.relative_to(CORE_ROOT)}:{node.lineno}:os.{node.attr}")

    assert violations == []


def test_core_ai_does_not_use_generic_io_retry_policy() -> None:
    violations: list[str] = []
    for path in AI_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            imported = {name.name for name in node.names}
            if node.module == "aimlab.sag.utils.retry" or (
                node.module == "aimlab.sag.utils" and "is_retryable_error" in imported
            ):
                violations.append(f"{path.relative_to(AI_ROOT)}:{node.lineno}:{node.module}")

    assert violations == []
