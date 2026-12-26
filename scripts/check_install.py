"""Verify a non-editable install and optionally resolve the AIM API's SAG imports."""

from __future__ import annotations

import argparse
import ast
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

import aimlab.sag


def check_package() -> None:
    dist = distribution("aimlab-sag")
    if dist.version != aimlab.sag.__version__:
        raise SystemExit(f"Unexpected AIM engine version: {dist.version}, {aimlab.sag.__version__}")
    if dist.metadata.get_all("Author") != ["aimlab"] or "Author-email" in dist.metadata:
        raise SystemExit("Expected aimlab as the sole package author")
    if "postgres" not in dist.metadata.get_all("Provides-Extra", []):
        raise SystemExit("Missing aimlab-sag[postgres]")
    if any(path.parts[:2] == ("zleap", "sag") for path in dist.files or []):
        raise SystemExit("The AIM wheel must not package the upstream namespace")
    requirements = [Requirement(item) for item in dist.requires or []]
    if any(canonicalize_name(r.name) == "zleap-sag" for r in requirements):
        raise SystemExit("The AIM wheel must not depend on the upstream distribution")
    # A stale PKG-INFO can silently drop this fork's tokenizer constraint.
    runtime = {r.name: r.specifier for r in requirements if r.marker is None}
    if runtime.get("tokenizers") != SpecifierSet(">=0.22,<1"):
        raise SystemExit(
            "Expected AIM's tokenizers>=0.22,<1. Check the package source and PKG-INFO."
        )
    licenses = {
        "LICENSE",
        "LICENSES/Qwen3-8B.txt",
        "LICENSES/ToolGood.Words.txt",
        "THIRD_PARTY_NOTICES.md",
    }
    if not licenses.issubset(dist.metadata.get_all("License-File", [])):
        raise SystemExit("Missing bundled license files or third-party notices")
    source = Path(__file__).resolve().parents[1] / "src" / "aimlab" / "sag"
    installed = Path(aimlab.sag.__file__).resolve().parent
    location = Path(str(dist.locate_file("aimlab/sag"))).resolve()
    if installed == source or installed != location:
        raise SystemExit(f"Expected a non-editable installation, got {installed}")

    def files(root: Path) -> set[Path]:
        return {
            p.relative_to(root)
            for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }

    expected, actual = files(source), files(installed)
    differences = expected ^ actual
    for path in expected & actual:
        if (source / path).read_bytes() != (installed / path).read_bytes():
            differences.add(path)
    if differences:
        raise SystemExit(
            f"Missing, extra or changed package files: {sorted(map(str, differences))}"
        )
    print(f"aimlab-sag {dist.version}: {len(actual)} matching package files in {installed}")


def check_aim_imports(api: Path) -> None:
    # Inspect syntax only. Do not import AIM or load its environment or databases.
    imports: dict[str, set[str]] = {}

    def record(path: Path, module: str, names: set[str]) -> None:
        if module in {"aimlab", "zleap"} and "sag" in names:
            module, names = f"{module}.sag", set()
        if module == "zleap.sag" or module.startswith("zleap.sag."):
            raise SystemExit(f"Upstream import {module} in {path}")
        if module == "aimlab.sag" or module.startswith("aimlab.sag."):
            imports.setdefault(module, set()).update(names)

    for package in ("sag_api", "sag_agent"):
        for path in (api / package).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    record(path, node.module, {n.name for n in node.names})
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        record(path, alias.name, set())
    if not imports:
        raise SystemExit(f"No aimlab.sag imports found under {api}. Expected apps/api.")
    for module, names in sorted(imports.items()):
        imported = __import__(module, fromlist=tuple(names))
        for name in sorted(names):
            getattr(imported, name)
    print(f"AIM imports resolved: {len(imports)} modules, {sum(map(len, imports.values()))} names")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aim-api", type=Path, help="Path to AIM Knowledge Base apps/api")
    args = parser.parse_args()
    check_package()
    if args.aim_api:
        check_aim_imports(args.aim_api)
