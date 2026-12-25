"""Verify a non-editable install and optionally resolve the AIM API's SAG imports."""

from __future__ import annotations

import argparse
import ast
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

import zleap.sag


def check_package() -> None:
    dist = distribution("zleap-sag")
    if dist.version != zleap.sag.__version__ or dist.version != "0.15.0":
        raise SystemExit(f"Unexpected AIM engine version: {dist.version}, {zleap.sag.__version__}")
    if "postgres" not in dist.metadata.get_all("Provides-Extra", []):
        raise SystemExit("Missing zleap-sag[postgres]")
    # The upstream wheel has the same name, version and initial runtime files.
    # A stale PKG-INFO can also silently drop this fork's tokenizer constraint.
    requirements = [Requirement(item) for item in dist.requires or []]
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
    source = Path(__file__).resolve().parents[1] / "src" / "zleap" / "sag"
    installed = Path(zleap.sag.__file__).resolve().parent
    location = Path(str(dist.locate_file("zleap/sag"))).resolve()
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
    print(f"zleap-sag {dist.version}: {len(actual)} matching package files in {installed}")


def check_aim_imports(api: Path) -> None:
    # Inspect syntax only. Do not import AIM or load its environment or databases.
    imports: dict[str, set[str]] = {}
    for package in ("sag_api", "sag_agent"):
        for path in (api / package).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and not node.level and node.module:
                    if node.module == "zleap.sag" or node.module.startswith("zleap.sag."):
                        imports.setdefault(node.module, set()).update(n.name for n in node.names)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "zleap.sag" or alias.name.startswith("zleap.sag."):
                            imports.setdefault(alias.name, set())
    if not imports:
        raise SystemExit(f"No SAG imports found under {api}. Expected apps/api.")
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
