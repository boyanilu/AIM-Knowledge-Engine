"""Examples should resolve configuration in their own engine worktree."""

import runpy
import shutil
from argparse import Namespace
from pathlib import Path


def test_example_env_paths(tmp_path, monkeypatch):
    checkout = tmp_path / "task" / "engine"
    examples = checkout / "examples"
    examples.mkdir(parents=True)
    source = Path(__file__).resolve().parents[2] / "examples"
    for name in ("06_search_graph_dump.py", "07_multimodal_image.py"):
        shutil.copyfile(source / name, examples / name)

    other = tmp_path / ".env"
    other.write_text("SAG_STORAGE_MODE=lite", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    graph = runpy.run_path(str(examples / "06_search_graph_dump.py"))
    images = runpy.run_path(str(examples / "07_multimodal_image.py"))
    locate = graph["locate_env_file"]
    assert locate(Namespace(env_file=None)) is None
    local = checkout / ".env"
    local.write_text("SAG_STORAGE_MODE=normal", encoding="utf-8")
    assert locate(Namespace(env_file=None)) == images["ENV_FILE"] == local
    assert locate(Namespace(env_file=str(other))) == other
