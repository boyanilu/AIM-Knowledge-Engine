"""Examples should resolve configuration in their own engine worktree."""

import json
import runpy
import shutil
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace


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


def test_graph_exports_preserve_each_call_in_the_same_second(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path(__file__).resolve().parents[2] / "examples" / "06_search_graph_dump.py"
    save = runpy.run_path(str(source))["save"]
    clock = SimpleNamespace(strftime=lambda fmt: "20241201_000000")
    monkeypatch.setitem(save.__globals__, "time", clock)
    args = Namespace(strategy="vector", return_type="event", ranking=None, top_k=10)
    exported = []
    sources = ["first", "second", "first"]
    for i, source_id in enumerate(sources):
        args.data_source_id = source_id
        result = SimpleNamespace(stats={}, model_dump=lambda *, mode, n=i: {"number": n})
        exported.append(save(result, args))
    assert len(set(exported)) == 3
    for i, path in enumerate(exported):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["_meta"]["data_source_id"] == sources[i]
        assert payload["number"] == i
