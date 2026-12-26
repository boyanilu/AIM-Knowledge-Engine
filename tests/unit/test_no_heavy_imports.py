"""导入链隔离:默认(lancedb+sqlite)路径不得触及 elasticsearch / elasticsearch_dsl / aiomysql。

用子进程 + sys.meta_path 屏蔽这三个重依赖后,导入 DataEngine.start() 会拉起的整条模块链,
并以 lancedb 解析出向量客户端。dev 环境即使装了这些包也能验证——因为屏蔽发生在 import 前。
这是 M3(ES/MySQL 降级为可选 extra)的回归防线。
"""

from __future__ import annotations

import subprocess
import sys

_CHILD = r"""
import sys

class _Blocker:
    BLOCKED = {"elasticsearch", "elasticsearch_dsl", "aiomysql", "sumy", "nltk", "jieba"}
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.BLOCKED:
            raise ImportError("BLOCKED heavy import: " + name)
        return None

sys.meta_path.insert(0, _Blocker())

# DataEngine.start() 惰性导入的整条链
import aimlab.sag
import aimlab.sag.core.storage
import aimlab.sag.modules.search.executors
import aimlab.sag.modules.search.vector
import aimlab.sag.modules.search.atomic
import aimlab.sag.modules.extract.extractor
import aimlab.sag.modules.load.processor

from aimlab.sag.config import EmbeddingConfig, EngineConfig, LLMConfig
from aimlab.sag.core.resources import build_container

config = EngineConfig(
    storage_mode="normal",
    data_dir=".zleap_test",
    llm=LLMConfig(api_key="k", model="m"),
    embedding=EmbeddingConfig(model="e"),
)
store = build_container(config).vector
assert type(store).__name__ == "LanceDBVectorStore", type(store).__name__

for mod in ("elasticsearch", "elasticsearch_dsl", "aiomysql", "sumy", "nltk", "jieba"):
    assert mod not in sys.modules, mod + " was imported on the default path"

assert "aimlab.sag.guard.providers.toolgood" not in sys.modules
assert "aimlab.sag.modules.guard.toolgood_words" not in sys.modules

print("OK")
"""


def test_default_path_imports_no_heavy_deps() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert result.stdout.strip().endswith("OK")
