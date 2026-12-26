"""MySQL 目标 DDL 快照守卫(免真机)。

把 normal/lite ORM 目标模型编译成 MySQL 建表 DDL 并与评审后的快照文件比对。
任何无意结构漂移都会让本测试失败。

若为有意的 schema 变更,用 ``SAG_REGEN_MYSQL_SNAPSHOT=1 pytest`` 重新生成快照,
并在评审中确认变更；旧库迁移由宿主项目负责。
"""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy.dialects import mysql
from sqlalchemy.schema import CreateIndex, CreateTable

import aimlab.sag.db.models  # noqa: F401  注册全部 ORM 表到 Base.metadata
from aimlab.sag.db.base import Base

_SNAPSHOT = Path(__file__).parent / "mysql_schema.snapshot.sql"


def render_mysql_ddl() -> str:
    """确定性地把全部表 + 索引编译为 MySQL DDL 文本。"""
    dialect = mysql.dialect()
    # Pin the offline target: SQLAlchemy 2.0/2.1 differ when no server version is known.
    dialect.server_version_info = (8, 0, 13)
    parts: list[str] = []
    for table in Base.metadata.sorted_tables:  # 拓扑+名称排序,稳定
        parts.append(str(CreateTable(table).compile(dialect=dialect)).strip() + ";")
        for index in sorted(table.indexes, key=lambda i: i.name or ""):
            parts.append(str(CreateIndex(index).compile(dialect=dialect)).strip() + ";")
    # SQLAlchemy 的 MySQL compiler 会在逗号后产生行尾空格，快照先
    # 归一化，避免无意义的 whitespace diff。
    return "\n".join(line.rstrip() for line in "\n".join(parts).splitlines()) + "\n"


def test_mysql_schema_matches_target_snapshot() -> None:
    current = render_mysql_ddl()

    if os.getenv("SAG_REGEN_MYSQL_SNAPSHOT") == "1" or not _SNAPSHOT.exists():
        _SNAPSHOT.write_text(current, encoding="utf-8")

    expected = _SNAPSHOT.read_text(encoding="utf-8")
    assert current == expected, "MySQL 目标 DDL 与快照不一致——若为有意变更,请重新生成并评审。"
