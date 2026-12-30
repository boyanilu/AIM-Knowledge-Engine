"""零基础设施生命周期(免真机:本地 SQLite + LanceDB,无网络)。

验证必填 storage_mode 下 start 沿用指定目录、建表并创建 data_source。
不发起任何 LLM/embedding 调用,故无需 API key 生效。
"""

from __future__ import annotations

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig


async def test_zero_infra_start_creates_dirs_schema_and_source(tmp_path) -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "zdata"),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    async with DataEngine(cfg) as engine:
        # 目录落盘
        assert (tmp_path / "zdata" / "sag.db").exists()
        assert (tmp_path / "zdata" / "lancedb").exists()
        # 自动建表:data_source 可查
        from sqlalchemy import text

        sid = await engine._ensure_source()
        assert sid
        async with engine._session_factory() as session:
            n = (await session.execute(text("SELECT count(*) FROM data_source"))).scalar()
        assert n == 1


async def test_zero_infra_uses_lancedb_and_sqlite_adapters(tmp_path) -> None:
    from aimlab.sag.core.adapters import defaults

    cfg = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "zdata"),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    async with DataEngine(cfg) as engine:
        from aimlab.sag.core.adapters.limited import LimitedVectorStore

        assert isinstance(engine.resources.vector, LimitedVectorStore)
        assert isinstance(engine.resources.vector.inner, defaults.LanceDBVectorStore)
        assert isinstance(engine.resources.relational, defaults.SqlAlchemyRelationalStore)
        assert engine.resources.relational.provider == "sqlite"
        # 生产路径只暴露正式 VectorStore，不穿透到底层 provider 客户端。
        from aimlab.sag.core.adapters import VectorStore

        assert isinstance(engine.resources.vector, VectorStore)


async def test_default_entity_types_seeded_and_idempotent(tmp_path) -> None:
    """start() 幂等播种默认实体类型;二次启动不重复插入。"""
    from sqlalchemy import func, select

    from aimlab.sag.db.models import EntityType

    cfg = EngineConfig(
        storage_mode="normal",
        data_dir=str(tmp_path / "z"),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )

    async def _count_defaults(engine: DataEngine) -> int:
        async with engine._session_factory() as s:
            return (
                await s.execute(
                    select(func.count())
                    .select_from(EntityType)
                    .where(EntityType.is_default.is_(True))
                )
            ).scalar() or 0

    async with DataEngine(cfg) as engine:
        assert await _count_defaults(engine) == 10  # 首次播种
    # 复用同一 data_dir 再启动 → 幂等,不翻倍
    async with DataEngine(cfg) as engine:
        assert await _count_defaults(engine) == 10


async def test_custom_entity_types_seeded_and_only_new_added(tmp_path) -> None:
    """init 自定义实体类型:内建默认 + 自定义都播种;重启只加新的、已存在跳过。"""
    from sqlalchemy import select

    from aimlab.sag.db.models import EntityType

    data_dir = str(tmp_path / "z")

    async def _global_types(engine: DataEngine) -> set[str]:
        async with engine._session_factory() as s:
            rows = (
                await s.execute(select(EntityType.type).where(EntityType.scope == "global"))
            ).all()
        return {r[0] for r in rows}

    # 字符串 + 对象/字典混用
    cfg = EngineConfig(
        storage_mode="normal",
        data_dir=data_dir,
        entity_types=["contract", {"type": "invoice", "name": "Invoice", "description": "发票"}],
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    async with DataEngine(cfg) as engine:
        types = await _global_types(engine)
        assert {"contract", "invoice"} <= types  # 自定义已播种
        assert "person" in types  # 内建默认仍在
        assert len(types) == 12  # 10 默认 + 2 自定义

    # 再启动:contract 已存在(跳过)+ party 新增(只加新的)
    cfg2 = EngineConfig(
        storage_mode="normal",
        data_dir=data_dir,
        entity_types=["contract", "party"],
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    async with DataEngine(cfg2) as engine:
        types = await _global_types(engine)
        assert "party" in types
        assert len(types) == 13  # 仅 +party;contract 未重复


async def test_replace_entity_types_distinguishes_empty_from_unspecified(tmp_path) -> None:
    from sqlalchemy import select

    from aimlab.sag.db.models import EntityType

    async def active(types=None):
        config = EngineConfig(
            storage_mode="normal",
            data_dir=str(tmp_path),
            entity_types_mode="replace",
            entity_types=types,
            llm=LLMConfig(api_key="k", model="m"),
            embedding=EmbeddingConfig(model="e"),
        )
        async with DataEngine(config) as engine, engine._session_factory() as session:
            query = select(EntityType.type).where(
                EntityType.scope == "global", EntityType.is_active
            )
            return set(await session.scalars(query))

    assert await active(["part", "unit"]) == {"part", "unit"}
    assert await active(["part"]) == {"part"}
    assert await active() == {"part"}
    assert await active([]) == set()
    assert await active() == set()


async def test_two_engines_have_isolated_storage_lifecycles(tmp_path) -> None:
    """同一 task 内并存两个引擎，关闭一个不影响另一个。"""
    first = DataEngine(
        EngineConfig(
            storage_mode="normal",
            data_dir=str(tmp_path / "first"),
            llm=LLMConfig(api_key="k1", model="m1"),
            embedding=EmbeddingConfig(model="e1", schema_dimensions=16),
        ),
        health_check=False,
    )
    second = DataEngine(
        EngineConfig(
            storage_mode="lite",
            data_dir=str(tmp_path / "second"),
            llm=LLMConfig(api_key="k2", model="m2"),
            embedding=EmbeddingConfig(model="e2", schema_dimensions=16),
        ),
        health_check=False,
    )

    await first.start()
    await second.start()
    try:
        assert first.resources.relational.runtime is not second.resources.relational.runtime
        assert first.resources.vector is not second.resources.vector
        assert first._repositories is not second._repositories
        assert first._repositories.entities.vector_store is first.resources.vector
        assert second._repositories.entities.vector_store is second.resources.vector

        await first.aclose()
        await second.resources.relational.ping()
        await second.resources.vector.ping()
    finally:
        await first.aclose()
        await second.aclose()
