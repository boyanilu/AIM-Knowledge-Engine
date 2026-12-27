"""Storage isolation architecture guards."""

import re
from pathlib import Path

PACKAGE_ROOT = Path(__file__).parents[2] / "src" / "aimlab" / "sag"


def test_business_modules_do_not_import_global_storage_getters() -> None:
    forbidden = (
        "get_resources",
        "get_engine",
        "get_session_factory",
        "get_es_client",
        "get_vector_client",
    )
    offenders: list[str] = []
    for path in (PACKAGE_ROOT / "modules").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for name in forbidden:
            if name in text:
                offenders.append(f"{path.relative_to(PACKAGE_ROOT)}: {name}")
    assert offenders == []


def test_vector_repositories_are_provider_neutral() -> None:
    forbidden = (
        "elasticsearch",
        "elasticsearch_dsl",
        "AsyncElasticsearch",
        '"hits"',
        ".raw(",
        ".client",
    )
    offenders: list[str] = []
    repository_dir = PACKAGE_ROOT / "core" / "storage" / "repositories"
    for path in repository_dir.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for marker in forbidden:
            if marker in text:
                offenders.append(f"{path.relative_to(PACKAGE_ROOT)}: {marker}")
        for marker in ("_source", "_score"):
            if re.search(rf"(?<![A-Za-z0-9]){marker}(?![A-Za-z0-9])", text):
                offenders.append(f"{path.relative_to(PACKAGE_ROOT)}: {marker}")
    assert offenders == []


def test_removed_storage_compatibility_modules_stay_removed() -> None:
    storage_dir = PACKAGE_ROOT / "core" / "storage"
    assert not (storage_dir / "client.py").exists()
    assert not (storage_dir / "query.py").exists()


def test_sql_vector_backends_do_not_import_relational_global_engine() -> None:
    for filename in ("pgvector_store.py", "oceanbase_store.py"):
        text = (PACKAGE_ROOT / "core" / "storage" / filename).read_text(encoding="utf-8")
        assert "aimlab.sag.db.base" not in text
        assert "get_engine" not in text


def test_storage_environment_is_not_used_as_runtime_factory_input() -> None:
    text = (PACKAGE_ROOT / "_bootstrap.py").read_text(encoding="utf-8")
    for name in (
        "DB_PROVIDER",
        "MYSQL_HOST",
        "VECTOR_PROVIDER",
        "ES_HOSTS",
        "VECTOR_DB_HOST",
    ):
        assert f'"{name}"' not in text
