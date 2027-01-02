"""配置校验 + from_env 标准/扁平环境变量契约单测。"""

from __future__ import annotations

import pytest

from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EmbeddingConfig,
    EngineConfig,
    GuardConfig,
    ImageProcessingConfig,
    InfinityVectorConfig,
    LLMConfig,
    MilvusVectorConfig,
    OceanBaseConnectionConfig,
    OceanBaseVectorConfig,
    ParadeDBVectorConfig,
    PgVectorConfig,
    PostgresConnectionConfig,
    PostgresTLSConfig,
    QdrantVectorConfig,
    RelationalConfig,
    RerankConfig,
)
from aimlab.sag.exceptions import ConfigError, ValidationError


@pytest.mark.parametrize(
    ("provider", "port"),
    [("mysql", 3306), ("postgres", 5432), ("oceanbase", 2881), ("dm", 5236), ("opengauss", 5432)],
)
def test_relational_config_uses_provider_default_port(provider: str, port: int) -> None:
    assert RelationalConfig(provider=provider).port == port


# ── embedding → LLM 回退 ────────────────────────────────────────
@pytest.mark.parametrize(
    ("options", "schema", "request_dim"),
    [
        ({}, None, None),
        ({"schema_dimensions": 1024, "request_dimensions": 1024}, 1024, 1024),
        ({"schema_dimensions": 1024}, 1024, None),
        ({"request_dimensions": 1024}, None, 1024),
        ({"schema_dimensions": 512, "request_dimensions": 256}, 512, 256),
    ],
)
def test_embedding_dimensions_are_independent_and_roundtrip(options, schema, request_dim):
    config = EmbeddingConfig(model="model", **options)
    for value in (config, EmbeddingConfig.model_validate(config.model_dump())):
        assert value.schema_dimensions == schema
        assert value.request_dimensions == request_dim


def test_removed_embedding_dimensions_field_is_rejected():
    with pytest.raises(ValidationError):
        EmbeddingConfig(model="model", dimensions=1024)


def test_removed_embedding_dimensions_env_is_rejected(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "test")
    clean_env.setenv("LLM_MODEL", "llm")
    clean_env.setenv("EMBEDDING_MODEL", "embedding")
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("EMBEDDING_DIMENSIONS", "1024")
    with pytest.raises(ConfigError, match="EMBEDDING_SCHEMA_DIMENSIONS"):
        EngineConfig.from_env()


@pytest.mark.parametrize("request_dim", ["", "none", "null", "512"])
def test_from_env_split_embedding_dimensions(clean_env, request_dim):
    clean_env.setenv("OPENAI_API_KEY", "test")
    clean_env.setenv("LLM_MODEL", "llm")
    clean_env.setenv("EMBEDDING_MODEL", "embedding")
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("EMBEDDING_SCHEMA_DIMENSIONS", "768")
    clean_env.setenv("EMBEDDING_REQUEST_DIMENSIONS", request_dim)
    config = EngineConfig.from_env().embedding
    assert config.schema_dimensions == 768
    assert config.request_dimensions == (512 if request_dim == "512" else None)


def test_env_file_fixed_dimension_model_needs_no_legacy_dimension(clean_env, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=test\nLLM_MODEL=llm\nSTORAGE_MODE=normal\n"
        "EMBEDDING_MODEL=BAAI/bge-m3\nEMBEDDING_SCHEMA_DIMENSIONS=1024\n"
        "EMBEDDING_REQUEST_DIMENSIONS=\n"
    )
    embedding = EngineConfig.from_env(str(env_file)).embedding
    assert embedding.schema_dimensions == 1024
    assert embedding.request_dimensions is None


def test_storage_mode_is_required() -> None:
    with pytest.raises(ValidationError, match="storage_mode"):
        EngineConfig(
            llm=LLMConfig(api_key="k", model="m"),
            embedding=EmbeddingConfig(model="e"),
        )


@pytest.mark.parametrize("obsolete_field", ["mysql", "vector_provider", "es"])
def test_obsolete_engine_config_fields_fail_closed(obsolete_field: str) -> None:
    values = {
        "storage_mode": "normal",
        "llm": LLMConfig(api_key="k", model="m"),
        "embedding": EmbeddingConfig(model="e"),
        obsolete_field: object(),
    }
    with pytest.raises(ValidationError) as caught:
        EngineConfig.model_validate(values)
    assert any(error["loc"] == [obsolete_field] for error in caught.value.details["errors"])


def test_embedding_falls_back_to_llm_credentials() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="sk-abc", model="m", base_url="https://gw/v1"),
        embedding=EmbeddingConfig(model="e"),  # 未给 api_key/base_url
    )
    assert cfg.embedding.api_key == "sk-abc"
    assert cfg.embedding.base_url == "https://gw/v1"


def test_embedding_keeps_its_own_credentials_when_set() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="sk-llm", model="m", base_url="https://llm/v1"),
        embedding=EmbeddingConfig(model="e", api_key="sk-emb", base_url="https://emb/v1"),
    )
    assert cfg.embedding.api_key == "sk-emb"
    assert cfg.embedding.base_url == "https://emb/v1"


# ── provider 组合一致性校验 ─────────────────────────────────────
def test_pgvector_has_independent_postgres_connection() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(provider="mysql", user="u", password="p", database="d"),
        vector=PgVectorConfig(
            connection=PostgresConnectionConfig(
                host="vector-pg", user="v", password="p", database="vectors"
            )
        ),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert cfg.relational.provider == "mysql"
    assert isinstance(cfg.vector, PgVectorConfig)
    assert cfg.vector.connection.host == "vector-pg"


def test_oceanbase_vector_has_independent_connection() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(provider="postgres", user="u", password="p", database="d"),
        vector=OceanBaseVectorConfig(
            connection=OceanBaseConnectionConfig(
                host="vector-ob", user="v", password="p", database="vectors"
            )
        ),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert cfg.relational.provider == "postgres"
    assert isinstance(cfg.vector, OceanBaseVectorConfig)
    assert cfg.vector.connection.host == "vector-ob"


def test_es_requires_hosts() -> None:
    with pytest.raises(ConfigError, match="需要 hosts"):
        EngineConfig(
            storage_mode="normal",
            relational=RelationalConfig(provider="mysql", user="u", password="p", database="d"),
            vector=ElasticsearchVectorConfig(hosts=[]),
            llm=LLMConfig(api_key="k", model="m"),
            embedding=EmbeddingConfig(model="e"),
        )


def test_storage_credentials_are_not_exposed_by_repr() -> None:
    relational = RelationalConfig(
        provider="postgres",
        user="sag",
        password="relation-secret",
        database="sag",
    )
    vector = ElasticsearchVectorConfig(
        hosts=["https://search.test:9200"],
        username="sag",
        password="vector-secret",
        verify_certs=True,
    )

    assert "relation-secret" not in repr(relational)
    assert "vector-secret" not in repr(vector)


def test_model_credentials_are_not_exposed_by_repr() -> None:
    llm = LLMConfig(api_key="llm-secret", model="m")
    embedding = EmbeddingConfig(api_key="embedding-secret", model="e")
    rerank = RerankConfig(
        api_key="rerank-secret",
        model="r",
        base_url="https://rerank.test",
    )
    config = EngineConfig(
        storage_mode="normal",
        llm=llm,
        embedding=embedding,
        rerank=rerank,
    )

    rendered = repr(config)
    assert "llm-secret" not in repr(llm) and "llm-secret" not in rendered
    assert "embedding-secret" not in repr(embedding) and "embedding-secret" not in rendered
    assert "rerank-secret" not in repr(rerank) and "rerank-secret" not in rendered


def test_storage_connection_limits_are_bounded() -> None:
    with pytest.raises(ValidationError) as caught:
        RelationalConfig(pool_size=0)
    assert caught.value.details["errors"][0]["type"] == "greater_than_equal"
    with pytest.raises(ValidationError) as caught:
        RelationalConfig(max_overflow=201)
    assert caught.value.details["errors"][0]["type"] == "less_than_equal"
    with pytest.raises(ValidationError) as caught:
        ElasticsearchVectorConfig(max_connections=0)
    assert caught.value.details["errors"][0]["type"] == "greater_than_equal"
    with pytest.raises(ValidationError) as caught:
        ElasticsearchVectorConfig(max_retries=-1)
    assert caught.value.details["errors"][0]["type"] == "greater_than_equal"


def test_postgres_tls_contract_is_compatible_and_sqlite_rejects_tls() -> None:
    tls = PostgresTLSConfig(mode="verify-full", ca_file="/run/secrets/postgres-ca.pem")
    relational = RelationalConfig(
        provider="postgres",
        user="sag",
        password="secret",
        database="sag",
        tls=tls,
    )

    assert relational.tls == tls
    with pytest.raises(ValidationError) as caught:
        RelationalConfig(provider="sqlite", tls=tls)
    assert caught.value.details["errors"][0]["type"] == "value_error"


@pytest.mark.parametrize(("provider", "port"), [("dm", 5236), ("opengauss", 5432)])
def test_server_with_lancedb(clean_env, provider, port):
    for key, value in {
        "STORAGE_MODE": "normal",
        "OPENAI_API_KEY": "local",
        "LLM_MODEL": "local",
        "EMBEDDING_MODEL": "local",
        "SAG_RELATIONAL_PROVIDER": provider,
        "SAG_RELATIONAL_DATABASE": "kb",
        "SAG_VECTOR_PROVIDER": "lancedb",
    }.items():
        clean_env.setenv(key, value)
    config = EngineConfig.from_env()
    assert (config.relational.provider, config.relational.database) == (provider, "kb")
    assert config.relational.port == port and config.vector.provider == "lancedb"
    clean_env.setenv("SAG_RELATIONAL_TLS_MODE", "verify-full")
    clean_env.setenv("SAG_RELATIONAL_TLS_CA_FILE", "test.pem")
    if provider == "dm":
        with pytest.raises(ValidationError):
            EngineConfig.from_env()
    else:
        assert EngineConfig.from_env().relational.tls.ca_file == "test.pem"


def test_mysql_and_oceanbase_tls_are_independent(clean_env) -> None:
    for key, value in {
        "STORAGE_MODE": "normal",
        "OPENAI_API_KEY": "k",
        "LLM_MODEL": "m",
        "EMBEDDING_MODEL": "e",
        "RELATIONAL_PROVIDER": "mysql",
        "DB_TLS_MODE": "require",
        "VECTOR_PROVIDER": "oceanbase",
        "OCEANBASE_VECTOR_HOST": "ob",
        "OCEANBASE_VECTOR_DATABASE": "vectors",
        "OCEANBASE_VECTOR_USER": "u",
        "OCEANBASE_VECTOR_PASSWORD": "p",
        "SAG_VECTOR_OB_TLS_CA_FILE": "ca.pem",
    }.items():
        clean_env.setenv(key, value)
    config = EngineConfig.from_env()
    assert config.relational.tls.mode == "require"
    assert config.vector.connection.tls.mode == "verify-full"
    assert config.vector.connection.tls.ca_file == "ca.pem"
    assert config.vector.index_type == "hnsw"
    clean_env.setenv("SAG_VECTOR_OB_INDEX_TYPE", "exact")
    assert EngineConfig.from_env().vector.index_type == "exact"
    clean_env.setenv("SAG_VECTOR_OB_TLS_CLIENT_CERT_FILE", "client.pem")
    with pytest.raises(ValidationError):
        EngineConfig.from_env()


def test_coherent_combos_construct() -> None:
    # PostgreSQL + pgvector 物理单库：配置目标相同，但两边配置对象独立。
    pg_single = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(
            provider="postgres", host="pg", user="u", password="p", database="d"
        ),
        vector=PgVectorConfig(
            connection=PostgresConnectionConfig(host="pg", user="u", password="p", database="d")
        ),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert pg_single.relational.host == pg_single.vector.connection.host
    assert pg_single.relational is not pg_single.vector.connection

    # OceanBase 物理单库。
    ob_single = EngineConfig(
        storage_mode="normal",
        relational=RelationalConfig(
            provider="oceanbase", host="ob", user="u", password="p", database="d"
        ),
        vector=OceanBaseVectorConfig(
            connection=OceanBaseConnectionConfig(host="ob", user="u", password="p", database="d")
        ),
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert ob_single.relational.host == ob_single.vector.connection.host
    assert ob_single.relational is not ob_single.vector.connection
    # 零基础设施默认(sqlite + lancedb)
    EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )


# ── from_env 标准/扁平命名 ──────────────────────────────────────
@pytest.fixture
def clean_env(monkeypatch):
    for k in list(__import__("os").environ):
        if k.split("_")[0] in {
            "OPENAI",
            "LLM",
            "EMBEDDING",
            "VECTOR",
            "VLM",
            "RELATIONAL",
            "DB",
            "ES",
            "RERANK",
            "DATA",
            "LANGUAGE",
            "LOG",
            "STORAGE",
            "PGVECTOR",
            "PARADEDB",
            "MILVUS",
            "QDRANT",
            "INFINITY",
            "OCEANBASE",
            "LANCEDB",
            "SAG",
            "GUARD",
            "IMAGE",
        }:
            monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_from_env_zero_infra_minimal(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "sk-xyz")
    clean_env.setenv("LLM_MODEL", "qwen3.6-flash")
    clean_env.setenv("EMBEDDING_MODEL", "bge-large-en-v1.5")
    cfg = EngineConfig.from_env()
    assert cfg.llm.api_key == "sk-xyz"
    assert cfg.llm.model == "qwen3.6-flash"
    assert cfg.embedding.model == "bge-large-en-v1.5"
    assert cfg.embedding.api_key == "sk-xyz"  # 回退 OPENAI_API_KEY
    assert cfg.vector is not None
    assert cfg.vector.provider == "lancedb"
    assert cfg.relational.provider == "sqlite"


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("milvus", MilvusVectorConfig),
        ("qdrant", QdrantVectorConfig),
        ("infinity", InfinityVectorConfig),
    ],
)
def test_explicit_remote_vector_config_is_independent_of_sql_and_other_providers(
    clean_env, provider, model
):
    for key, value in {
        "STORAGE_MODE": "normal",
        "OPENAI_API_KEY": "unused",
        "LLM_MODEL": "local",
        "EMBEDDING_MODEL": "local",
        "VECTOR_PROVIDER": provider,
        "SAG_VECTOR_ES_PASSWORD": "unused",
    }.items():
        clean_env.setenv(key, value)
    with pytest.raises(ConfigError, match=f"{provider.upper()}_URL"):
        EngineConfig.from_env()
    prefix = provider.upper()
    clean_env.setenv(f"{prefix}_URL", "http://127.0.0.1:10000")
    vector = EngineConfig.from_env().vector
    assert vector == model(url="http://127.0.0.1:10000")
    assert (vector.api_key, vector.timeout, vector.collection_prefix) == (None, 30.0, "aim")
    assert "api_key" not in repr(vector)
    clean_env.setenv(f"SAG_VECTOR_{prefix}_URL", "HTTPS://TEST.EXAMPLE:11000/")
    clean_env.setenv(f"{prefix}_NAMESPACE", "old_store")
    clean_env.setenv(f"{prefix}_API_KEY", "old-token")
    assert EngineConfig.from_env().vector == model(url="https://test.example:11000")
    clean_env.setenv(f"{prefix}_URL", "https://test.example:11000")
    clean_env.setenv(f"{prefix}_NAMESPACE", "aim_v1")
    clean_env.delenv(f"{prefix}_API_KEY")
    clean_env.setenv(f"SAG_VECTOR_{prefix}_TIMEOUT", "12.5")
    clean_env.setenv(f"SAG_VECTOR_{prefix}_INDEX_LANGUAGE", "zh")
    if provider != "infinity":
        clean_env.setenv(f"SAG_VECTOR_{prefix}_API_KEY", "test-token")
    cfg = EngineConfig.from_env()
    assert cfg.relational.provider == "sqlite"
    assert isinstance(cfg.vector, model)
    assert cfg.vector.url == "https://test.example:11000"
    assert cfg.vector.namespace == "aim_v1" and cfg.vector.timeout == 12.5
    if provider == "qdrant":
        assert not hasattr(cfg.vector, "index_language")
    else:
        assert cfg.vector.index_language == "zh"
    assert cfg.vector.api_key == (None if provider == "infinity" else "test-token")
    assert "test-token" not in repr(cfg) and "test-token" not in str(cfg.vector)
    assert EngineConfig.model_validate(cfg.model_dump()) == cfg


@pytest.mark.parametrize(
    "options",
    [
        {"url": "https://user:test-token@server"},
        {"url": "https://server/data"},
        {"url": "https://server?x=test-token"},
        {"url": "http://server:99999"},
        {"url": "http://server", "api_key": "test-token"},
        {"api_key": "test-token\ninvalid"},
        {"namespace": "aim/*"},
        {"namespace": "a" * 41},
        {"generation": "other"},
        {"timeout": 0},
    ],
)
def test_remote_vector_boundaries_omit_user_inputs(options):
    with pytest.raises(ValidationError) as error:
        QdrantVectorConfig(**({"url": "https://server"} | options))
    assert "test-token" not in str(error.value.to_dict())
    assert "test-token" not in repr(error.value)


def test_remote_key_and_tls_contract(clean_env):
    assert (
        MilvusVectorConfig(url="http://[::1]:19530", api_key="test-token").api_key == "test-token"
    )
    with pytest.raises(ValidationError):
        InfinityVectorConfig(url="https://server", api_key="test-token")
    for key, value in {
        "STORAGE_MODE": "normal",
        "OPENAI_API_KEY": "unused",
        "LLM_MODEL": "local",
        "EMBEDDING_MODEL": "local",
        "VECTOR_PROVIDER": "paradedb",
        "PARADEDB_HOST": "test.example",
        "PARADEDB_DATABASE": "vectors",
        "PARADEDB_USER": "test",
        "PARADEDB_PASSWORD": "test-only",
        "SAG_VECTOR_PARADEDB_TLS_MODE": "verify-full",
        "PARADEDB_INDEX_LANGUAGE": "zh",
    }.items():
        clean_env.setenv(key, value)
    cfg = EngineConfig.from_env()
    assert isinstance(cfg.vector, ParadeDBVectorConfig)
    assert cfg.vector.index_language == "zh"
    assert cfg.vector.connection.tls == PostgresTLSConfig(mode="verify-full")
    assert "test-only" not in repr(cfg)


def test_image_processing_defaults_do_not_enable_vlm() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
        image_processing=ImageProcessingConfig(max_concurrency=8),
    )
    assert cfg.vlm is None
    assert cfg.image_processing.max_concurrency == 8


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_concurrency", 0),
        ("max_concurrency", 33),
        ("min_short_edge", 0),
    ],
)
def test_image_processing_rejects_out_of_range_values(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        ImageProcessingConfig(**{field: value})  # type: ignore[arg-type]


def test_from_env_reads_image_processing_tuning(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "k")
    clean_env.setenv("LLM_MODEL", "m")
    clean_env.setenv("EMBEDDING_MODEL", "e")
    clean_env.setenv("IMAGE_MAX_CONCURRENCY", "7")
    clean_env.setenv("IMAGE_MIN_SHORT_EDGE", "40")

    cfg = EngineConfig.from_env()

    assert cfg.image_processing == ImageProcessingConfig(
        max_concurrency=7,
        min_short_edge=40,
    )


def test_from_env_vlm_configuration_enables_multimodal_resource(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "k")
    clean_env.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    clean_env.setenv("LLM_MODEL", "same-multimodal-model")
    clean_env.setenv("VLM_MODEL", "same-multimodal-model")
    clean_env.setenv("EMBEDDING_MODEL", "e")

    cfg = EngineConfig.from_env()

    assert cfg.vlm is not None
    assert cfg.vlm.model == "same-multimodal-model"
    assert cfg.vlm.api_key == "k"
    assert cfg.vlm.base_url == "https://gateway.example/v1"


def test_from_env_reads_structured_output_mode(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "sk-xyz")
    clean_env.setenv("LLM_MODEL", "qwen")
    clean_env.setenv("LLM_STRUCTURED_OUTPUT_MODE", "json_object")
    clean_env.setenv("EMBEDDING_MODEL", "embedding")

    cfg = EngineConfig.from_env()

    assert cfg.llm.structured_output_mode == "json_object"


def test_llm_config_rejects_unknown_structured_output_mode() -> None:
    with pytest.raises(ValueError, match="structured_output_mode"):
        LLMConfig(api_key="key", model="model", structured_output_mode="automatic")


def test_from_env_standard_openai_base_url(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "sk-1")
    clean_env.setenv("OPENAI_BASE_URL", "https://gw/v1")
    clean_env.setenv("LLM_MODEL", "m")
    clean_env.setenv("EMBEDDING_MODEL", "e")
    cfg = EngineConfig.from_env()
    assert cfg.llm.base_url == "https://gw/v1"
    assert cfg.embedding.base_url == "https://gw/v1"  # 回退


def test_from_env_production_mysql_es(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "lite")
    clean_env.setenv("OPENAI_API_KEY", "sk-1")
    clean_env.setenv("LLM_MODEL", "m")
    clean_env.setenv("EMBEDDING_MODEL", "e")
    clean_env.setenv("RELATIONAL_PROVIDER", "mysql")
    clean_env.setenv("DB_HOST", "db.local")
    clean_env.setenv("DB_USER", "sag2")
    clean_env.setenv("DB_PASSWORD", "pw")
    clean_env.setenv("DB_NAME", "sag2")
    clean_env.setenv("DB_POOL_SIZE", "2")
    clean_env.setenv("DB_MAX_OVERFLOW", "0")
    clean_env.setenv("VECTOR_PROVIDER", "es")
    clean_env.setenv("ES_HOSTS", "http://es1:9200,http://es2:9200")
    clean_env.setenv("ES_MAX_RETRIES", "0")
    cfg = EngineConfig.from_env()
    assert cfg.relational.provider == "mysql"
    assert cfg.relational.host == "db.local"
    assert cfg.relational.pool_size == 2
    assert cfg.relational.max_overflow == 0
    assert isinstance(cfg.vector, ElasticsearchVectorConfig)
    assert cfg.vector.hosts == ["http://es1:9200", "http://es2:9200"]
    assert cfg.vector.max_retries == 0


def test_from_env_mysql_with_independent_pgvector(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "sk-1")
    clean_env.setenv("LLM_MODEL", "m")
    clean_env.setenv("EMBEDDING_MODEL", "e")
    clean_env.setenv("RELATIONAL_PROVIDER", "mysql")
    clean_env.setenv("DB_HOST", "mysql.local")
    clean_env.setenv("VECTOR_PROVIDER", "pgvector")
    clean_env.setenv("PGVECTOR_HOST", "pg.local")
    clean_env.setenv("PGVECTOR_USER", "vector")
    clean_env.setenv("PGVECTOR_PASSWORD", "pw")
    clean_env.setenv("PGVECTOR_DATABASE", "vectors")

    cfg = EngineConfig.from_env()

    assert cfg.relational.provider == "mysql"
    assert isinstance(cfg.vector, PgVectorConfig)
    assert cfg.vector.connection.host == "pg.local"


def test_from_env_supports_namespaced_physical_single_pg(clean_env) -> None:
    clean_env.setenv("SAG_STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "k")
    clean_env.setenv("LLM_MODEL", "m")
    clean_env.setenv("EMBEDDING_MODEL", "e")
    clean_env.setenv("SAG_RELATIONAL_PROVIDER", "postgres")
    clean_env.setenv("SAG_RELATIONAL_HOST", "pg")
    clean_env.setenv("SAG_RELATIONAL_USER", "u")
    clean_env.setenv("SAG_RELATIONAL_PASSWORD", "p")
    clean_env.setenv("SAG_RELATIONAL_DATABASE", "sag")
    clean_env.setenv("SAG_RELATIONAL_CONNECT_TIMEOUT", "7.5")
    clean_env.setenv("SAG_RELATIONAL_COMMAND_TIMEOUT", "9.5")
    clean_env.setenv("SAG_RELATIONAL_POOL_TIMEOUT", "12.5")
    clean_env.setenv("SAG_VECTOR_PROVIDER", "pgvector")
    clean_env.setenv("SAG_VECTOR_PG_HOST", "pg")
    clean_env.setenv("SAG_VECTOR_PG_USER", "u")
    clean_env.setenv("SAG_VECTOR_PG_PASSWORD", "p")
    clean_env.setenv("SAG_VECTOR_PG_DATABASE", "sag")

    cfg = EngineConfig.from_env()

    assert cfg.relational is not None
    assert isinstance(cfg.vector, PgVectorConfig)
    assert cfg.relational.host == cfg.vector.connection.host
    assert cfg.relational.database == cfg.vector.connection.database
    assert cfg.relational.connect_timeout == 7.5
    assert cfg.relational.command_timeout == 9.5
    assert cfg.relational.pool_timeout == 12.5
    assert cfg.relational is not cfg.vector.connection


def test_from_env_missing_required_raises(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "sk-1")  # 缺 LLM_MODEL / EMBEDDING_MODEL
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        EngineConfig.from_env()


def test_from_env_requires_storage_mode(clean_env) -> None:
    clean_env.setenv("OPENAI_API_KEY", "sk-1")
    clean_env.setenv("LLM_MODEL", "m")
    clean_env.setenv("EMBEDDING_MODEL", "e")
    with pytest.raises(ConfigError, match="STORAGE_MODE"):
        EngineConfig.from_env()


def test_legacy_storage_mode_names_are_rejected() -> None:
    for legacy in ("local", "saas"):
        with pytest.raises(ValidationError, match="storage_mode"):
            EngineConfig(
                storage_mode=legacy,  # type: ignore[arg-type]
                llm=LLMConfig(api_key="k", model="m"),
                embedding=EmbeddingConfig(model="e"),
            )


def test_from_env_reads_env_file(clean_env, tmp_path) -> None:
    p = tmp_path / ".env"
    p.write_text(
        '# comment\nSTORAGE_MODE=normal\nOPENAI_API_KEY="sk-file"\nLLM_MODEL=m\nEMBEDDING_MODEL=e\n',
        encoding="utf-8",
    )
    cfg = EngineConfig.from_env(env_file=str(p))
    assert cfg.llm.api_key == "sk-file"


def test_from_env_os_environ_overrides_file(clean_env, tmp_path) -> None:
    p = tmp_path / ".env"
    p.write_text(
        "STORAGE_MODE=normal\nOPENAI_API_KEY=sk-file\nLLM_MODEL=m\nEMBEDDING_MODEL=e\n",
        encoding="utf-8",
    )
    clean_env.setenv("OPENAI_API_KEY", "sk-os")
    cfg = EngineConfig.from_env(env_file=str(p))
    assert cfg.llm.api_key == "sk-os"


def test_guard_is_disabled_by_default() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )

    assert cfg.guard is None


def test_guard_config_enables_toolgood_by_explicit_construction() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
        guard=GuardConfig(),
    )

    assert cfg.guard is not None
    assert cfg.guard.enabled is True
    assert cfg.guard.provider == "toolgood"


def test_from_env_never_builds_guard(clean_env) -> None:
    """guard 只能显式注入:环境变量不参与,避免跨实例污染。"""

    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "k")
    clean_env.setenv("LLM_MODEL", "m")
    clean_env.setenv("EMBEDDING_MODEL", "e")
    clean_env.setenv("SAG_GUARD_PROVIDER", "toolgood")
    clean_env.setenv("GUARD_PROVIDER", "toolgood")
    clean_env.setenv("GUARD_WORDS_FILE", "words.txt")

    assert EngineConfig.from_env().guard is None


# ── structured_output 模式开关 ─────────────────────────────────
def test_llm_config_structured_output_mode_defaults_to_json_schema() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="k", model="m"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert cfg.llm.structured_output_mode == "json_schema"


def test_llm_config_structured_output_mode_valid_value() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="k", model="m", structured_output_mode="prompt_only"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert cfg.llm.structured_output_mode == "prompt_only"


def test_llm_config_structured_output_mode_normalizes_case() -> None:
    cfg = EngineConfig(
        storage_mode="normal",
        llm=LLMConfig(api_key="k", model="m", structured_output_mode="JSON_OBJECT"),
        embedding=EmbeddingConfig(model="e"),
    )
    assert cfg.llm.structured_output_mode == "json_object"


def test_llm_config_structured_output_mode_invalid_raises() -> None:
    with pytest.raises(ValidationError, match="structured_output_mode"):
        LLMConfig(api_key="k", model="m", structured_output_mode="bogus_mode")


def test_from_env_reads_llm_structured_output_mode(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "sk-1")
    clean_env.setenv("LLM_MODEL", "m")
    clean_env.setenv("EMBEDDING_MODEL", "e")
    clean_env.setenv("LLM_STRUCTURED_OUTPUT_MODE", "json_object")
    assert EngineConfig.from_env().llm.structured_output_mode == "json_object"


def test_from_env_structured_output_mode_defaults_to_json_schema(clean_env) -> None:
    clean_env.setenv("STORAGE_MODE", "normal")
    clean_env.setenv("OPENAI_API_KEY", "sk-1")
    clean_env.setenv("LLM_MODEL", "m")
    clean_env.setenv("EMBEDDING_MODEL", "e")
    assert EngineConfig.from_env().llm.structured_output_mode == "json_schema"


async def test_factory_uses_explicit_structured_output_mode() -> None:
    from aimlab.sag.core.ai.factory import create_llm_client

    client = await create_llm_client(
        model_config={
            "api_key": "sk-test",
            "model": "test-model",
            "structured_output_mode": "prompt_only",
        }
    )
    assert client.config.structured_output_mode == "prompt_only"
    await client.close()
