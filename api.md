# aimlab-sag API Reference

> Distribution `aimlab-sag` · import `aimlab.sag` · Python ≥ 3.11 · MIT

This is the complete API reference for `aimlab-sag`. For getting started, configuration
overview, and per-backend deployment, see
[`packages/sag/README.md`](README.md); runnable end-to-end scripts live in
[`packages/sag/examples/`](examples/).

## Table of contents

1. [Overview](#1-overview)
2. [Quick start](#2-quick-start)
3. [DataEngine method reference](#3-dataengine-method-reference)
4. [Configuration (`aimlab.sag.config`)](#4-configuration-aimlabsagconfig)
5. [Storage composition (`aimlab.sag.storage`)](#5-storage-composition-aimlabsagstorage)
6. [Five-stage options (`aimlab.sag.pipeline.options`)](#6-five-stage-options-aimlabsagpipelineoptions)
7. [Contracts and return objects (`aimlab.sag.pipeline.contracts`)](#7-contracts-and-return-objects-aimlabsagpipelinecontracts)
8. [Exception hierarchy (`aimlab.sag.exceptions`)](#8-exception-hierarchy-aimlabsagexceptions)
9. [External component mode (`aimlab.sag.pipeline.ports`)](#9-external-component-mode-aimlabsagpipelineports)
10. [Full examples](#10-full-examples)

---

## 1. Overview

### Top-level exports

```python
from aimlab.sag import (
    DataEngine,
    EngineCapabilities,
    EngineConfig,
    EngineHealth,
    MaintenancePolicy,
    SagError,
    SchemaStatus,
    __version__,
)
```

| Symbol | Description |
| --- | --- |
| `DataEngine` | The single engine entry point (async context manager) |
| `EngineConfig` | Injected top-level configuration |
| `SagError` | Base class for every engine exception; catch this at the boundary |
| `__version__` | Package version |
| `EngineCapabilities` / `EngineHealth` / `SchemaStatus` | Machine-readable production capability and readiness contracts |
| `MaintenancePolicy` / `MaintenanceResult` | Bounded maintenance input/output |
| Observer types | Low-cardinality operation/search events; telemetry failures never change business results |

Import details on demand from submodules (keeping the top level slim):

| Module | Contents |
| --- | --- |
| `aimlab.sag.config` | All configuration sub-models (`LLMConfig` / `EmbeddingConfig` / storage configs, …) |
| `aimlab.sag.operations` | Durable process/delete requests, operation identity, status, checkpoints, and results |
| `aimlab.sag.queries` | Stable paged-search request/result contracts |
| `aimlab.sag.records` | Portable source/chunk/evidence/outline/graph read contracts |
| `aimlab.sag.maintenance` | Bounded cleanup and retention contracts |
| `aimlab.sag.status` | Capabilities, schema status, and health contracts |
| `aimlab.sag.observability` | Engine operation/search observer events |
| `aimlab.sag.pipeline` | Options, contracts, and stages for the explicit five-stage pipeline (`SearchRequest` / `ChunkSetRef` / `EventSetRef` / `ExtractionOptions`, …) |
| `aimlab.sag.guard` | Content-guard protocol, normalized verdicts, policy, configuration, and provider registry |
| `aimlab.sag.storage` | Storage composition entry points (`build_storage` / `StorageResources`) and vector adapter types |
| `aimlab.sag.exceptions` | Exception hierarchy (all derived from `SagError`) |

### The five-stage pipeline

The engine exposes five independent, explicit stages. Every stage input/output is a typed,
JSON-serializable contract object and does **not** depend on internal "last run" engine state:

```
parse(source) → ParsedSource
chunk(parsed) → ChunkSet
index(chunks, descriptor) → ChunkSetRef
extract(target) → EventSetRef          # target: ChunkSetRef | PersistedChunkSelector
load_events(event_ref) → EventDetail[]
search(request) → SearchResult
```

`ingest()` is a Parse → Chunk → Index convenience wrapper. Direct search uses
`search(SearchRequest(...))`; durable pagination uses `search_page(SearchPageRequest(...))`.

Production mutations use a separate durable lifecycle:

```text
process_source / delete_source / delete_data_source
    → fence + lease + checkpoint + generation visibility
    → OperationResult + get_operation_status
```

### Contract versions

Every contract object carries a `contract_version` field:

- `ContractModel` — version `"1.0"` (parse / chunk / index / extract stages)
- `SearchContractModel` — version `"2.0"` (search stage, the breaking contract introduced in phase five)

---

## 2. Quick start

Zero-infrastructure (SQLite + LanceDB, no services to run):

```python
import asyncio
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import LLMConfig, EmbeddingConfig
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope


async def main():
    config = EngineConfig(
        storage_mode="normal",  # required: normal | lite
        llm=LLMConfig(api_key="sk-...", base_url="https://your-gateway/v1", model="qwen3.6-flash"),
        embedding=EmbeddingConfig(model="bge-large-en-v1.5"),
    )
    async with DataEngine(config) as engine:  # start() creates local tables on first run
        chunk_ref = await engine.ingest("your_document.md")
        event_ref = await engine.extract(chunk_ref)
        result = await engine.search(
            SearchRequest(
                query="Who founded Acme?",
                scope=SearchScope(data_source_ids=(event_ref.data_source_id,)),
                options=SearchOptions(strategy="full_expand", top_k=5, return_type="event"),
            )
        )
        for event in result.events:
            print(event.content[:200])


asyncio.run(main())
```

You can also build the config from environment variables (see
[`EngineConfig.from_env`](#engineconfig)).

---

## 3. DataEngine method reference

`DataEngine` is the single entry point. **Always use it as an async context manager**:
`async with DataEngine(config) as engine` runs `start()` on enter and `aclose()` on exit.

```python
class DataEngine:
    def __init__(
        self,
        config: EngineConfig,
        data_source_id: str | None = None,
        *,
        health_check: bool = True,
        _components: PipelineComponents | None = None,
    ) -> None
```

| Parameter | Description |
| --- | --- |
| `config` | Injected top-level configuration (required) |
| `data_source_id` | A pre-bound data source ID; if omitted, `ingest()` lazily creates and binds one on first use |
| `health_check` | Ping relational/vector connectivity on `start()` (default `True`) |
| `_components` | Internal parameter; use `from_components()` for external component mode |

> One `DataEngine` instance == one data source. Multiple instances can coexist in one
> process, each owning its own relational/vector resources; closing one does not affect the
> others.

### 3.1 Lifecycle

#### `async start() -> None`

Starts the engine: bridges config to the core, warms up prompts, lazily builds storage
resources and stage adapters, and auto-initializes the local (SQLite + LanceDB) schema.
Idempotent — repeated calls return immediately.

#### `async aclose() -> None`

Releases this instance's relational pool and vector client. Called automatically on exit
from `async with`.

#### `async init_schema() -> None`

**Must be called once before `start()` for production backends**
(MySQL/PostgreSQL/OceanBase + ES/pgvector/OceanBase Vector); the local SQLite schema is
created automatically by `start()`. It only creates completely missing tables and never
alters or migrates an existing table.

For a new server database, set `EmbeddingConfig.schema_dimensions` or
`EMBEDDING_SCHEMA_DIMENSIONS` to the model's output width before creating the vector tables.
pgvector uses cosine HNSW indexes up to 2,000 dimensions. Wider vectors retain full
precision and use exact search. See the [production example](examples/02_production_backends.py).

```python
engine = DataEngine(config)
await engine.init_schema()  # production backends: call once before start()
async with engine:
    ...
```

#### Properties

| Property | Type | Description |
| --- | --- | --- |
| `resources` | `ResourceContainer` | This instance's backend-adapter container (see [§5.2](#52-resourcecontainer)) |
| `data_source_id` | `str \| None` | The bound data source ID, `None` until bound |
| `storage_mode` | `str` | This instance's `normal` / `lite` schema contract |

### 3.2 The five-stage methods

#### `async parse(source: SourceInput, options: ParseOptions | None = None, *, observer=None, cancellation=None) -> ParsedSource`

Reads and normalizes a source **without writing any storage**. `source` is any variant of
the `SourceInput` union: `TextSource` / `FileSource` / `ArticleSource` /
`ConversationSource` / `RecordingSource` / `ExternalSource` (see
[Contracts and return objects](#7-contracts-and-return-objects-aimlabsagpipelinecontracts)).

`FileSource` supports Markdown, HTML, and plain text in the core install. Install
`aimlab-sag[tables]` to automatically convert `.csv` and `.xlsx` files with MarkItDown. The
normalized `ParsedDocument` records `original_format`, `normalized_format`, `converter`, and
`converter_version`; an explicit non-built-in `ParseOptions.converter` still resolves through
the injected `SourceReaderRegistry`. Conversion runs without storage and does not require
`engine.start()`.

#### `async chunk(parsed: ParsedSource, options: ChunkOptions | None = None, *, observer=None, cancellation=None) -> ChunkSet`

Deterministically chunks an explicit `ParsedSource` in memory, no storage I/O.

In `standard`/`overlap`, Markdown tables become `TABLE` blocks, one reusable header Section and
one Section per complete row. The assembler keeps tables separate from prose and other tables,
repeats the header after token-based splitting, and marks an unsplittable over-limit row with
`metadata["oversized_row"]`. `overlap` never crosses a table boundary. `heading_strict` retains
its heading-only behavior and does not split a heading block around tables.

```python
from aimlab.sag.pipeline import ChunkOptions, TextSource, SourceDescriptor, SourceType

parsed = await engine.parse(
    TextSource(text="...", descriptor=SourceDescriptor(source_type=SourceType.TEXT))
)
chunks = await engine.chunk(parsed, ChunkOptions(strategy="heading_strict", max_tokens=800))
print(chunks.chunk_count)  # 0 chunks, 0 writes
```

#### `async chunk_text(text: str, descriptor: SourceDescriptor, options: ChunkOptions | None = None) -> ChunkSet`

Parse + Chunk convenience for text you already have in memory.

#### `async index(chunks: ChunkSet, descriptor: SourceDescriptor, options: IndexOptions | None = None, *, observer=None, cancellation=None) -> ChunkSetRef`

Persists source/chunk relations, then independently upserts chunk vectors. Requires
`start()`.

#### `async extract(target: ChunkSetRef | PersistedChunkSelector, options: ExtractionOptions | None = None, *, observer=None, cancellation=None) -> EventSetRef`

Runs LLM extraction over an **explicit** persisted reference → events + entities. There is no
implicit "last ingest" state. `target` can be the return value of `ingest()` or a
`PersistedChunkSelector` (select persisted chunks by `source_ids` / `chunk_ids`). On failure
raises `ExtractionBatchFailure` (see [Exceptions](#8-exception-hierarchy-aimlabsagexceptions)).

#### `async load_events(event_ref: EventSetRef) -> tuple[EventDetail, ...]`

Reloads an `EventSetRef` as portable `EventDetail` DTOs (no ORM state exposed). Useful for
serializing events to disk and reading them back across processes.

### 3.3 Convenience methods

#### `async ingest(source: str | Path | SourceInput, *, descriptor=None, parse_options=None, chunk_options=None, index_options=None, max_tokens=None, chunk_mode=None, background=None) -> ChunkSetRef`

Parse → Chunk → Index convenience wrapper. Returns a `ChunkSetRef` and **does not store the
result on the instance**.

| Parameter | Description |
| --- | --- |
| `source` | File path string / `Path` / `SourceInput` object |
| `descriptor` | Source descriptor; if `data_source_id` is missing, one is created and bound |
| `parse_options` | Parse options |
| `chunk_options` | Chunking options |
| `index_options` | Index options |
| `max_tokens` | Convenience setter for chunking `max_tokens` |
| `chunk_mode` | Convenience setter for chunking `strategy` |
| `background` | Background context, stored in the source's `metadata["background"]` |

```python
chunk_ref = await engine.ingest(
    "docs/report.md",
    chunk_options=ChunkOptions(strategy="heading_strict", max_tokens=800),
    background="Keep monetary values in original currency.",
)
print(chunk_ref.chunk_count, chunk_ref.data_source_id, chunk_ref.source_id)
```

### 3.4 Search methods

#### `async search(request: SearchRequest, *, observer=None, cancellation=None) -> SearchResult`

Read-only search; the scope must be explicit and non-empty. `SearchRequest` is composed of
`query` + `scope` + `options` (see
[SearchRequest / SearchScope / SearchHit / SearchResult](#searchrequest--searchscope--searchhit--searchresult)).

```python
result = await engine.search(
    SearchRequest(
        query="Who led Acme's seed round?",
        scope=SearchScope(
            data_source_ids=(event_ref.data_source_id,),
            source_ids=(event_ref.source_id,),  # optional
        ),
        options=SearchOptions(strategy="full_expand", top_k=5, return_type="event"),
    )
)
```

`SearchOptions.strategy` is required; see
[BuiltinSearchStrategy](#builtinsearchstrategy--searchoptions) for the built-in profiles. An
unsupported strategy or a missing capability (e.g. `pruned_expand_*` needs a real BM25
backend) fails explicitly unless a valid `fallback_strategy` is declared.

### 3.5 Durable production lifecycle

Production workers must use the durable APIs below instead of treating the five stage methods as
a distributed transaction:

| Method | Public contract | Guarantee |
| --- | --- | --- |
| `process_source(request)` | `aimlab.sag.operations.ProcessSourceRequest` | Fenced operation, lease, checkpoints, generation switch, exact replay |
| `get_operation_status(operation_id)` | `OperationResult \| None` | Reads durable terminal/in-flight state after an uncertain response |
| `delete_source(request)` | `DeleteSourceRequest` | Hides first, then resumes vector/relation cleanup under the same operation |
| `delete_data_source(request)` | `DeleteDataSourceRequest` | Namespace-wide hidden/resumable deletion while retaining the fence ledger |
| `search_page(query)` | `aimlab.sag.queries.SearchPageRequest` | Signed request-bound cursor, TTL, stable snapshot, revision invalidation |
| `maintain(policy)` | `aimlab.sag.maintenance.MaintenancePolicy` | One bounded, repeatable cleanup/retention pass |

`OperationContext` carries caller-owned operation/idempotency IDs, a canonical request digest,
namespace fence scope/token, owner, lease, and optional deadline. `process_source` accepts only
replayable inline content with caller-owned data-source/source IDs. A business failure is returned
as a terminal `OperationResult`; retry only when `retryable=True`, using the exact same identity and
payload. A different identity or payload conflicts instead of silently reprocessing.

Portable read APIs are `source_state`, `read_chunk`, `read_evidence`, `read_outline`, and
`read_graph` from `aimlab.sag.records`. `capabilities`, `schema_status`, and `health(deep=True)` expose
machine-readable readiness without provider objects. Hosts remain responsible for users,
authorization, jobs, and source documents; SAG owns only its derived state and operation ledger.

### 3.6 Advanced methods

#### `register_search_algorithm(spec: SearchExecutorSpec, *, profiles=(), replace=False) -> None`

Registers a complete, versioned search algorithm spec and its public profiles. **Must be
called before `start()`**; the catalog is frozen after startup. Missing capabilities or
executors fail explicitly unless the request declares a valid `fallback_strategy`.

#### `async run(plan: PipelinePlan, *, observer=None, cancellation=None) -> PipelineRunResult`

Runs the pipeline runner against an explicit `PipelinePlan` (advanced; stages can be
composed and observed).

#### Classmethod: `from_components(*, config: EngineConfig, components: PipelineComponents) -> DataEngine`

External component mode entry — the host supplies `IndexAdapter` / `ExtractAdapter` /
`SearchAdapter` implementations (see
[External component mode](#9-external-component-mode-aimlabsagpipelineports)). Requires a
non-null `components.validate_contract`.

---

## 4. Configuration (`aimlab.sag.config`)

All configuration sub-models are pydantic `BaseModel`s. `EngineConfig` is the single
top-level config; storage and AI settings are injected as its fields.

### `EngineConfig`

```python
class EngineConfig(BaseModel):
    storage_mode: Literal["normal", "lite"]  # required
    relational: RelationalConfig | None = None
    vector: VectorConfig | None = None  # see VectorConfig
    data_dir: str = "./.zleap"
    llm: LLMConfig  # required
    embedding: EmbeddingConfig  # required
    rerank: RerankConfig | None = None
    jev: JevConfig | None = None  # disabled when omitted
    guard: GuardConfig | None = None  # disabled when omitted
    entity_types: list[EntityTypeConfig] | None = None
    entity_types_mode: Literal["append", "replace"] = "append"
    language: Literal["zh", "en"] = "en"
    benchmark: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
```

| Field | Description |
| --- | --- |
| `storage_mode` | The physical vector/index schema, **required**: `normal` (all production vector indexes) or `lite` (reduced vector indexes). It is independent from `ExtractionOptions.contract`, selects the schema only, and never rewrites `data_dir`. `lite` also constrains retrieval — see [BuiltinSearchStrategy](#builtinsearchstrategy--searchoptions) |
| `relational` | Relational config; defaults to local SQLite (`{data_dir}/sag.db`) when omitted |
| `vector` | Vector config (discriminated union, see below); defaults to `data_dir/lancedb` when omitted |
| `data_dir` | Local data directory (SQLite + LanceDB storage); does not vary with `storage_mode` |
| `llm` / `embedding` | AI config; both required. When embedding `api_key`/`base_url` are omitted they automatically fall back to the LLM's |
| `rerank` | Optional rerank config; required by profiles such as `pruned_expand_rerank` |
| `jev` | Optional JEV scoring config; required by `pruned_expand_jev`. Omit to disable (`ResourceContainer.jev` is then `None`) |
| `guard` | Optional content-guard plugin config. Omit to disable all guard behavior; `GuardConfig()` enables the built-in ToolGood.Words provider |
| `entity_types` | Custom entity types, seeded idempotently on schema init (only new ones added); pass strings or `EntityTypeConfig` |
| `entity_types_mode` | `append` (keep existing types, add new ones) / `replace` (clear global types first, then seed exactly — for reproducing external benchmarks) |

Unknown configuration fields are rejected. Use `relational=RelationalConfig(...)` and the
strongly typed `vector=...` union directly.

#### `EngineConfig.from_env(cls, env_file: str | None = None) -> EngineConfig`

Reads config from process environment variables (or a `.env` file). **`SAG_`-prefixed
variables take precedence; unprefixed names fall back.**

| Environment variable (`SAG_` prefix / unprefixed) | Purpose |
| --- | --- |
| `SAG_STORAGE_MODE` / `STORAGE_MODE` | **Required**, `normal` \| `lite` |
| `SAG_DATA_DIR` / `DATA_DIR` | Data directory, default `./.zleap` |
| `SAG_RELATIONAL_PROVIDER` / `RELATIONAL_PROVIDER` | `sqlite`(default) \| `mysql` \| `postgres` \| `oceanbase` |
| `SAG_RELATIONAL_HOST` / `DB_HOST`, `SAG_RELATIONAL_PORT` / `DB_PORT`, `SAG_RELATIONAL_USER` / `DB_USER`, `SAG_RELATIONAL_PASSWORD` / `DB_PASSWORD`, `SAG_RELATIONAL_DATABASE` / `DB_NAME` | Relational connection |
| `SAG_VECTOR_PROVIDER` / `VECTOR_PROVIDER` | `lancedb`(default) \| `elasticsearch` \| `pgvector` \| `oceanbase` |
| `SAG_VECTOR_ES_HOSTS` / `ES_HOSTS` | ES hosts (comma-separated) |
| `SAG_VECTOR_LANCEDB_PATH` / `LANCEDB_PATH` | LanceDB directory |
| `SAG_VECTOR_PG_HOST` / `PGVECTOR_HOST`, etc. | Standalone pgvector connection |
| `SAG_VECTOR_OB_HOST` / `OCEANBASE_VECTOR_HOST`, etc. | OceanBase Vector connection |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | LLM key/endpoint (embedding falls back to them when unset) |
| `LLM_MODEL`, `EMBEDDING_MODEL` | Model names |
| `EMBEDDING_SCHEMA_DIMENSIONS` | Vector column width and expected response dimensions |
| `EMBEDDING_REQUEST_DIMENSIONS` | Optional output width for models that support the request parameter |
| `LLM_STRUCTURED_OUTPUT_MODE` | LLM structured-output mode, `json_schema` (default) \| `json_object` \| `prompt_only` |
| `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL` | Separate embedding gateway (optional) |

See the repository-root [`.env.example`](../../.env.example) for the full variable list.

`EngineConfig.guard` is **not** read from the environment — it holds a live provider
instance or a name registered in-process, so it must be injected explicitly:
`EngineConfig.from_env().model_copy(update={"guard": GuardConfig()})`.

```python
config = EngineConfig.from_env()  # read the process environment
# or
config = EngineConfig.from_env(env_file=".env")  # os.environ takes precedence over the file
```

> Note: `from_env()` and parameter injection are **alternatives, not layered**. A plain
> `EngineConfig(...)` never reads the environment.

### Content guard plugins (`aimlab.sag.guard`)

The guard is disabled by default. Enable the packaged ToolGood.Words provider explicitly:

```python
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig
from aimlab.sag.guard import GuardConfig, GuardPolicy

config = EngineConfig(
    storage_mode="normal",
    llm=LLMConfig(api_key="...", model="..."),
    embedding=EmbeddingConfig(model="..."),
    guard=GuardConfig(
        # words_file=None uses the packaged BannedWords.txt
        policy=GuardPolicy(
            on_review="pass",
            on_failure="fail_open",
            timeout_seconds=3.0,
        ),
    ),
)
```

`GuardConfig` fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `True` | Engine-level switch |
| `provider` | `"toolgood"` | Registered provider name or a `ContentGuard` instance |
| `words_file` | `None` | Custom ToolGood.Words file; packaged file when omitted |
| `policy` | `GuardPolicy()` | REVIEW, score/category, timeout, and failure decisions |
| `options` | `{}` | Unstructured provider-private options passed to named custom factories |

#### Two integration paths: built-in word list / external provider

| | Built-in ToolGood.Words | External provider (cloud moderation / LLM / custom) |
| --- | --- | --- |
| Use case | Local word-list filtering is enough | Need tristate, scores, categories, or a remote service |
| Code to write | None, pure config | One `ContentGuard` class |
| Wiring | `GuardConfig()` | Pass an instance or `guard.register()` a name |

```python
# Built-in: zero code, only words + policy
guard = GuardConfig(
    words_file="banned.txt",  # omit to use the packaged BannedWords.txt
    policy=GuardPolicy(on_review="block"),
)


# External: implement the protocol; the framework only sees GuardVerdict
class MyGuard:
    name = "my_guard"
    capabilities = frozenset({GuardCapability.BATCH, GuardCapability.SCORING})

    async def warmup(self) -> None: ...
    async def inspect(self, texts): ...  # N in, N out, one-to-one order


guard = GuardConfig(provider=MyGuard(endpoint="...", key="..."))
```

The built-in path is just the default `provider="toolgood"` plus `words_file`; the external
path is one class, no sag code changes. Both share the same `GuardPolicy` and
`SearchOptions.guard` semantics.

`GuardPolicy` maps normalized verdicts to filtering decisions:

```python
class GuardPolicy(BaseModel):
    on_review: Literal["pass", "block"] = "pass"
    min_score: float | None = None
    block_categories: tuple[str, ...] = ()
    on_failure: Literal["fail_open", "fail_closed"] = "fail_open"
    timeout_seconds: float = 3.0
```

When enabled, the decorator checks the query before retrieval, then checks event/chunk
`title + content` and event-type graph node text in provider batches. A rejected query
returns a normal empty `SearchResult` without running retrieval. Rejected hits and their
graph/path references are removed. `stats.guard` has `query_blocked`, filtered `events`,
filtered `chunks`, and provider-batch `errors` counters. Per-request
`SearchOptions(guard=False, ...)` bypasses the configured guard; it cannot enable a guard
that is disabled at engine level.

The provider boundary is `ContentGuard`:

```python
from collections.abc import Sequence
from aimlab.sag.guard import (
    GuardCapability,
    GuardLevel,
    GuardText,
    GuardVerdict,
)


class MyModerationGuard:
    name = "my_moderation"
    capabilities = frozenset(
        {
            GuardCapability.BATCH,
            GuardCapability.SCORING,
            GuardCapability.CATEGORIES,
            GuardCapability.TRISTATE,
        }
    )

    async def warmup(self) -> None: ...

    async def inspect(self, texts: Sequence[GuardText]) -> Sequence[GuardVerdict]:
        # Return exactly one verdict per input, in the same order.
        ...
```

`GuardText.text` may be `None` and providers must treat it as an empty string. A provider
must return one `GuardVerdict` per input and must use `BLOCK`/`REVIEW`, not exceptions, for
content decisions. Exceptions represent provider failure and are handled by `on_failure`.
`score`, `categories`, `words`, `masked`, and `raw` are optional normalized fields. The
search adapter still drops rejected hits; `masked` remains provider output for callers and
other compositions.

Pass a provider instance directly (recommended):

```python
config = EngineConfig(
    ...,
    guard=GuardConfig(provider=MyModerationGuard()),
)
```

Register a name only when your own configuration layer must select it by string:

```python
from aimlab.sag import guard

guard.register("my_moderation", lambda cfg: MyModerationGuard(cfg.options))
config = EngineConfig(..., guard=GuardConfig(provider="my_moderation"))
```

Registration must happen before `DataEngine.start()`. `aimlab.sag.guard.build()` is also
available to external `PipelineComponents` compositions; `DataEngine.from_components()`
does not automatically decorate a host-provided search adapter.

The built-in ToolGood.Words provider loads its trie during `DataEngine.start()`. Its fixed
word list is not partitioned by user or data source, matching is case-sensitive, and it
does not normalize simplified/traditional Chinese, pinyin, or symbols. The loaded list is
not hot-reloaded; restart the engine after changing the file.

#### Enable/disable cheat-sheet

| Need | Code |
| --- | --- |
| Off | `EngineConfig(...)` without a `guard` field |
| Built-in word list | `EngineConfig(..., guard=GuardConfig())` |
| Custom words/policy | `GuardConfig(words_file=..., policy=GuardPolicy(...))` |
| Custom provider | `GuardConfig(provider=MyGuard(...))` |
| Disable a configured guard | `config.model_copy(update={"guard": None})` |
| Bypass one request | `SearchOptions(guard=False)` (off-only; cannot force on) |

The guard is never read from the environment. Combine it with `from_env()` by injecting:

```python
config = EngineConfig.from_env().model_copy(update={"guard": GuardConfig()})
# Toggle on/off per deployment in your host config layer:
config = EngineConfig.from_env().model_copy(update={"guard": guard})
```

### Relational config

```python
class RelationalConfig(BaseModel):
    provider: Literal["mysql", "postgres", "sqlite", "oceanbase"] = "mysql"
    host: str = "localhost"
    port: int = 3306  # postgres→5432, oceanbase→2881 (auto-selected when port omitted)
    user: str = "sag2"
    password: str = "sag2"
    database: str = "sag2"
    path: str = ""  # sqlite file path
    pool_size: int = 100
    max_overflow: int = 200
    pool_recycle: int = 3600
```

### Vector configs (the `VectorConfig` discriminated union)

`VectorConfig = LanceDBVectorConfig | ElasticsearchVectorConfig | PgVectorConfig | OceanBaseVectorConfig`
(discriminated on `provider`).

```python
class LanceDBVectorConfig(BaseModel):
    provider: Literal["lancedb"] = "lancedb"
    path: str = ""  # when empty, derived as {data_dir}/lancedb


class ElasticsearchVectorConfig(BaseModel):
    provider: Literal["elasticsearch"] = "elasticsearch"
    # hosts / username / password / timeout / max_connections / max_retries /
    # verify_certs / ca_certs / client_cert / client_key


class PgVectorConfig(BaseModel):
    provider: Literal["pgvector"] = "pgvector"
    connection: PostgresConnectionConfig


class OceanBaseVectorConfig(BaseModel):
    provider: Literal["oceanbase"] = "oceanbase"
    connection: OceanBaseConnectionConfig
```

Connection sub-configs:

```python
class PostgresConnectionConfig(BaseModel):
    provider: Literal["postgres"] = "postgres"
    host: str = "localhost"
    port: int = 5432
    user: str
    password: str
    database: str
    pool_size: int = 5
    max_overflow: int = 5
    pool_recycle: int = 3600


class OceanBaseConnectionConfig(BaseModel):
    provider: Literal["oceanbase"] = "oceanbase"
    host: str = "localhost"
    port: int = 2881
    user: str
    password: str
    database: str
    pool_size: int = 5
    max_overflow: int = 5
    pool_recycle: int = 3600
```

### AI config

```python
class LLMConfig(BaseModel):
    api_key: str
    model: str
    provider: Literal["openai", "litellm"] = "openai"
    base_url: str | None = None
    temperature: float = 0.7
    max_tokens: int = 30_000
    timeout: int = 300
    max_retries: int = 5
    enable_think: bool = False
    structured_output_mode: str = (
        "json_schema"  # json_schema | json_object | prompt_only, or a registered mode
    )


class VLMConfig(BaseModel):
    model: str
    api_key: str | None = None  # falls back to the LLM key
    base_url: str | None = None  # falls back to the LLM url
    temperature: float = 0.3
    max_tokens: int = 8_000
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    timeout: int = 600
    max_retries: int = 3
    detail: Literal["low", "high", "auto"] | None = None
    max_image_bytes: int = 10 * 1024 * 1024
    structured_output_mode: str = "json_schema"


class ImageProcessingConfig(BaseModel):
    max_concurrency: int = 4
    min_short_edge: int = 32


class EmbeddingConfig(BaseModel):
    model: str
    schema_dimensions: int | None = None  # schema/response validation only
    request_dimensions: int | None = None  # omitted or None: omit API parameter
    max_tokens: int = 512
    api_key: str | None = None  # falls back to the LLM key when unset
    base_url: str | None = None  # falls back to the LLM url when unset
    timeout: int = 60
    max_retries: int = 3


class RerankConfig(BaseModel):
    model: str
    api_key: str | None = None
    base_url: str | None = None
    endpoint: str = "/rerank"


class JevConfig(BaseModel):
    model: str = "jev-latest"
    api_key: str | None = None
    endpoint: str  # required: the complete service URL
    max_content_len: int = 2000
    timeout: float = 300.0
    max_retries: int = 1


class EntityTypeConfig(BaseModel):
    type: str  # lowercase identifier, e.g. "contract" / "invoice"
    name: str | None = None  # display name; defaults to title-cased type
    description: str = ""
```

`LLMConfig.structured_output_mode` selects how the LLM request is constrained to return
structured JSON (a **client-construction snapshot**, not hot-swappable):

| Mode | `response_format` sent to the server | Typical use |
| --- | --- | --- |
| `json_schema` (default) | `{"type":"json_schema","json_schema":{...schema...}}` | OpenAI-compatible gateways that support JSON Schema mode |
| `json_object` | `{"type":"json_object"}` | DeepSeek-style APIs; no schema sent, prompt must steer the JSON shape |
| `prompt_only` | none (constraint via prompt only) | providers without `response_format` support — the fallback |

Local parsing (`json_repair`) and jsonschema validation always run regardless of mode; an
unknown mode fails loudly rather than silently degrading. Per-call overrides: **search**
accepts `SearchOptions.structured_output_mode` (see §6), **extraction** always uses the
engine default (the example CLI exposes `--structured-output` for both).

`JevConfig.endpoint` is **required and is the complete service URL** — the client posts to it
verbatim and never appends a path, so the same client speaks to both the official TypeSafe
service and any gateway that fronts it. Only the URL and the key differ; the wire protocol
(`noul_single`, `Authorization: Bearer <key>`, a `{model, state, questions}` body) is identical:

| | URL |
| --- | --- |
| Official TypeSafe | `https://api.typesafe.ai/v1/systemone` |
| A gateway fronting it | e.g. `https://<gateway-host>/<prefix>/v1/systemone` |

There is **no default endpoint**: omit `JEV_ENDPOINT` and `EngineConfig.jev` stays `None`, so
the strategy is simply unavailable rather than silently pointing somewhere. This is deliberate
— every request sends candidate titles and bodies (truncated to `max_content_len` characters)
to whatever host is configured, so the counterparty is always an explicit choice. Note the
environment variables are `JEV_ENDPOINT` / `JEV_API_KEY` / `JEV_MODEL`, not the upstream
library's `TYPESAFE_ENDPOINT` / `TYPESAFE_API_KEY`.

`timeout` bounds **one HTTP request**, not the whole ranking call; `max_retries` applies only
to transport errors and 429/5xx. To bound a whole ranking pass, set
`RankingOptions.timeout_seconds` (the `pruned_expand_jev` profile defaults to `30.0`).
The profile defaults to `ranking.on_timeout="error"`: both the overall ranking timeout and
an HTTP timeout after retries propagate to the caller.

Setting `EngineConfig.vlm` (or `VLM_MODEL`) enables local Markdown image enrichment.
When it is absent, image blocks remain un-enriched. The first version only reads local
image paths; remote URL images are not fetched. `detail` is omitted from requests unless
explicitly configured, which keeps OpenAI-compatible services without that extension working.

---

## 5. Storage composition (`aimlab.sag.storage`)

Host applications can build a `StorageResources` **once** at their own composition root and
manage the relational and vector lifecycle explicitly (equal connection params only mean a
single physical database; the two runtimes/pools stay independent).

```python
from aimlab.sag import EngineConfig
from aimlab.sag.storage import build_storage, StorageResources

config = EngineConfig(storage_mode="normal", llm=..., embedding=...)
resources: StorageResources = build_storage(config)  # reads relational/vector from config
await resources.aclose()  # closes vector, then relational
```

### 5.1 `StorageResources`

Frozen dataclass returned by `build_storage()`, owning the relational and vector resources:

| Member | Type | Description |
| --- | --- | --- |
| `relational` | `RelationalStore` | Relational store adapter |
| `vector` | `VectorStore` | Vector store adapter |
| `aclose()` | `async` | Closes vector, then relational resources |

### 5.2 `ResourceContainer`

Returned by `DataEngine.resources` — the full backend-adapter container for one engine:

| Member | Type | Description |
| --- | --- | --- |
| `llm` | `LLMAdapter` | LLM adapter |
| `embedding` | `EmbeddingAdapter` | Embedding adapter |
| `rerank` | `RerankAdapter` | Rerank adapter |
| `jev` | `JevClient \| None` | JEV scoring client; `None` when `EngineConfig.jev` is omitted |
| `vector` | `VectorStore` | Vector store adapter |
| `relational` | `RelationalStore` | Relational store adapter |
| `storage` | `StorageResources` | Property grouping `relational` + `vector` |
| `aclose()` | `async` | Closes the storage resources |

### 5.3 Storage adapter protocols

The adapters are `typing.Protocol`s (`aimlab.sag.core.adapters`); a backend qualifies by
matching the method surface.

`VectorStore`:

| Member | Description |
| --- | --- |
| `provider`, `capabilities` | Backend identity and declared capabilities |
| `async upsert(collection, records) -> BulkResult` | Idempotent writes (`ON CONFLICT` / `ON DUPLICATE KEY`) |
| `async get_many(collection, ids) -> list[VectorRecord]` | Read records by ids |
| `async query(collection, request: VectorQuery) -> list[VectorHit]` | Vector / lexical / filter query |
| `async delete(collection, ids) -> BulkResult` | Delete records |
| `schema_object_names()` / `validate_schema_object(name, dims)` / `create_schema_object(name, dims)` | Schema management |
| `async optimize() -> bool` | Compaction + index build after writes |
| `async ping(timeout)` / `async close()` | Health check / release client |

`RelationalStore`:

| Member | Description |
| --- | --- |
| `provider`, `capabilities` | Backend identity and declared capabilities |
| `session()` / `session_factory()` / `engine()` | Session / `async_sessionmaker` / SQLAlchemy engine |
| `async ping(timeout)` / `async close()` | Health check / release pool |

### 5.4 `Capability` flags

Backends declare supported capabilities; the engine validates strategy × backend
compatibility at startup.

| Flag | Meaning |
| --- | --- |
| `VECTOR_KNN` | Vector nearest-neighbour retrieval |
| `FILTERED_KNN` | Vector retrieval with filters |
| `LEXICAL_SEARCH` | Lexical / BM25 retrieval |
| `GRAPH_RELATION_LOOKUP` | Event/Entity bidirectional relation lookup |
| `RERANK` | Model rerank |
| `JEV` | External LLM-as-scorer candidate ranking |
| `LLM_STRUCTURED_OUTPUT` | Structured LLM output |
| `SCOPE_RESOLUTION` | Host business-scope resolution |
| `UPSERT` | Idempotent writes |

### 5.5 Vector value objects

Provider-neutral vector read/write records, for implementing your own vector backend:

| Type | Fields |
| --- | --- |
| `VectorRecord` | `id`, `payload: dict`, `vectors: dict[str, list[float]]` |
| `VectorQuery` | `vector`, `vector_field`, `text`, `text_fields`, `filters: Filter`, `limit`, `include_vectors`, `sort`, `distinct_field` |
| `VectorHit` | `id`, `score`, `payload`, `vectors` |
| `Filter` | `operator` (`eq`/`in`/`range`/`exists`/`and`/`or`/`not`), `field`, `value`, `exact`, `children`; helpers `eq`/`one_of`/`range`/`exists`/`all`/`any`/`negate` |
| `BulkResult` | `succeeded_ids`, `failed_items: tuple[FailedItem, ...]`; `success_count`/`failure_count` |
| `FailedItem` | `id`, `error` |

---

## 6. Five-stage options (`aimlab.sag.pipeline.options`)

All options are immutable pydantic models (`frozen=True, extra="forbid"`). Fields are listed
with defaults and value ranges.

### `ParseOptions`

| Field | Default | Description |
| --- | --- | --- |
| `encoding` | `"utf-8"` | Text encoding |
| `format_hint` | `None` | Format hint (passed to the reader/converter) |
| `max_chars` | `None` | Maximum characters to read |
| `converter` | `None` | Converter name. CSV/XLSX default to built-in `markitdown`; other names resolve through the host registry |
| `reader` | `None` | Source reader |
| `preserve_raw` | `True` | Whether to keep the raw content |
| `error_policy` | `"raise"` | `"raise"` \| `"truncate"` |

### `ChunkOptions`

| Field | Default | Description |
| --- | --- | --- |
| `strategy` | `"standard"` | `"standard"` \| `"heading_strict"` \| `"overlap"` \| `"time_window"` \| `"token_window"`. `heading_strict`: one chunk per non-empty heading block, never split again |
| `max_tokens` | `800` | Max tokens per chunk (32–100_000) |
| `overlap_tokens` | `0` | Overlap tokens between chunks for the `overlap` strategy (must be < `max_tokens`) |
| `min_content_length` | `0` | Minimum content length |
| `time_window_seconds` | `300` | Time window (seconds) for the `time_window` strategy |
| `empty_policy` | `ERROR` | `EmptyPolicy.ERROR` \| `EmptyPolicy.RETURN_EMPTY` |

### `IndexOptions`

| Field | Default | Description |
| --- | --- | --- |
| `replace_policy` | `REUSE_IF_SAME` | `ReplacePolicy.CREATE_ONLY` \| `REUSE_IF_SAME` \| `REPLACE_CURRENT` |
| `vector_policy` | `ENABLED` | `VectorPolicy.ENABLED` \| `DISABLED` |
| `embedding_batch_size` | `10` | Embedding batch size |
| `vector_batch_size` | `50` | Vector write batch size |
| `refresh` | `False` | Refresh after writes |

### `ExtractionOptions` and sub-options

```python
class ExtractionOptions(BaseModel):
    strategy: Literal["sag_extract"] = "sag_extract"  # the only public extraction strategy
    source_type: Literal["text", "article", "chat", "recording"] | None = None
    custom_prompt: str | None = None  # additional extraction instruction
    background: str | None = None  # background context
    guidance_rules: tuple[str, ...] = ()  # guidance rules
    verbatim_prompt: bool = False  # verbatim mode: system prompt uses only custom_prompt
    contract: Literal["minimal", "rich"] = "rich"  # LLM output contract, not storage_mode
    custom_examples: tuple[tuple[str, str], ...] = ()  # few-shot examples
    limits: ExtractionLimits = ExtractionLimits()
    max_retries: int = 5  # max validation-repair generations per chunk
    timezone: str = "Asia/Shanghai"
    enable_article_summary: bool = (
        False  # requires aimlab-sag[summary]; text/article only
    )
    enable_parent_summary: bool = False
    parent_summary_token_budget: int = 18_000
    related_events: RelatedEventContextOptions = RelatedEventContextOptions()
    execution: ExtractionExecutionOptions = ExtractionExecutionOptions()
```

`ExtractionLimits`:

| Field | Default | Description |
| --- | --- | --- |
| `max_events_per_chunk` | `20` | Max events per chunk (1–200) |
| `min_entities_per_event` | `1` | Min entities per event (0–100) |
| `max_entities_per_event` | `20` | Max entities per event (1–100) |

`ExtractionExecutionOptions`: `max_concurrency` (5), `embedding_batch_size` (10),
`vector_batch_size` (50), `write_event_entity_vectors` (`True`; the `full_expand` family does
not read these vectors, so it can be disabled for speed).

`RelatedEventContextOptions`: `enabled` (`True`), `top_k` (3), `threshold` (0.7).

> Atomic commit: the built-in extract adapter commits atomically per source — if any chunk
> exhausts its retries or an enabled parent summary fails, no new events/vectors are written
> and the previous source snapshot stays active. Failure details are on
> `ExtractionBatchFailure.failures`.

**Structured output mode.** Extraction has no per-call override — every chunk's LLM call uses
the engine-level `LLMConfig.structured_output_mode` (env `LLM_STRUCTURED_OUTPUT_MODE`, default
`json_schema`). The example CLI covers it via
`--structured-output {json_schema,json_object,prompt_only}`.

### Search options family

```python
class SearchOptions(BaseModel):
    strategy: str  # required, see BuiltinSearchStrategy
    fallback_strategy: str | None = None  # fallback when a capability is missing (≠strategy)
    top_k: int = 10  # 1–1000
    return_type: Literal["event", "chunk"] = "event"
    guard: bool = True  # bypass this request when False
    structured_output_mode: str | None = None  # per-request structured-output override
    query: QueryProcessingOptions = QueryProcessingOptions()
    recall: RecallOptions = RecallOptions()
    graph: GraphSearchOptions = GraphSearchOptions()
    ranking: RankingOptions = RankingOptions()
    selection: SelectionOptions = SelectionOptions()
    output: SearchOutputOptions = SearchOutputOptions()
```

`structured_output_mode` overrides the engine-level `LLMConfig.structured_output_mode` for this
request's LLM calls (query rewrite, entity extraction, LLM ranking). `None` (default) falls
back to the engine config; any other value must be a registered mode (`json_schema`,
`json_object`, `prompt_only`) — an unknown value is rejected at construction.

#### `BuiltinSearchStrategy`

| Value | Description |
| --- | --- |
| `vector` | Pure vector retrieval, no graph expansion, ranked by vector score |
| `atomic` | One-hop graph, vector coarse rank + LLM selection |
| `full_expand` | One-hop graph, benchmark coarse rank + LLM selection (benchmark default) |
| `pruned_expand_llm` | LLM query-entity extraction by default, graph expansion (`max_hops=1`), 100 candidates + LLM ranking |
| `pruned_expand_rerank` | Same pipeline as `pruned_expand_llm`, ranked by a rerank model instead of an LLM; needs Rerank |
| `pruned_expand_rff` | Low-latency path: query-entity extraction disabled by default, RRF merge already at recall, graph expansion (`max_hops=1`), 20 candidates + RRF ranking; needs a real BM25 backend; LLM selection cannot be enabled |
| `pruned_expand_jev` | Same graph pipeline as `pruned_expand_rff` (entity extraction disabled, `graph.event_threshold=0.65`), but ranked by an external JEV scoring service (`ranking.method="jev"`) over 100 candidates instead of 20; needs JEV. Raises on timeout by default (`ranking.on_timeout="error"`); LLM selection cannot be enabled |

The table lists each profile's **defaults**. Except for `vector` (whose policy pins
`allowed_entity_extraction={"disabled"}`), a request may override them via
`query=QueryProcessingOptions(entity_extraction=...)`.

Entity recall picks one of two channels based on whether entities are in hand at runtime, not
on the strategy name: with LLM extraction off (`"disabled"` / `"lexical"`) or extraction
returning nothing, the whole query goes to BM25; with entities extracted, recall runs over
entity-name vectors.

`pruned_expand_llm` and `pruned_expand_rerank` differ only in `ranking.method` (and its
attendant parameters) — same query processing, recall, graph and selection settings.
`pruned_expand_rff` is **not** just a third ranking method: it also disables LLM
query-entity extraction (`query.entity_extraction="disabled"`), merges channels with RRF
at the recall stage (`recall.merge="rrf"`), prunes harder during expansion
(`graph.event_threshold=0.65` vs `0.4`), caps ranking at 20 candidates instead of 100, and
forbids LLM selection.

BM25 requirements are subtler than the capability declarations suggest. Only
`pruned_expand_rff` declares `Capability.LEXICAL_SEARCH`, because with entity extraction
disabled its entity recall always takes the BM25 branch. `pruned_expand_llm` and
`pruned_expand_rerank` normally use entity-name vector recall, but fall back to the same
BM25 branch whenever LLM entity extraction returns no entities — so on a backend without
lexical search (pgvector) they usually work, yet can fail at runtime on that fallback path.
The capability precheck reads the profile declaration and will not catch this in advance.

**`storage_mode="lite"` overrides some of this.** Lite does not write `entity.vector`
(`ExtractionWritePlan.write_entity_vectors=False`; entity rows are still indexed, just
without embeddings), so entity-name vector recall has nothing to query. On every `search()`
the orchestrator rewrites the plan: if entity recall is enabled and
`query.entity_extraction` is not already `"disabled"`, it is forced to `"disabled"`,
`fallback_reason` is set to `entity_vector_recall_unavailable_in_storage_mode`, and a
warning is logged (`recall.entity.top_k` is untouched). Consequences under lite:

- `pruned_expand_llm` / `pruned_expand_rerank` skip LLM query-entity extraction regardless
  of what the profile says — one less LLM call, but entity recall changes meaning from
  "vector-match the extracted entity names" to "BM25 the whole query".
- Those two therefore take the BM25 branch on *every* request, not just on the empty-extraction
  fallback. Running them on a backend without lexical search (pgvector) fails consistently
  rather than intermittently.
- `vector` is unavailable: lite writes no chunk embeddings, so the strategy is rejected
  (`search_strategy_unavailable_in_storage_mode`) unless the request declares a valid
  `fallback_strategy`.

Multi-hop expansion is tuned on the same strategy via `graph=GraphSearchOptions(max_hops=2)`;
there is no separate multi-hop strategy name.

```python
class BuiltinSearchStrategy(StrEnum):
    VECTOR = "vector"
    ATOMIC = "atomic"
    FULL_EXPAND = "full_expand"
    PRUNED_EXPAND_LLM = "pruned_expand_llm"
    PRUNED_EXPAND_RERANK = "pruned_expand_rerank"
    PRUNED_EXPAND_RFF = "pruned_expand_rff"
    PRUNED_EXPAND_JEV = "pruned_expand_jev"
```

#### `QueryProcessingOptions`

| Field | Type | Description |
| --- | --- | --- |
| `rewrite` | `bool \| None` | Whether to rewrite the query |
| `entity_extraction` | `"disabled" \| "rewrite" \| "llm" \| "lexical" \| None` | Query entity extraction mode |
| `normalization` | `bool \| None` | Whether to normalize |
| `max_rewrites` | `int \| None` | Max rewrites (0–2) |

#### Recall options

```python
class EntityRecallOptions(BaseModel):
    enabled: bool | None = None
    top_k: int | None = None  # 1–1000
    vector_threshold: float | None = None  # 0–1
    max_events_per_entity: int | None = None


class EventRecallOptions(BaseModel):
    vector_top_k: int | None = None  # 1–2000
    vector_threshold: float | None = None
    lexical_top_k: int | None = None  # 1–2000


class RecallOptions(BaseModel):
    entity: EntityRecallOptions = EntityRecallOptions()
    event: EventRecallOptions = EventRecallOptions()
    merge: Literal["union", "weighted", "rrf"] | None = None
    candidate_pool_size: int | None = None  # 0/None or 200–2000, see below
```

#### The candidate pool (`recall.candidate_pool_size`)

With the pool enabled, recall first runs a single `query→event` vector retrieval (k = pool
size) to build an in-memory candidate pool; the subsequent `entity→event` and `key→event`
lookups then read an in-memory reverse index instead of going back to the vector store
(event rows carry their own `entity_ids` to build that index). All three `pruned_expand_*`
profiles default to `500`; `vector` / `atomic` / `full_expand` do not use a pool.

| Value | Behaviour |
| --- | --- |
| `None` (default, inherits the profile) | Production strategies take the profile's `500`; other strategies run without a pool |
| `0` | Pool explicitly disabled — falls back to `VectorCandidateSource`, so every entity/key→event lookup hits the vector store, exactly as before pooling |
| `200`–`2000` | Pool enabled with that size |

Constraints worth knowing:

- **The range is not contiguous.** Only `0`/`None` or `200..2000` are accepted;
  `candidate_pool_size=150` is rejected by pydantic outright.
- **`ranking.candidate_limit` must not exceed `candidate_pool_size`**, otherwise planning
  raises `SearchPlanError` (`code="invalid_search_plan"`). This is the common failure when
  widening the candidate set: `candidate_limit` allows up to 5000 on its own, but the
  production profiles' pool is only 500 — raising `candidate_limit` above 500 requires
  raising `candidate_pool_size` too.
- **`vector` / `atomic` / `full_expand` reject the field.** Those profiles declare
  `allow_candidate_pool=False`, so a non-zero value is reported as unsupported
  (`full_expand` reuses `atomic`'s policy).

#### `GraphSearchOptions`

| Field | Default | Description |
| --- | --- | --- |
| `enabled` | `None` | Whether to expand the graph; when `False`, `max_hops` must be 0/omitted |
| `max_hops` | `None` | Max hops (0–10) |
| `entities_per_hop` | `None` | Entities per hop (1–1000) |
| `events_per_hop` | `None` | Events per hop (1–5000) |
| `event_threshold` | `None` | Event relevance threshold (0–1) |
| `relation_threshold` | `None` | Relation threshold (0–1) |
| `seed_event_limit` | `None` | Seed event limit (0–1000) |

#### `RankingOptions`

| Field | Default | Description |
| --- | --- | --- |
| `method` | `None` | `"vector"` \| `"weighted"` \| `"rrf"` \| `"rerank"` \| `"llm"` \| `"jev"` |
| `candidate_limit` | `None` | Candidate limit (1–5000) |
| `score_threshold` | `None` | Score threshold (0–1) |
| `rrf_k` | `None` | RRF constant (1–10_000) |
| `rerank_top_n` | `None` | Rerank top N (1–1000) |
| `rerank_threshold` | `None` | Rerank threshold (0–1) |
| `llm_prompt_name` | `None` | `"llm_rank_events"` \| `"select_useful_relations_local"` |
| `llm_include_content` | `None` | Whether LLM ranking includes content |
| `llm_max_content_chars` | `None` | Max content chars to include (0–50_000) |
| `timeout_seconds` | `None` | Timeout (0.1–120) |
| `on_timeout` | `None` | `"error"` \| `"fallback_to_score"` |

#### `SelectionOptions`

| Field | Default | Description |
| --- | --- | --- |
| `enabled` | `None` | Whether to enable LLM selection |
| `max_candidates` | `None` | Candidate limit (1–200) |
| `custom_prompt` | `None` | Custom selection instruction (not allowed when `enabled=False`) |
| `include_selection_rationale` | `None` | Whether to return the selection rationale |
| `max_rationale_chars` | `300` | Max rationale chars (0–2000) |

#### `SearchOutputOptions`

| Field | Default | Description |
| --- | --- | --- |
| `return_graph` | `False` | Whether to return the computed graph in the result |
| `return_paths` | `False` | Whether to return paths (requires `return_graph=True`) |
| `include_stage_stats` | `False` | Whether to include per-stage statistics |
| `max_paths_per_event` | `20` | Max paths per event (1–200) |
| `include_chunk` | `False` | When `return_type="event"`, attach each event's source chunk to the hit (`SearchHit.chunk`). Cross-validated: only valid with `return_type="event"` |
| `include_event` | `False` | When `return_type="chunk"`, attach each chunk's related events to the hit (`SearchHit.event`). Cross-validated: only valid with `return_type="chunk"` |

Only the `production` strategies (`full_expand` / `pruned_expand_*`) produce full graph output.
Requesting these output options on `vector` / `atomic` does not error: the option is stripped
from the plan with a WARNING log entry, and the corresponding fields keep their canonical
zero-value shape (`graph=None`, empty ref tuples). Non-output categories
(`return_type`, `ranking.method`, `graph.enabled`) still fail explicitly when unsupported.

---

## 7. Contracts and return objects (`aimlab.sag.pipeline.contracts`)

### Source input (the `SourceInput` discriminated union)

`SourceInput = TextSource | FileSource | DocumentSource | ArticleSource | ConversationSource | RecordingSource | ExternalSource`
(discriminated on `kind`).

| Variant | Key fields | Description |
| --- | --- | --- |
| `TextSource` | `text: str`, `descriptor`, `format_hint` | Inline text |
| `FileSource` | `path: str` (normalized with `Path()`), `descriptor`, `format_hint` | Markdown/HTML/text; CSV/XLSX with `[tables]` |
| `DocumentSource` | `content: str`, optional `original_file` + `original_sha256`, `descriptor`, `format_hint` | Canonical document content with an optional immutable original file |
| `ArticleSource` | `content` or `locator` (at least one), `descriptor` | Rich-document article |
| `ConversationSource` | `units: tuple[ParsedUnit, ...]` or `locator`, `descriptor` | Conversation |
| `RecordingSource` | `units` or `locator`, `descriptor` | Recording/media |
| `ExternalSource` | `source_type`, `locator`, `reader`, `descriptor` | External source |

For `DocumentSource`, `original_file` and `original_sha256` must be supplied together. When the
original is XLS/XLSX and `[tables]` is installed, SAG verifies its digest, infers logical record
groups from the workbook, and aligns them with the canonical Markdown. Structured table chunks
carry `record_group_id`, sheet, cell-range, and identity-cell provenance; extraction rejects
generated numbers absent from the current record group. Callers do not construct table
structures. Documents without a spreadsheet original keep the existing parsing and chunking
behavior.

`SourceDescriptor`:

| Field | Default | Description |
| --- | --- | --- |
| `data_source_id` | `None` | Data source ID (created by `ingest()` when absent) |
| `source_type` | — | Required: `SourceType.TEXT/ARTICLE/CHAT/RECORDING` |
| `source_id` | `None` | Source ID |
| `external_id` | `None` | External ID |
| `title` | `None` | Title |
| `creator_id` | `None` | Creator ID (needs a `SearchScopeResolver` to filter search by creator) |
| `created_at` | `None` | Creation time (must be timezone-aware) |
| `metadata` | `{}` | Metadata |

### Parse / chunk outputs

| Object | Key fields | Description |
| --- | --- | --- |
| `ParsedSource` | Discriminated union `ParsedDocument` / `ParsedConversation` / `ParsedRecording` | Output of `parse()` |
| `ChunkSet` | `descriptor`, `source_version`, `chunk_version`, `chunks: tuple[ChunkItem, ...]`, `stats`; `chunk_count` (property) | Output of `chunk()`, in memory only |
| `ChunkItem` | `client_key`, `rank`, `heading`, `content`, `raw_content`, `chunk_type`, `references`, `sections`, `token_count`, `metadata` | A single chunk |
| `SectionItem` | `order_index`, `render_group_index`, `heading`, `content`, `raw_content`, `section_type`, `metadata` | Minimum evidence unit persisted as `ArticleSection` |
| `ChunkStats` | `input_units`, `chunk_count`, `token_count`, `truncated_units` | Chunking statistics |

### Persisted references

| Object | Key fields | Description |
| --- | --- | --- |
| `ChunkSetRef` | `data_source_id`, `source_type`, `source_id`, `source_version`, `chunk_version`, `chunk_ids`, `client_key_to_chunk_id`, `relation_status`, `vector_status`, `failed_items`, `stats`; `chunk_count` (property) | Returned by `ingest()` / `index()` |
| `EventSetRef` | the above plus `extract_version`, `event_ids`, `entity_ids`, `parent_event_ids`; `event_count` / `entity_count` (properties) | Returned by `extract()` |
| `PersistedChunkSelector` | `data_source_id`, `source_ids`, `chunk_ids`, `expected_chunk_version` | Explicit selection of persisted chunks for extraction (`source_ids`/`chunk_ids` — at least one) |
| `EventDetail` | `id`, `title`, `summary`, `content`, `category`, `event_type`, `priority`, `status`, `start_time`/`end_time`, `references`, `entities: tuple[EventEntityDetail, ...]`, etc. | Portable DTO returned by `load_events()` |
| `EventEntityDetail` | `id`, `type`, `name`, `description`, `weight`, `metadata` | An event's entity |

`WriteStatus` enum: `SUCCEEDED` / `PARTIAL` / `FAILED` / `SKIPPED_BY_POLICY`.
`ItemFailure`: `item_id`, `code`, `message`, `retryable`, `attempts`.

### Search objects

#### `SearchRequest`

```python
class SearchRequest(BaseModel):
    query: str  # required, non-blank
    scope: SearchScope  # required
    options: SearchOptions  # required
```

#### `SearchScope`

| Field | Default | Description |
| --- | --- | --- |
| `data_source_ids` | — | **Required, non-empty** (accepts a string or a collection of strings) |
| `source_ids` | `()` | Source restriction |
| `creator_ids` | `()` | Creator restriction (needs an injected `SearchScopeResolver`) |
| `source_types` | `()` | Source type restriction |
| `start_time` / `end_time` | `None` | Event time range (must be timezone-aware) |

Time bounds filter stored event `start_time` / `end_time`; chunk searches apply
the restriction through their associated events. Built-in extraction currently
leaves both event times unset, including parent summaries, and does not infer them
from document creation times, message timestamps, or extraction time. Such events
are excluded when either bound is supplied and remain eligible when both bounds
are omitted. These bounds do not filter by source timestamps.

#### `SearchHit`

```python
class SearchHit(BaseModel):
    id: str
    source_id: str | None = None
    data_source_id: str | None = None
    score: float | None = None
    title: str | None = None
    content: str = ""
    timestamp: datetime | None = None
    metadata: dict = {}
    chunk_id: str | None = None  # source chunk id (event route); None on chunk route
    chunk: tuple[SearchChunkRef, ...] = ()  # populated when output.include_chunk=True
    event: tuple[SearchEventRef, ...] = ()  # populated when output.include_event=True
```

`SearchChunkRef(chunk_id, heading="", content="")` — read-only chunk reference; `heading`
aligns with the `source_chunks` index field (not `title`). `SearchEventRef(event_id,
title="", summary="", content="")` — read-only event reference. Both are immutable and
`extra="forbid"`. When the related id is absent (parent event has no source chunk; chunk
without any related event), the corresponding `chunk` / `event` tuple stays empty `()` and
`chunk_id` stays `None`.

#### `SearchResult`

| Field | Type | Description |
| --- | --- | --- |
| `query` | `str` | The executed query |
| `original_query` | `str` | The original query |
| `rewritten_query` | `str \| None` | The rewritten query |
| `events` | `tuple[SearchHit, ...]` | Event hits (when `return_type="event"`) |
| `chunks` | `tuple[SearchHit, ...]` | Chunk hits (when `return_type="chunk"`) |
| `graph` | `SearchGraph \| JsonValue \| None` | Result graph (when `output.return_graph=True`) |
| `paths` | `PathAnalysisResult \| None` | Bounded route paths grouped by answer target |
| `stats` | `dict` | Execution statistics, always populated (see canonical shape below) |

`SearchGraph`: `version` (`"1.0"`), `nodes: tuple[GraphNode, ...]`, `clues: tuple[GraphClue, ...]`.
`GraphNode`: `id`, `type` (`"query" \| "entity" \| "event" \| "chunk"`), `category`, `event_id`,
`chunk_id`, `name`, `title`, `summary`, `content`, `stage`, `hop`, `metadata`.
`GraphClue`: directed edge `from`→`to` (serialized as `from`/`to`), `stage`, `method`,
`confidence`, `hop`, `visibility` (`debug/intermediate/final`), `relation`, `description`.

Canonical `stats` shape (identical across all built-in search profiles — the caller
does not need to know which strategy ran):

```jsonc
{
  "recall":  {"<channel>": {"candidate_count": 0}},   // recall channels actually used
  "ranking": {"method": "...", "fallback_reason": null},
  "graph":   {"enabled": false, "node_count": 0, "clue_count": 0},
  "result":  {"event_count": 0, "chunk_count": 0},
  "timing":  {"query": 0.0, "recall": 0.0, "graph": 0.0, "ranking": 0.0, "hydrate": 0.0, "total": 0.0},
  "prompts": {},                                      // prompt name -> version
  "strategy": {"requested": "...", "resolved": "...", "executor": "...", "...": "..."}
}
```

All six top-level keys are always present; a `timing` value of `0.0` means "this strategy has
no such stage", not "the stage took zero time". Chunk-hit `metadata` is canonical too:
`{"event_ids": [...]}` for chunks derived from events, `{"recall_channel": "<channel>"}` for
direct vector hits / fallback top-ups. `stages` appears additionally when
`output.include_stage_stats=True`, `path_analysis` when `output.return_paths=True`.

All search contracts are immutable with `extra="forbid"` and can be serialized directly via
`model_dump(mode="json")`.

---

## 8. Exception hierarchy (`aimlab.sag.exceptions`)

Catch `SagError` at the boundary to cover every engine exception:

```
SagError
├── ConfigError
├── StorageError
│   ├── StorageModeError
│   │   ├── StorageModeMismatchError
│   │   ├── StorageLayoutConflictError
│   │   └── StorageModeUndeterminedError
│   ├── StorageSchemaMismatchError       # .diffs
│   ├── StorageInitializationRequiredError  # .missing_objects
│   ├── StorageInitializationError
│   ├── VectorSyncError                  # .provider/.collection/.failed_ids
│   ├── DatabaseError
│   └── CacheError
├── LLMError
│   ├── LLMTimeoutError
│   └── LLMRateLimitError
├── AIError
├── ValidationError
├── LoadError
├── EntityError
├── ExtractError
├── SearchError
├── PromptError
├── RetryableError                        # transient; retrying may succeed
│   ├── NetworkError
│   ├── ResourceBusyError
│   └── ServiceUnavailableError
└── NonRetryableError                     # permanent; retrying is pointless
    ├── InvalidInputError
    ├── ResourceNotFoundError
    └── PermissionError
```

> `aimlab.sag.pipeline.errors` additionally holds stage-level exceptions (`ParseError`,
> `ChunkingError`, `IndexError`, `ExtractionError`, `ExtractionBatchFailure` (`.failures`),
> `SearchError`, `UnknownSearchStrategyError`, `MissingSearchCapabilityError`, …), all
> deriving from `SagError` or `PipelineError`. Catching `SagError` at the boundary is enough.

```python
from aimlab.sag.exceptions import SagError

try:
    result = await engine.search(request)
except SagError as exc:
    print(f"search failed: {exc}")
```

---

## 9. External component mode (`aimlab.sag.pipeline.ports`)

By default `DataEngine(config)` uses the built-in adapters. A host can replace parts of the
pipeline with its own implementations, composed through `PipelineComponents`:

```python
from aimlab.sag.pipeline import PipelineComponents
from aimlab.sag.engine import DataEngine

components = PipelineComponents(
    index_adapter=my_index_adapter,  # IndexAdapter
    extract_adapter=my_extract_adapter,  # ExtractAdapter
    search_adapter=my_search_adapter,  # SearchAdapter
    event_loader=...,  # EventLoaderAdapter | None
    source_readers=...,  # SourceReaderRegistry | None
    validate_contract=...,  # required, validated at startup
    aclose=...,  # resource release callback
)
engine = DataEngine.from_components(config=config, components=components)
```

Port protocols (`typing.Protocol`, defined in `aimlab.sag.pipeline.ports`, **not** exported
from the `aimlab.sag.pipeline` top level):

| Protocol | Method signature |
| --- | --- |
| `IndexAdapter` | `async index(chunks, descriptor, options) -> ChunkSetRef` |
| `ExtractAdapter` | `async extract(target, options) -> EventSetRef` |
| `EventLoaderAdapter` | `async load_events(event_ref) -> tuple[EventDetail, ...]` |
| `SearchAdapter` | `async search(request) -> SearchResult` |
| `SearchScopeResolver` | `async resolve(scope) -> SearchScope` |

In external component mode, `register_search_algorithm` is unavailable (algorithm management
is owned by the host's search_adapter).

---

## 10. Full examples

### 10.1 Zero-infrastructure quick start

See [Quick start](#2-quick-start) (identical to `examples/01_quickstart.py`).

### 10.2 Configuration from environment variables

```python
import asyncio
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope


async def main():
    config = EngineConfig.from_env()  # reads OPENAI_* / LLM_MODEL / EMBEDDING_MODEL etc.
    async with DataEngine(config) as engine:
        ingest = await engine.ingest("article.md")
        result = await engine.search(
            SearchRequest(
                query="What does Acme build?",
                scope=SearchScope(data_source_ids=(ingest.data_source_id,)),
                options=SearchOptions(strategy="vector", top_k=5, return_type="chunk"),
            )
        )
        print(len(result.chunks))


asyncio.run(main())
```

### 10.3 Custom entity types

```python
from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.config import EmbeddingConfig, LLMConfig

config = EngineConfig(
    storage_mode="normal",
    entity_types=["contract", "invoice", "party"],  # idempotent seeding; or EntityTypeConfig
    llm=LLMConfig(api_key="sk-...", model="qwen3.6-flash"),
    embedding=EmbeddingConfig(model="bge-large-en-v1.5"),
)
```

### 10.4 Production backends (MySQL + Elasticsearch)

```python
from aimlab.sag import DataEngine
from aimlab.sag.config import (
    ElasticsearchVectorConfig,
    EmbeddingConfig,
    EngineConfig,
    LLMConfig,
    RelationalConfig,
)

config = EngineConfig(
    storage_mode="normal",
    relational=RelationalConfig(
        provider="mysql", host="localhost", user="sag2", password="sag2", database="sag2"
    ),
    vector=ElasticsearchVectorConfig(hosts=["http://localhost:9200"]),
    llm=LLMConfig(api_key="sk-...", base_url="https://your-gateway/v1", model="qwen3.6-flash"),
    embedding=EmbeddingConfig(model="bge-large-en-v1.5"),
)

engine = DataEngine(config)
await engine.init_schema()  # production backends: explicit init once before start()
async with engine:
    ...
```

Single-database PostgreSQL (pgvector) / OceanBase configs are shown in
[Vector configs](#vector-configs-the-vectorconfig-discriminated-union).

### 10.5 Extraction options and atomic batches

```python
from aimlab.sag.pipeline import ExtractionLimits, ExtractionOptions

event_ref = await engine.extract(
    chunk_ref,
    ExtractionOptions(
        background="Preserve monetary values in their original currency.",
        guidance_rules=("Ignore headers and footers.",),
        limits=ExtractionLimits(
            max_events_per_chunk=20,
            min_entities_per_event=1,
            max_entities_per_event=20,
        ),
        max_retries=5,
        enable_parent_summary=True,
    ),
)
print(event_ref.event_count, event_ref.entity_count)
```

### 10.6 Search options orchestration

```python
from aimlab.sag.pipeline import (
    GraphSearchOptions,
    RankingOptions,
    SearchOptions,
    SearchOutputOptions,
)

options = SearchOptions(
    strategy="pruned_expand_llm",
    top_k=10,
    graph=GraphSearchOptions(enabled=True, max_hops=2),
    ranking=RankingOptions(rerank_threshold=0.6),
    output=SearchOutputOptions(return_graph=True),
)
result = await engine.search(SearchRequest(query=query, scope=scope, options=options))
if result.graph is not None:
    for node in result.graph.nodes:
        print(node.type, node.name or node.title)
```

### 10.7 Error handling

```python
from aimlab.sag.exceptions import SagError
from aimlab.sag.pipeline import SearchRequest

try:
    result = await engine.search(request)
except SagError as exc:
    print(f"search failed: {exc}")
```

### 10.8 Persisting events and reloading across processes

```python
import json
from aimlab.sag.pipeline import SearchScope

# extract stage: write a manifest
event_ref = await engine.extract(chunk_ref)
events = await engine.load_events(event_ref)
manifest = {
    "scope": SearchScope(
        data_source_ids=(event_ref.data_source_id,),
        source_ids=(event_ref.source_id,),
    ).model_dump(mode="json"),
    "events": [e.model_dump(mode="json") for e in events],
}
json.dump(manifest, open("extracted_events.json", "w"), ensure_ascii=False, indent=2)

# search stage: restore the scope from the manifest (same as examples/05_extract_and_search.py)
scope = SearchScope.model_validate(manifest["scope"])
```

The two-command CLI usage lives in `examples/05_extract_and_search.py`
(`extract article.md` and `search "..." --scope extracted_events.json`).
