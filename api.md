# Python API

Install [AIM Knowledge Engine](README.md#quick-start) as `aimlab-sag` and import
`aimlab.sag`. [DataEngine](src/aimlab/sag/engine.py) owns the storage connections.
Use it as an async context manager so the connections close on exit.

For custom backends, see [storage configuration](src/aimlab/sag/storage.py)
and [pipeline interfaces](src/aimlab/sag/pipeline/ports.py). When handling
[SagError](src/aimlab/sag/exceptions.py), inspect `code` and `retryable`.

To share clients and concurrency limits across sources, create one
[EngineRuntime](src/aimlab/sag/_shared_runtime.py) per configuration. Use
`async with runtime.bind(data_source_id) as engine` for each source and call
`await runtime.aclose()` after closing all handles.

## Server databases

Install the selected driver extra from the same engine revision. The default
local installation keeps SQLite and LanceDB. Use a separate empty database
or schema for each installation and for each incompatible vector width.

For [ParadeDB, Milvus, Qdrant and Infinity](docs/search-backends.md), pass
`ParadeDBVectorConfig`, `MilvusVectorConfig`, `QdrantVectorConfig` or
`InfinityVectorConfig` to `EngineConfig(vector=...)`. These providers store
both text and image vectors. Keep the analyzer stable with `index_language`
on ParadeDB, Milvus and Infinity. Qdrant uses a fixed sparse encoder.
Each HTTP deployment needs a separate collection namespace and coordinated
writes. The guide covers credentials, limitations and recovery.

| Relational provider | Extra | Server setup | Vector provider |
| --- | --- | --- | --- |
| `dm` | `dm` | DM8, case-sensitive database, UTF-8, ordinary application schema, port 5236 | `lancedb` |
| `opengauss` | `opengauss` | openGauss 7 with `DBCOMPATIBILITY = 'PG'`, port 5432 | `lancedb` |
| `oceanbase` | `mysql` | MySQL-mode tenant with vector and full-text support, port 2881 | `oceanbase` |

Set `SAG_RELATIONAL_PROVIDER`, `SAG_RELATIONAL_HOST`, `SAG_RELATIONAL_USER`,
`SAG_RELATIONAL_PASSWORD` and `SAG_RELATIONAL_DATABASE`. Override the default
port with `SAG_RELATIONAL_PORT`. For DM, use the schema name in the database
field. The driver checks the current schema on each new connection. Configure
DM SSL in the native driver. The generic TLS option is rejected on DM.
openGauss uses the async-gaussdb client and accepts the PostgreSQL TLS
options. The server must identify itself as openGauss in PG compatibility mode.

Set `SAG_VECTOR_PROVIDER=lancedb` and an isolated `SAG_VECTOR_LANCEDB_PATH`
for local vector storage. For native OceanBase set `SAG_VECTOR_PROVIDER=oceanbase`
and supply `SAG_VECTOR_OB_HOST`, `SAG_VECTOR_OB_PORT`, `SAG_VECTOR_OB_USER`,
`SAG_VECTOR_OB_PASSWORD` and `SAG_VECTOR_OB_DATABASE` independently. The
relation and vector pools may point to the same OceanBase database.

OceanBase defaults to `SAG_VECTOR_OB_INDEX_TYPE=hnsw`. To run on a smaller
tenant, set `exact` before provisioning. This skips the HNSW build and uses
exact cosine ranking on native vector columns. Filtered searches always use
exact ranking so excluded versions cannot take a candidate's place. Changing
this setting leaves existing indexes intact. Provision a fresh generation to
change the physical indexes. Size the tenant for the actual vector count and
width, including any parallel rebuild. Full-text indexes are still required
for lexical search.

When dispatching one search across concurrent source readers, a host may
wrap task creation and completion in
`with batch_oceanbase_entity_queries(concurrency=workers):` from
`aimlab.sag.storage`. Set `workers` to the smaller of the reader count
and the concurrency limit. Matching entity name queries with identical
connection settings share a full-text scan. Each partition retains its own
limit, scores and tie order. A full group starts immediately. Other groups
wait up to 50 ms. Use a separate context for each request. No queries are
shared outside the context or across distinct connection settings.

New native vector and image tables use `LOB_INROW_THRESHOLD=16384`. This
keeps a 2,560-dimensional float32 vector in the row on OceanBase 4.3.5 and
reduces I/O during filtered scans. New entity, event and association tables
also index 64-character prefixes of event and entity IDs. Comparisons still
check the complete ID byte for byte. Existing tables keep their layout.
To pick up both changes, rebuild into a fresh vector generation. A server
must support the table option to provision the new layout.

Call `await engine.init_schema()` to provision a new installation, then reopen
it through the usual async context manager. Host applications can use
`aimlab.sag.storage.create_relational_engine(config)` to open a separate
SQLAlchemy pool. The host owns its schema and must call `await pool.dispose()`.
Changing connection settings alone does not copy data. Back up the old
installation and verify an export and restore before switching.

For an offline integration check against **disposable loopback services** set
`SAG_CI_BACKEND` to the relational provider and set `SAG_CI_SQL_PORT`,
`SAG_CI_SQL_USER`, `SAG_CI_SQL_PASSWORD`, `SAG_CI_SQL_DATABASE`. Install the
selected extra with `dev`, then run
`uv run --no-sync python -m pytest tests/integration/test_ci_backends.py -k provision_write_restart_search_delete`.
This writes test data and checks publication, isolation, restart, text and
image search, and deletion using local model fixtures.

## Index and search a file

Set `SAG_STORAGE_MODE=normal`, `OPENAI_API_KEY`, `LLM_MODEL` and `EMBEDDING_MODEL`.
Use `SAG_DATA_DIR` to select an isolated directory. The default is `./.zleap/`.
[EngineConfig.from_env](src/aimlab/sag/config.py) also accepts an explicit
`env_file` path. Process variables take precedence. If the embedding service
uses a different endpoint, set both `EMBEDDING_BASE_URL` and `EMBEDDING_API_KEY`.
Otherwise missing values inherit the corresponding OpenAI settings.

Run this example from the repository root. It calls the embedding service.

```python
import asyncio
from pathlib import Path

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.pipeline import SearchOptions, SearchRequest, SearchScope


async def main():
    async with DataEngine(EngineConfig.from_env()) as engine:
        chunks = await engine.ingest(Path("examples/sample_article.md"))
        request = SearchRequest(
            query="Who led Acme's seed round?",
            scope=SearchScope(
                data_source_ids=(chunks.data_source_id,),
                source_ids=(chunks.source_id,),
            ),
            options=SearchOptions(strategy="vector", return_type="chunk", top_k=3),
        )
        result = await engine.search(request)
        for hit in result.chunks:
            print(hit.id, hit.content)


asyncio.run(main())
```

`ingest` runs `parse`, `chunk` and `index`. For event and entity retrieval,
call `await engine.extract(chunks)` before searching. The [full example](examples/01_quickstart.py)
uses `full_expand` and reads `result.events`.

Standalone `extract` treats a `ChunkSetRef` as the complete source. To refresh
specific chunks, pass a `PersistedChunkSelector` with their `chunk_ids` and
optionally `expected_chunk_version`. All requested IDs must match a single
source. A partial refresh replaces only those chunks' events and preserves
the source status. Cross-chunk parent summaries require a full refresh.
Standalone extractions may generate events concurrently. The engine commits
them in sequence within each data source because different documents can
share entity vectors. SQLite also coordinates processes using the same
local file. For a network database, standalone stages coordinate within
one event loop. Use managed operations for writes from multiple processes.
The first managed requests wait for any standalone rollback and can then
acquire their own input leases concurrently. Cancellation waits for pending
SQL writes, dispatched Elasticsearch writes and any required restoration of
relations and vectors.

Extraction limits count distinct entities by type and trimmed, lowercased
name. A single character is valid. If the provider request is split for
recovery, the combined events still share the original chunk's limit.
Within a workbook record group, each generated number must match its evidence
exactly or after rounding to the displayed decimal places. A retained child
of a rejected event moves to the closest retained ancestor or becomes a root.

## Parse and chunk sources

- For `FileSource` the default external ID is the file path. If the path
  exceeds the 191-character database limit, the engine uses `path-sha256:`
  followed by the SHA-256 hex digest of the UTF-8 path. It still reads the
  original file. To keep a stable identity across moves, set
  `SourceDescriptor.external_id` explicitly (up to 191 characters).
- For a `ConversationSource` or `RecordingSource` with only a locator, register
  a reader under `chat` or `recording` in `PipelineContext.source_readers`.
  `ParseOptions.reader` overrides the name. The reader must return the matching
  source or parsed type with nonblank units. Inline units take precedence.
- `ChunkOptions.max_tokens` bounds rendered text, including separators and
  overlap. Use `strategy="overlap"` for nonzero `overlap_tokens`. Repeated
  text comes from the preceding chunk's body and shrinks if needed to fit.
  `raw_content` excludes the repeated prefix. Images, code blocks, formulas
  and complete table rows stay intact and can exceed the budget. The
  `heading_strict` strategy preserves each heading region as a whole.
- A `time_window` starts at its first unit and includes starts exactly on the
  boundary. Recordings use relative `start_ms` when available and otherwise
  use timestamps. Undated units still respect the token budget.
- For a workbook supplied alongside Markdown, repeated headers can define
  records only when the projected ranges cover the sheet's business cells.
  Aligned flat tables keep their original ranges. Table search hits expose
  available `sheet_name`, zero-based `table_index`, inclusive one-based
  `cell_range` and optional `record_group_id` in `hit.metadata`. Scoped vector
  recall returns those fields in `hit.payload["extra_data"]`. Missing locations
  remain absent on older records.

## Scope and results

- Supply at least one authorized data source in [SearchScope](src/aimlab/sag/pipeline/contracts.py).
  An empty `source_ids` tuple leaves every document in those data sources eligible.
  Explicit document lists can exceed 1,000 IDs. The entire filter applies before
  ranking and the final `top_k` limit.
  A custom creator resolver must preserve or narrow explicit document and source
  type filters. Clearing a supplied filter raises `invalid_search_scope_resolution`.
- Choose a [search profile](src/aimlab/sag/modules/search/profiles.py) and
  [output options](src/aimlab/sag/pipeline/options.py). Inspect `result.stats["strategy"]`
  for the requested and resolved strategies and any fallback reason.
  `include_ranked_candidates=True` shows up to 20 candidates before the final limit.
- RRF hits keep the reciprocal rank sum in `hit.score`. For events and their
  chunks, `hit.metadata["score_source"] == "rrf"` identifies this scale.
  When an LLM selects by rank alone, `hit.score` remains `None` and
  `hit.metadata["score_source"] == "llm"` identifies the model order.
  For both kinds of ranking, `vector_score` gives the winning event's query similarity
  when available, on the engine's `(1 + cosine) / 2` scale. Direct chunk
  supplements retain their own vector score and
  `recall_channel="query_chunk_fallback"`.
- For production graph expansion, `events_per_hop` caps the total number of
  new events after deduplication. Higher similarity wins and IDs break ties.
- With `pruned_expand_llm`, set `selection.enabled=True` to apply
  `selection.custom_prompt` in the ranking call. `selection.max_candidates`
  bounds its input. Selection requires LLM ranking and a profile that supports
  it. The built-in ranker rejects requests for selection rationales.
  `ranking.timeout_seconds` bounds the whole model call. With
  `on_timeout="fallback_to_score"`, a timeout restores the vector order and
  sets `stats["ranking"]["fallback_reason"]` to `"ranking_timeout"`.
- Inspect [available_strategies](src/aimlab/sag/strategies.py) with the running
  `engine.resources.vector` and configured `jev` and `rerank` flags. An empty
  tuple for a strategy means its default chunk search has all required capabilities.
- For scoped vector recall, pass a string or vector to `engine.recall_vectors`
  with `sources={data_source_id: allowed_source_ids}`. Here `()` allows no
  documents and `None` allows all visible documents in that source.
  Lite storage omits chunk embeddings. Use `return_type="event"` in that mode.
  A nonempty chunk request is rejected before calling the embedding service.
- For stable pages, call `search_page` with [SearchPageRequest](src/aimlab/sag/queries.py).
  Resume with `cursor=page.next_cursor` and `cursor_request=request` until the cursor is empty.
- Clients can read `SearchScope.MAX_DATA_SOURCES` and `SearchRequest.MAX_QUERY_CHARACTERS`
  for the limits on distinct data source IDs and trimmed query length in Unicode code points.
  Each page includes only the routes to its own hits. `page.total` counts
  hits across the full snapshot.
- Use `read_chunk`, `read_evidence`, `read_outline` and `read_graph` for
  [stored records](src/aimlab/sag/records.py) in the bound data source.
  `source_state` distinguishes recordings from chats. Outline counts and
  pages include only entries with a title and a nonblank summary or body.
  A blank summary falls back to the body.
  Evidence and graph reads preserve explicit zero association weights.
- Published [readers](src/aimlab/sag/readers/) reject negative limits. For
  entity context, the newest events by creation time come first. IDs break ties.
  Events at either endpoint of an inclusive timeline are counted.
- `GraphQueries.entities(name=..., limit=...)` matches literal names without
  regard to case. Exact matches precede substrings, then heat determines rank.
- `ContentQueries.grep` treats `%`, `_` and backslashes literally and returns
  four fields in each `TextHit`. Use `grep_with_locations(pattern, limit=...)`
  for the same matches in the same order. Each `LocatedTextHit` adds a fifth
  field, `metadata`, containing the available table coordinates or an empty
  dictionary. SQLite applies Unicode case folding before the limit.
- `ContentQueries.headings(limit=..., offset=...)` returns chunks in rank and
  ID order. For a complete outline from one publication, use
  `section_headings(limit=None)`. A recognized opening Markdown heading has a
  section ID and level. Continuation chunks leave both fields empty.
- Search captures the active input and generation together. Both must match
  before ranking. Elasticsearch uses indexed terms even for large manifests.
  Keep source and generation IDs as scalar keywords with exact matching.

## Durable operations

For jobs that must survive a restart, bind `DataEngine(config, data_source_id=...)`
and use `process_source`, `delete_source` or `delete_data_source` with the matching
[operation request](src/aimlab/sag/operations.py).
Persist the operation ID, idempotency key and request digest. Check
`get_operation_status(operation_id)` before retrying the same request.
An expired duplicate delivery leaves a running lease intact. After cancellation,
retry a failed attempt only when its receipt marks it retryable. If a range
deletion is pending, resume it before calling `ensure_data_source` to recreate
the owner. An early provisioning attempt raises `ResourceBusyError`.
The [recovery tests](tests/integration/test_input_isolation_recovery.py) show how
to resume interrupted work without duplicating writes.

Before upgrading, finish outstanding work where possible. For built-in
embeddings, an older input-isolated operation already at `extract_prepared`
or `extracted` can finish with the previous formatter identity if every other
runtime setting and the stored extraction inputs still match. This path
excludes explicit reuse options. Earlier checkpoints or a changed runtime
may require a new operation. New work always uses the current token budget.

After a source enters the managed lifecycle, use `process_source` for all
subsequent writes, including recreation after deletion. Direct `ingest`,
`index` and `extract` cannot modify a managed source. A managed
replacement leaves the previous body, version, counts and export visible until
publication. `create_only` and `reuse_if_same` compare against the published
input. With a matching published receipt and unchanged processing settings,
`reuse_if_same` returns the published generation and its original chunk IDs.
An interrupted operation may resume its own candidate.

If vector compensation after the first direct index remains incomplete,
`source_state` reports `cleanup_pending`. Retry the same input and index options
when the error is marked retryable. A successful rollback leaves no input.

Each lease claim has its own attempt number. Range deletion retires outstanding
deliveries, including unclaimed operations. An irreversible failure retains
its original cause and timestamp. When a later command takes over its fence,
`OperationResult.superseded_by` identifies that command. A fresh deletion of
an already deleted source returns `existed=False`, while replaying the original
operation returns its recorded result.

For `document_configuration_digest`, both custom model adapters must return a
usable `reuse_identity()`. A missing identity raises `ServiceUnavailableError`
with component `model_identity`. The engine closes each temporary adapter when
it provides a synchronous or asynchronous `close` or `aclose` method.

When restoring a [partition](src/aimlab/sag/partitions.py), supply a nonempty
source ID for chunks and events. Exclude soft-deleted events and make sure every
chunk reference names a row in the import. Repeated keys in a replayed prefix
are rejected even when split across batches.

## Read-only startup check

Call `aimlab.sag.storage.inspect_existing_relations(connection, storage_mode="normal")`
on a synchronous SQLAlchemy connection inside a read transaction. The result
lists missing tables in `missing_tables` and version, column and constraint
differences in `schema_diffs`. An incompatible or indeterminate storage mode
raises a storage error. The check uses the same contract as engine startup
and leaves the schema untouched. Check vector indexes separately with
`inspect_lancedb_indexes` for a local workspace.

## Vector storage

Use a nonempty `VectorRecord.id`. Any `id` or `_id` in the payload must agree
with it. These names are reserved in vector fields. For `insert_many`, pass unique IDs and check
both `succeeded_ids` and `failed_items` on the returned receipt. On local LanceDB
an upsert keeps the last value for each repeated ID in a batch. Replaying a write
also collapses older duplicate rows for the rewritten keys. The file lock covers
writers sharing a local directory. Remote object stores need external coordination.

On pgvector, ParadeDB and OceanBase, filtered nearest-neighbor queries rank
the eligible rows by exact cosine distance. This keeps excluded records from
using up the result limit. Filters that admit most rows can increase latency.
Unfiltered searches can still use a compatible HNSW index.

`aimlab.sag.storage.valid_cosine_vector(vector, dimensions)` checks that a list
or tuple has the expected width and remains finite and nonzero at float32
precision. Pass `None` to skip the width check. Vector rebuild verification
uses the physical schema when the configured width is absent.

The engine applies this check to generated embeddings and cached vectors.
An invalid vector from an earlier source revision is a cache miss. A corrupt
checkpoint for the current operation fails validation. A failed optional
heading can be omitted, but a failed body embedding prevents publication.

For native text inputs, use `chunk_embedding_inputs`, `event_embedding_inputs`
and `relation_embedding_input` from `aimlab.sag.pipeline`. Chunk headings and
bodies are separate inputs. Include `NATIVE_EMBEDDING_INPUT_VERSION` in a
host's cache identity. For the built-in text budget, apply
`aimlab.sag.core.adapters.truncate_for_embedding(text, max_tokens)` before
hashing each input and record `embedding_formatter_version()` from the same
module. This version identifies the truncation rule and tokenizer. With a
positive limit the engine targets 90% of the limit using `cl100k_base` and
keeps complete UTF-8 characters. When the vocabulary is unavailable it
uses a conservative UTF-8 byte budget.

The [rebuild helpers](src/aimlab/sag/vector_rebuild.py) require normal storage
mode. Verification covers both chunk fields, both event fields, the entity
vector and the relation vector. A missing role fails verification even when
another field on the same record has the correct dimensions.

Keep the original and candidate LanceDB directories separate. Neither may
contain the other. In the default layout, pass the original configuration
with `data_dir/lancedb` to `discard_vector_generation`. Hosts with custom
layouts manage local directory retirement themselves.

When provisioning server indexes with `DataEngine.init_schema()`, set
`embedding.schema_dimensions` (`EMBEDDING_SCHEMA_DIMENSIONS`) to the vector
width returned by your model. Missing widths are reported before table
creation. Existing complete indexes and local LanceDB can be opened without
that setting. The request parameter `request_dimensions` is independent.

For Elasticsearch, keep `_source` enabled for all declared fields. Direct
adapter writes need a known width or at least one valid vector to establish
the mapping. After that, individual vector fields may be null. Before taking
a rollback snapshot or looking up document routing for deletion, the engine
refreshes the affected index. Searches and refreshes report partial shard
failures to the caller.

In `read_vector_batches`, use vector column names for both `fields` and
`required_fields`. The latter omits rows with nulls in the named columns.
Server adapters preserve a consistent Arrow type for each declared vector
throughout a read. If the first batch is all null and the width is unknown,
the stream uses variable-length float32 lists.

## Images

For Markdown image descriptions, configure a vision model and pass a `Path` or
`FileSource`. Keep images under the document directory and use relative links
such as `images/pump.png`. Windows drive letters and `file:` URLs produce
`unsupported_image_source`. See the [image reader tests](tests/unit/test_image_fetcher.py).
Parsing can succeed even when an image fails. Check `status` and `error_code`
in the image block's [`metadata["image_enrichment"]`](src/aimlab/sag/modules/load/images/analyzer.py).

For image retrieval, write vectors explicitly with [ImageIndex](src/aimlab/sag/multimodal/index.py)
on LanceDB, pgvector, Elasticsearch, OceanBase, ParadeDB, Milvus, Qdrant or
Infinity. Its methods are synchronous.
Use a worker thread in async services.
Within a publication, `ImageIndex.merge` identifies an asset by its directory
and relative image path. A retry can update its URL, fingerprint and vector.
Other images remain available unless you pass `replace=True` to replace the
publication. Use `keep` to retain unchanged assets during replacement.
With a multimodal model such as `qwen3-vl-embedding`, search by text, image or both.

```python
from aimlab.sag import DataEngine


async def find_diagrams(config, source_id, allowed_publications, png):
    async with DataEngine(config, data_source_id=source_id) as engine:
        vector = await engine.embed(text="pump", image=png, mime_type="image/png")
        return await engine.search_images(vector, publications=tuple(allowed_publications))
```

An empty publication tuple returns no matches. Omitting `publications` searches
all revisions in the bound data source. See the [write and search example](tests/unit/test_multimodal_engine.py).
