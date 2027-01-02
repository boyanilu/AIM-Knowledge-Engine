# AIM Knowledge Engine changelog

## Unreleased

- Add [Milvus, Qdrant and Infinity](docs/search-backends.md) as opt-in
  vector providers with filtered cosine and lexical search, metadata scans,
  Arrow vector export, image storage and generation cleanup. Install the
  `remote` extra. Keep a single writer per deployment or coordinate writers
  across processes.
- Complete ParadeDB image and generation support. Fix literal queries,
  array membership, date ranges, empty disjunctions and explicit null
  updates on the PostgreSQL vector path. Pin `index_language` when sharing
  an index between sources that use different languages.
- Existing SQLite and LanceDB installations need no migration. For a new
  backend, build and check a separate destination. Roll back by restoring
  the previous configuration with its matching data and publication state.
- Skip the extra entity lookup for each graph expansion hop when the
  caller requests only ranked results. Expansion and ranking still run.
- Handle long file paths when deriving external IDs for database writes.
  Keep existing IDs for paths within the storage limit and preserve
  explicit identifiers.

## 0.1.5

- Reduce the work needed to count and export entities in published
  partitions. Large OceanBase exports could time out while checking each
  entity for a matching link. Linked-only exports now join the distinct
  identifiers of entities associated with visible events. Links no
  longer need a second check that their event has a link.
- Selection, publication boundaries, row order and the archive format stay
  the same. No migration or reindexing is required. Reinstall 0.1.4 to
  roll back.

## 0.1.4

- Convert the DM8 login timeout from seconds to milliseconds when opening
  a connection. The default now gives the driver 10,000 ms to log in.
  Positive sub-millisecond limits round up to 1 ms. This change applies
  to both metadata and engine connections created by AIM. It leaves SQL
  execution, stored data, and retrieval unchanged. No migration is required.
  Reinstall 0.1.3 to roll back, keeping in mind its shorter login timeout.

## 0.1.3

- Add optional DM8 and openGauss relational providers and a host-owned
  SQLAlchemy pool factory. Both providers work with the existing LanceDB
  vector store. Fresh deployments can use separate metadata and engine
  databases. Existing local stores keep their current configuration.
- Check DM8 tables and views using the active SQLAlchemy connection, avoiding
  repeated driver deprecation warnings during schema checks. Close the DM8
  session if driver initialization fails after login. Read DM8 indexes and
  constraints in batches per schema inspection, preserving key column order.
- Add exact native OceanBase vector search for small tenants and batch
  compatible writes. The default continues to build HNSW indexes. Switching
  the query setting preserves existing indexes and data. Bind query vectors
  as parameters to reuse SQL statements without caching the coordinates.
- Skip case conversion across chunk bodies when a literal search term
  contains only CJK ideographs and ASCII digits. Keep the existing case
  handling and wildcard escaping for other patterns.
- Let hosts batch concurrent OceanBase entity name searches within one
  request. Full-text scores, limits and tie ordering stay per partition.
- Skip entity ranking for absent names. Break tied openGauss entity names
  in the same byte order as SQLite, preserving case-insensitive matching.
- Verify both ends of an imported graph link with a primary key lookup
  on openGauss. This avoids a slow nested loop when optimizer
  statistics are missing immediately after a bulk load.
- Reuse a filtered set of event and parent IDs during recursive SQLite
  exports on SQLite 3.35 and later. Older versions keep the existing query.
- Keep the returned and stored timestamps identical when deletion or lease
  expiry updates an operation twice within one database clock tick.
- See [server databases](api.md#server-databases) for driver extras,
  compatibility modes and verification. To roll back, switch the code,
  dependencies and storage configuration together to the previous backup.

## 0.1.2

- **Publication and recovery** keep the last published text, counts, version
  and export together while a replacement is running. Retries retain their own
  attempt numbers. Superseding a failed operation preserves its first terminal
  error. Range deletion retires outstanding work and cleans up related records.
- **Import and extraction** preserve flat spreadsheet rows and cell locations,
  enforce token budgets for text and timed inputs, and validate record numbers,
  entity limits and event hierarchies. A partial refresh validates the selected
  chunks and keeps unselected evidence intact.
- **Search and readers** support document filters beyond 1,000 IDs. Scoped
  retrieval preserves eligible text without event matches, uses the configured
  ranking budgets with LiteLLM and stops outstanding work on cancellation.
  Rank-only LLM results now retain the original similarity for filtering.
  Published reads keep pagination, exact matching and table locations consistent.
- **Embeddings and storage** validate vector dimensions and cosine norms before
  reuse, enforce token limits on Unicode input and refresh image references on
  retry. Local startup can inspect existing relations without modifying them.
  Server-backed stores check the physical indexes they use for retrieval.
  Server initialization reports missing embedding widths before creating
  tables. Elasticsearch cleanup and rollback see recent writes even when
  automatic refresh is disabled.
- **Upgrade** stop writers and back up the database, vector indexes and
  attachments together. No schema migration is required from 0.1.1. Updated
  processing identities may cause an explicitly reprocessed source to be
  chunked or embedded again. Keep readers and writers on the same version.
  Finish pending work before switching if possible. Previously prepared
  extractions with matching settings can resume without new model calls.
  Earlier checkpoints may need a new operation.
  Upgrading cannot restore text or metadata overwritten by an interrupted
  0.1.1 write. Complete the original operation, reimport the source, or
  restore a backup. Reimport workbooks to recover previously omitted cells.
  For rollback, stop writers, restore the matching backup and reinstall 0.1.1.

## 0.1.1

- **Recovery** keeps an active lease when a duplicate delivery has expired.
  Cancellation releases the claimed attempt for retry. Rejected writes leave no
  new owner, and explicit provisioning rejects a range with pending cleanup.
  Concurrent first inputs on MySQL share the same data source manifest.
  Interrupted SQLite reads release cursors before cancellation propagates.
  Transient embedding and database failures keep their retry status.
- **Local storage** serializes concurrent LanceDB merges across processes.
  Rewriting a duplicated key repairs its extra copies. Insert-only batches report
  the IDs already present. Built-in vector stores reject ambiguous record IDs.
  SQLite activates WAL after schema validation. Custom LanceDB layouts own
  the cleanup of their generations.
- **Retrieval** preserves document and type restrictions in custom scope resolution.
  Large searches filter active input and generation pairs before ranking on all
  built-in stores. Elasticsearch uses native terms for large manifests.
  Vector recall and rebuild checks reject unusable float32 embeddings.
  Filtered nearest-neighbor searches rank eligible rows by exact distance on
  pgvector, ParadeDB and OceanBase. Unfiltered searches retain index support.
  PostgreSQL excludes null vectors from nearest neighbors and honors event filters.
  ParadeDB reports physical dimensions and OceanBase honors field projections.
  Elasticsearch checks exact ownership fields, stored projections and shard results.
- **Published reads** keep early published articles readable, break ordering ties
  by ID and count events at exact time boundaries. Negative page sizes are rejected.
- **Images** distinguish assets that share a display ID during fingerprint recovery.
  An Elasticsearch bulk response containing a permanent error stops batch retries.
- **Transfers** reject repeated keys, missing input IDs, deleted events and dangling
  chunk references. Replay compares timestamps at the destination column's precision.
  Cleanup of unpublished SQLite imports also works when foreign keys are off.
- **Connections** preserve spaces in SQL credentials and support optional model
  cleanup hooks. The OpenAI SDK minimum is 1.55.3 for compatibility with httpx 0.28.

Stop all local writers before switching versions. Check custom Elasticsearch
mappings against the [storage requirements](api.md#vector-storage).
Retry the affected writes to repair duplicate rows. No bulk migration is required
from 0.1.0. To roll back, stop writers and reinstall the previous package.

## 0.1.0

- **Custom adapters** must implement `insert_many`, `read_vector_batches` and
  `delete_partition`. Return the physical vector width from `validate_schema_object`
  when present. Use an `AdapterRegistry` per configuration and `EngineRuntime`
  to share clients, connection pools and concurrency limits.
- **Retrieval** adds `readers`, `DataEngine.recall_vectors` and `available_strategies`.
  Graph reads preserve deleted rows. [Chinese full-text search](docs/aim-compatibility.md#chinese-full-text-search)
  now requires LanceDB 0.34 or later for local stores.
- **Ingestion** retains per-chunk progress and retryable embedding failures.
  Untitled chunks reuse the content vector. Existing snapshots remain readable.
  Imports compare timestamps at the destination's precision and reject unpublished
  articles and out-of-scope parent events. Use `storage.pending_partition_delete`
  to resume interrupted cleanup.
- **Server backends** add TLS for MySQL-compatible connections and image indexes
  for Elasticsearch and OceanBase. Rebuild trial indexes before switching.
  [OceanBase](docs/oceanbase.md) preserves float32 values on older versions.
  PostgreSQL and OceanBase check vector widths before table creation or clearing.
  Null embeddings clear stale SQL vectors on retry. PostgreSQL retains declared
  columns when the first title vector is absent. Numeric arrays retain JSON types.

## 0.0.2

- Added text, image and joint embeddings with `qwen3-vl-embedding`.
- Added image search scoped to a data source and its published revisions.
  See [image index migration](docs/aim-compatibility.md#image-index-migration) for pgvector upgrades.

## 0.0.1

- Introduced the `aimlab-sag` distribution and `aimlab.sag` namespace.
  Existing stores keep their paths and formats.
- Preserved full-precision pgvector search for vectors wider than 2,000 dimensions.

## Upstream baseline

The first import, `fee55b4`, contains the original [zleap-sag 0.15.0](https://pypi.org/project/zleap-sag/0.15.0/#files)
source distribution and its changelog. Run `git diff fee55b4 -- src` to compare implementations.
The original metadata is archived in [PKG-INFO.upstream](PKG-INFO.upstream).

Source archive SHA-256 `3df4af4018f5b2dcf422a1d9c9734ef7f6c725e25c0c23e219700c27c397d0e9`.
