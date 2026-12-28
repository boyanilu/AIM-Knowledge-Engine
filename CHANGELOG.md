# AIM Knowledge Engine changelog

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
