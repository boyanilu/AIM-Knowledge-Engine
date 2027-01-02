# AIM Knowledge Base compatibility

Current AIM releases pin the PyPI distribution by version and SHA-256. Older
versions may use a source archive pinned by commit. Desktop uses the API lock.
Both DSH embedded environments have their own locks. Keep all three pins
aligned. DSH local mode calls the AIM API. Product and plugin versions are independent.

| AIM revision | Distribution | Engine revision |
| --- | --- | --- |
| `v0.0.7` | `zleap-sag 0.15.0` | Upstream release |
| `a39d574` | `aimlab-sag 0.0.1` | `81624d1` |
| `0e144aa` | `aimlab-sag 0.0.2` | `1ea1a00` |
| [`60267d0`](https://github.com/boyanilu/AIM-Knowledge-Base/pull/94) | `aimlab-sag 0.1.0` | `1b80ba4` |
| [`1bfa34e`](https://github.com/boyanilu/AIM-Knowledge-Base/pull/96) | `aimlab-sag 0.1.1` | `35b61c7` |

Use the selected AIM revision's lock files for the exact deployment. For a pin
change, also verify the installed package and DSH startup handshake.

## Public API

From 0.1.0, bump the minor version for incompatible changes during the 0.x
series. Document migrations in the [changelog](../CHANGELOG.md). Compatible
additions and fixes increment the patch version.

- `aimlab.sag`, `config`, `exceptions` and `operations` expose the engine, shared runtime, configuration, errors and receipts.
- `core.adapters`, `storage`, `pipeline` and `multimodal` expose backend protocols, storage, pipeline contracts and image indexes.
- `readers`, `partitions` and `vector_rebuild` cover published reads, snapshot transfers and resumable rebuilds. Use `document_configuration_digest` to identify document processing settings.

Check downstream imports before moving internals. Private members, ORM tables
and physical indexes may change independently of the public API.

## Test a candidate

Use the paired engine and AIM worktrees. Check each path, branch and commit with
`git worktree list`. For the install test, export the selected AIM commit into
a disposable directory with `git archive`. Leave existing environments, locks
and knowledge bases untouched.

1. In the engine worktree, run `uv build --no-sources` to build a wheel from the source distribution.
2. In the exported AIM copy's `apps/api`, run `uv lock --check` and
   `uv sync --frozen --python 3.12 --extra dev`. Add `--extra postgres` for PostgreSQL.
3. Stay in that directory. Set the shell variables `ENGINE_ROOT` and `WHEEL`
   to the absolute paths of the engine worktree and the wheel from step 1.
   [check_install.py](../scripts/check_install.py) verifies package files,
   metadata, licenses and AIM imports. It also writes a temporary store,
   reopens it, checks scoped recall and deletes the test partition without model calls.

```sh
uv pip install --no-deps --reinstall "$WHEEL"
uv pip check
uv run --no-sync python -I "$ENGINE_ROOT/scripts/check_install.py" --aim-api .
```

Run `tests/test_dependency_policy.py` immediately after the frozen sync in
step 2. It verifies the published PyPI package, including the absence of
`direct_url.json`. A wheel installed from a local file records that file
as its origin. Run the affected AIM behavior tests after step 3 with
`--no-sync` so uv uses the candidate.

```sh
uv run --no-sync python -X utf8 -m pytest -q tests/test_source_version_engine.py tests/test_jev_engine_integration.py tests/test_knowledge_bundle_images.py tests/test_document_durable_processing.py tests/test_spreadsheet_ingestion.py
```

For a dependency change, also test the updated AIM lock. The [CI constraints](../tests/aim-constraints.txt)
cover engine dependencies, PostgreSQL drivers and PyArrow. Refresh their source commit
when those pins change.

## Storage and retrieval

- Test old data, interrupted writes, repeated requests, source isolation and result order.
  Compare retries against the committed receipt from `get_operation_status`.
- [CI](../.github/workflows/ci.yml) sets `SAG_UPSTREAM_WHEEL` to the official
  `zleap-sag 0.15.0` wheel. The [upgrade test](../tests/integration/test_wheel_upgrade.py)
  verifies its hash and uses it in a separate process to create the old store.
  Set `SAG_UPGRADE_PG_PORT` only for the disposable pgvector instance described in CI.
- Bare pgvector lacks BM25. A plan that needs lexical entity recall may require
  a vector fallback. Check the requested and effective strategies and fallback
  reason. Vectors wider than 2,000 dimensions use full-precision exact search.
- Elasticsearch and [OceanBase](oceanbase.md) support the four AIM modes below
  when lexical search is available. JEV also needs a ranking endpoint.
- [ParadeDB, Milvus, Qdrant and Infinity](search-backends.md) provide lexical
  recall, dense search, image storage and independent generation destinations.
  Test source and publication filters, nullable vectors, ranked evidence,
  exports and scoped cleanup against the selected deployment. Use the paired
  AIM checkout for these providers until its published dependency includes
  the same features. Keep the default local store and existing data untouched.

| AIM setting | Engine strategy |
| --- | --- |
| `vector` | `vector` |
| `multi` | `full_expand` |
| `multi_es_fast` | `pruned_expand_rff` |
| `multi_jev` | `pruned_expand_jev` |

## Upgrading from 0.0.2

Stop API, worker and embedded writers. Back up the database, vectors and
attachments together. Keep old trial Elasticsearch and OceanBase stores for
rollback. Rebuild in a fresh store and verify text and image retrieval before
switching. Update custom adapters as described in the [0.1.0 notes](../CHANGELOG.md#010).

### Chinese full-text search

Avoid running different engine versions against the same index. Rankings can change.

- **LanceDB 0.34 or later** rebuilds each legacy full-text index with ICU on
  first search of that column. This can slow the first query on a large table.
  Later searches reuse the index and existing vectors. ICU matches words, so
  single characters or fragments may miss. The old engine can reopen the store.
  Restore the backup to recover the previous ranking.
- **Elasticsearch** uses the `cjk` analyzer for queries with consecutive Han characters
  and the `standard` subfield for other queries, including a single character or
  model number. Allow space for both indexes. Legacy mappings fail validation.
  Build and verify a new index before switching. Keep the old one for rollback.

### Legacy MySQL graph indexes

`DataEngine.init_schema()` adds missing graph indexes after validation.
`start()` leaves them unchanged. SQLite and PostgreSQL also get two timeline
expression indexes. On MySQL 8.0, older AIM expression indexes can cause error
3751 when an event has a null start time. Inspect the database before upgrading.

```sql
SELECT DATABASE(), VERSION();
SELECT INDEX_NAME, SEQ_IN_INDEX, COLUMN_NAME, EXPRESSION, NON_UNIQUE, INDEX_TYPE
FROM INFORMATION_SCHEMA.STATISTICS
WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'source_event'
  AND INDEX_NAME IN ('idx_universe_event_effective_timeline',
                     'idx_universe_event_category_effective_timeline')
ORDER BY INDEX_NAME, SEQ_IN_INDEX;
SHOW CREATE TABLE source_event;
```

Check the origin and definition of each non-unique BTREE index. The expression
`COALESCE(start_time, created_time)` has a null `COLUMN_NAME`.

| Legacy index | Key order |
| --- | --- |
| `idx_universe_event_effective_timeline` | `data_source_id`, expression, `id` |
| `idx_universe_event_category_effective_timeline` | `data_source_id`, `category`, expression, `id` |

Leave unknown or different definitions in place.

If an old AIM index matches, test on a copy first. Stop writers and back up the
data and definitions. Have a database administrator remove only confirmed legacy
indexes during maintenance. MySQL index DDL commits implicitly. Repeat the checks,
write an event with a null start time and verify timeline reads. An older AIM
release may recreate the indexes on rollback.

### Image index migration

LanceDB can open the existing image table directly. For pgvector, AIM copies
the active generation's LanceDB image table before resuming work.

Standalone callers use `ImageIndex.open(config.vector).migrate_lance(lance_dir)`
with the directory containing `document_images.lance`. Run this before creating
the destination table. An existing table, even an empty one, skips the copy.
The [transactional migration](../tests/integration/test_postgres_images.py)
reuses vectors without model calls. Later writes go only to the selected backend.

## Rollback

Restore the matching AIM code, dependency manifests and locks, then run
`uv sync --frozen` with the original extras. Restore a matching data backup if
the storage format or active backend changed.
