# OceanBase vector and full-text indexes

Use OceanBase in MySQL mode with `aimlab-sag[mysql]`. Start with a separate
database and run `await engine.init_schema()` before opening it. For an existing
trial, follow the [upgrade and rollback steps](aim-compatibility.md#upgrading-from-002).

## Version checks

Use `OB_VERSION()` because `VERSION()` can include a MySQL compatibility prefix.
Inspect the logical columns of a table that exists in your deployment.

```sql
SELECT OB_VERSION();
SHOW INDEX FROM event_vectors_wide;
SHOW CREATE TABLE event_vectors_wide;
```

| Tested CE versions | Cosine search | Vector exports and rebuilds |
| --- | --- | --- |
| 4.3.3.0, 4.3.3.1, 4.3.4.1 | Exact distance when cosine HNSW is unavailable. Widths above 2,000 have extra restrictions. | Read each component in two parts. |
| 4.3.5.0 | Cosine indexes supported. | Keep the compatibility read path because `ARRAY_MAP` is unavailable. |
| 4.3.5.1, 4.3.5.6 | Cosine indexes supported. | Project components as `DOUBLE`. |

These checks covered 4, 2,560 and 4,096 dimensions. Index availability depends
on column width, tenant memory and index status. The engine checks the indexed
column, visibility and usability on restart. It names new indexes `v_<column>`
and logs creation failures. Missing indexes use exact distance.

Filtered queries use exact distance so that unpublished rows cannot consume
the nearest-neighbor limit. Unfiltered queries use `APPROXIMATE` when the
column has a usable cosine index. For large scopes, measure filtered query
latency with a representative distribution of visible records.

Direct `VECTOR` text output retains only six significant digits. The compatibility
path reconstructs float32 values on the client, increasing transfer costs for wide
vectors. Ordinary nearest-neighbor queries operate on the stored column.

## Bulk imports on small tenants

Check the target tenant while running a representative import. On a small
OceanBase CE 4.3.5 tenant, write throttling can delay a vector batch long
enough to hit the query timeout. Check both MemStore usage and the tenant's
write limits when error 4012 occurs. Other slow statements can also time out.

```sql
SELECT TENANT_ID, ACTIVE_SPAN, MEMSTORE_USED, MEMSTORE_LIMIT, FREEZE_TRIGGER, FREEZE_CNT
FROM oceanbase.GV$OB_MEMSTORE;
SHOW PARAMETERS LIKE 'writing_throttling_trigger_percentage';
SHOW VARIABLES LIKE 'ob_query_timeout';
```

Check that compaction is keeping up and the tenant has space for the import.
If write pressure persists, pause competing imports and ask the administrator
to review the tenant's memory and disk capacity. Resume from the last verified
checkpoint once there is headroom. The engine leaves tenant settings and
compaction scheduling to the administrator. See [OceanBase's guidance on
write throttling](https://docs.oceanbase.com/oceanbase-database/V4.3.5-before-you-begin-with-oceanbase).

## Lexical search

In normal mode, 4.3.5.1 (BP1) and later validate seven single-column NGRAM(2)
indexes at startup. Earlier versions support vector search only.

| Table | Required text fields |
| --- | --- |
| Entities | `name`, `normalized_name` |
| Events | `title`, `summary`, `content` |
| Chunks | `heading`, `content` |

Check `Capability.LEXICAL_SEARCH` in `engine.resources.vector.capabilities` after
startup. A missing index, wrong tokenizer, incorrect token length or unusable
index requires rebuilding the affected trial store. Configure JEV separately.

Two-character tokens can miss a single Han character. Short ASCII words and
model numbers with hyphens or underscores also use word boundaries, so `oil`
does not match `boiler`. Each field applies the same scope and takes
`offset + limit` candidates. Results use the best weighted score per record
and break ties by ID. Check `EXPLAIN` for a text retrieval scan per field.
