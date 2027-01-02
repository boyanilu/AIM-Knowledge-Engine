# ParadeDB, Milvus, Qdrant and Infinity

These providers store the four graph and chunk collections and the image
collection. The relational store is independent. SQLite and LanceDB remain the
defaults. Select one vector provider per deployment, including all workers that
share a publication manifest.

## Choosing a backend

The table describes the tested builds and the indexes this revision requests.
A different server version may have different HTTP, extension or analyzer behavior.

| Provider | Tested service | Dense search | Lexical search |
| --- | --- | --- | --- |
| `paradedb` | PostgreSQL 19.0, `vector` 0.8.7 and `pg_search` 0.28.4 | pgvector cosine, exact for filters and for widths above 2,000 | Fielded BM25 with natural-language matching. Chinese uses Jieba. |
| `milvus` | Milvus 2.6.28 REST v2 | FLAT cosine | One BM25 function and sparse inverted index per searchable field |
| `qdrant` | Qdrant 1.21.0 REST | Named cosine vectors, server chooses full scan or HNSW | Field-weighted sparse vectors with server IDF |
| `infinity` | Infinity 0.7.4 HTTP | Exact cosine | Per-field BM25, Chinese or standard analyzer |

All four apply source, partition and publication constraints before ranking.
They expose [the vector adapter interface](../src/aimlab/sag/core/adapters/interfaces.py)
and [ImageIndex](../src/aimlab/sag/multimodal/index.py). Dense hits use
`(1 + cosine) / 2`. The image interface returns cosine distances. Text
scores depend on the analyzer, corpus, field boosts and server. Compare
ranks, recall and citations on the same queries before changing providers.

## Configuration

From this engine checkout, install `uv pip install -e ".[postgres]"` for
ParadeDB or `uv pip install -e ".[remote]"` for the HTTP services. The latter
uses HTTPX. Leave model and relational settings in the existing
[EngineConfig](../api.md#server-databases). Pass one of these objects as
`vector=`. Constructing these configurations does not contact the services.

```python
from aimlab.sag.config import (
    InfinityVectorConfig, MilvusVectorConfig, ParadeDBVectorConfig,
    PostgresConnectionConfig, QdrantVectorConfig,
)

parade = ParadeDBVectorConfig(
    connection=PostgresConnectionConfig(
        host="127.0.0.1", port=5432, database="search_trial",
        user="search_writer", password="replace-me",
    ),
    index_language="zh",
)
milvus = MilvusVectorConfig(url="http://127.0.0.1:19530", namespace="trial", index_language="zh")
qdrant = QdrantVectorConfig(url="http://127.0.0.1:6333", namespace="trial")
infinity = InfinityVectorConfig(url="http://127.0.0.1:23820", namespace="trial", index_language="zh")
```

For `EngineConfig.from_env()`, choose `SAG_VECTOR_PROVIDER` from the first
column. The following names apply to the engine directly. An application
embedding the engine may have its own configuration prefix.

| Provider | Required variables | Optional variables |
| --- | --- | --- |
| `paradedb` | `SAG_VECTOR_PARADEDB_HOST`, `_DATABASE`, `_USER` and `_PASSWORD` under the same prefix | `_PORT` (5432), `_INDEX_LANGUAGE` and PostgreSQL TLS options |
| `milvus` | `SAG_VECTOR_MILVUS_URL` | `_NAMESPACE`, `_TIMEOUT`, `_API_KEY`, `_INDEX_LANGUAGE` |
| `qdrant` | `SAG_VECTOR_QDRANT_URL` | `_NAMESPACE`, `_TIMEOUT`, `_API_KEY` |
| `infinity` | `SAG_VECTOR_INFINITY_URL` | `_NAMESPACE`, `_TIMEOUT`, `_INDEX_LANGUAGE` |

For example, `SAG_VECTOR_MILVUS_NAMESPACE=trial` makes Milvus use the
`trial` prefix. Each HTTP origin must contain only the scheme, host and
optional port. The timeout defaults to 30 seconds. Milvus uses a bearer
token and Qdrant an `api-key` header. Credentials require HTTPS except on
loopback. The client verifies certificates, ignores proxy environment variables
and does not follow redirects. Infinity has no configured authentication in
this adapter. Restrict access at the service or network boundary.

Use a fresh namespace matching `[a-z][a-z0-9_]{0,39}`. The default is `aim`.
HTTP collections use `<namespace>__<collection>`, or
`<namespace>_aim_vectors_<32 lowercase hex digits>__<collection>` on a rebuilt
generation. Names isolate objects logically. Separate deployments that need
access control should also use independent credentials and service permissions.

Choose an `index_language` of `zh` or `en` for ParadeDB, Milvus and Infinity
when different sources use different prompt languages. If omitted, the engine
language determines the analyzer. Keep the analyzer constant for the life of
the index. To change it, build a fresh index, republish and rerun the scope
and ranking checks.

## Service constraints

- **ParadeDB** needs both extensions installed in the selected database.
  Provision them on every generation database as well. A service role that
  manages generation databases needs the corresponding PostgreSQL permissions.
  Bare pgvector has different lexical capabilities. Existing trial indexes
  must match the tokenizer and vector schema. Build incompatible indexes in
  a separate database. See [ParadeDB matching functions](https://www.paradedb.com/docs/reference/operators-and-functions).
- **Milvus** uses the default database. Set
  [`proxy.maxVectorFieldNum`](https://milvus.io/docs/v2.6.x/configure_proxy.md)
  to at least five. Event rows use two dense and three BM25 fields. The
  test service uses eight. Each VARCHAR field, including the serialized
  scalar payload, must fit in 65,535 UTF-8 bytes. Oversized data fails the
  write. Keep records and batches within the server's request size limit.
- **Qdrant** requires [insert-only updates](https://qdrant.tech/documentation/manage-data/points/#update-mode)
  for `insert_many` (1.17+). Cosine indexing normalizes vectors, so the
  adapter keeps original float32 components separately for export and
  verification. Allow space for both. The sparse encoder uses CJK bigrams,
  single characters for single-character queries, hashed feature IDs, BM25
  term frequency (`k1=1.2`, `b=0.75`, fixed average field length 256) and
  Qdrant's IDF modifier. Different segmentation and hash collisions can
  change lexical results.
- **Infinity** uses `default_db` and the
  [HTTP interface](https://infiniflow.org/docs/http_api_reference). Use the
  HTTP port, including support for GET requests with JSON bodies. The adapter
  checks field types and indexes, preserves missing vectors and updates
  existing IDs individually. Punctuation-only input with no searchable tokens
  can produce an empty text result. Filtered HNSW in 0.7.4 returned repeated
  IDs with conflicting scores during testing. See also the upstream
  [HNSW merge fix](https://github.com/infiniflow/infinity/commit/6ea59ff9f6d255d339840b9fe32657f413c31b42).
  Dense queries request exact
  cosine with `ignore_index`, including on tables with an existing HNSW
  index. New tables only need scalar and full-text indexes. Plan for scan
  costs as the number of matching vectors grows.

## Operations and recovery

1. Start with an empty destination. Keep its SQL data, vector store, uploads
   and publication pointers together. Back up an existing installation before
   migrating. Selecting a provider does not copy any documents.
2. Grant one writer ownership of a deployment. In particular, Milvus and
   Infinity perform existence checks before writes. The per-collection lock
   coordinates threads in one process. Use a single writer process or an
   external lock for imports, merges, rebuilds and cleanup across processes.
3. Check every bulk receipt. Stop publication when any item fails, inspect
   uncertain writes by ID, retry safely and publish only after verification.
   A network timeout can leave a request accepted by the service. Use
   `read_vector_batches` to verify original vectors. For the three HTTP
   adapters, scalar sorting reads the full filtered set in pages. A small
   result limit by itself does not make that scan cheap.
4. Keep old generations until the new one passes text, graph, image, scope
   and restart checks. Only retire an inactive generation. To roll back,
   stop writers, restore the matching configuration and generation pointer,
   then reopen the old stores together.

## Repeatable integration tests

Use disposable, loopback-only test instances. Set `PYTHON_DOTENV_DISABLED=1`
and the selected `SAG_TEST_MILVUS_PORT`, `SAG_TEST_QDRANT_PORT` or
`SAG_TEST_INFINITY_PORT`. For ParadeDB use `SAG_TEST_PARADEDB_PORT`,
`SAG_TEST_PARADEDB_DATABASE`, `SAG_TEST_PARADEDB_USER` and
`SAG_TEST_PARADEDB_PASSWORD` for a dedicated database whose name ends in
`_test` or `_smoke`. Check the
[test database guard](../tests/integration/test_search_backends.py) before
provisioning. Unconfigured services skip their tests.

```sh
uv run --no-sync python -X utf8 -m pytest -q tests/integration/test_search_backends.py tests/integration/test_paradedb_retrieval.py
```

The tests create and retire synthetic collections or schemas. Image-specific
tests use [separate settings](../tests/integration/test_image_stores.py).
For release acceptance, also run the host's paired retrieval benchmark with
fixed vectors and identical published sources. The integration tests alone
cannot determine which backend retrieves the best evidence.
