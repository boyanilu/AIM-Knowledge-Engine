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

## Scope and results

- Supply at least one authorized data source in [SearchScope](src/aimlab/sag/pipeline/contracts.py).
  An empty `source_ids` tuple leaves every document in those data sources eligible.
  A custom creator resolver must preserve or narrow explicit document and source
  type filters. Clearing a supplied filter raises `invalid_search_scope_resolution`.
- Choose a [search profile](src/aimlab/sag/modules/search/profiles.py) and
  [output options](src/aimlab/sag/pipeline/options.py). Inspect `result.stats["strategy"]`
  for the requested and resolved strategies and any fallback reason.
  `include_ranked_candidates=True` shows up to 20 candidates before the final limit.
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
- Use `read_chunk`, `read_evidence`, `read_outline` and `read_graph` for
  [stored records](src/aimlab/sag/records.py) in the bound data source.
- Published [readers](src/aimlab/sag/readers/) reject negative limits. For
  entity context, the newest events by creation time come first. IDs break ties.
  Events at either endpoint of an inclusive timeline are counted.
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

For `document_configuration_digest`, both custom model adapters must return a
usable `reuse_identity()`. A missing identity raises `ServiceUnavailableError`
with component `model_identity`. The engine closes each temporary adapter when
it provides a synchronous or asynchronous `close` or `aclose` method.

When restoring a [partition](src/aimlab/sag/partitions.py), supply a nonempty
source ID for chunks and events. Exclude soft-deleted events and make sure every
chunk reference names a row in the import. Repeated keys in a replayed prefix
are rejected even when split across batches.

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

The [rebuild helpers](src/aimlab/sag/vector_rebuild.py) require normal storage
mode. Verification covers both chunk fields, both event fields, the entity
vector and the relation vector. A missing role fails verification even when
another field on the same record has the correct dimensions.

Keep the original and candidate LanceDB directories separate. Neither may
contain the other. In the default layout, pass the original configuration
with `data_dir/lancedb` to `discard_vector_generation`. Hosts with custom
layouts manage local directory retirement themselves.

For Elasticsearch, keep `_source` enabled for all declared fields. A first
write needs a known embedding width or at least one valid vector to establish
the mapping. After that, individual vector fields may be null. Searches and
refreshes report partial shard failures to the caller.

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
on LanceDB, pgvector, Elasticsearch or OceanBase. Its methods are synchronous.
Use a worker thread in async services.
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
