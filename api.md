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
- For stable pages, call `search_page` with [SearchPageRequest](src/aimlab/sag/queries.py).
  Resume with `cursor=page.next_cursor` and `cursor_request=request` until the cursor is empty.
- Use `read_chunk`, `read_evidence`, `read_outline` and `read_graph` for
  [stored records](src/aimlab/sag/records.py) in the bound data source.

## Durable operations

For jobs that must survive a restart, bind `DataEngine(config, data_source_id=...)`
and use `process_source`, `delete_source` or `delete_data_source` with the matching
[operation request](src/aimlab/sag/operations.py).
Persist the operation ID, idempotency key and request digest. Check
`get_operation_status(operation_id)` before retrying the same request.
The [recovery tests](tests/integration/test_input_isolation_recovery.py) show how
to resume interrupted work without duplicating writes.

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
