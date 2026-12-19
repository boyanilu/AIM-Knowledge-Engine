# Migrating to the explicit five-stage pipeline

The pipeline no longer passes data through hidden `DataEngine` state.

Before:

```python
await engine.ingest("doc.md")
await engine.extract()
result = await engine.search("question", strategy="multi", top_k=5)
```

Now:

```python
from zleap.sag.pipeline import SearchOptions, SearchRequest, SearchScope

chunk_ref = await engine.ingest("doc.md")
event_ref = await engine.extract(chunk_ref)
result = await engine.search(
    SearchRequest(
        query="question",
        scope=SearchScope(
            data_source_ids=(event_ref.data_source_id,),
            source_ids=(event_ref.source_id,),
        ),
        options=SearchOptions(strategy="full_expand", top_k=5, return_type="event"),
    )
)
```

For independent stages, call `parse(SourceInput)`, `chunk(ParsedSource)`,
`index(ChunkSet, SourceDescriptor)`, `extract(ref_or_selector)`, and `search(request)`.
`ChunkSetRef` and `EventSetRef` can be serialized with `model_dump_json()` and restored in a
different process with `model_validate_json()`.
Pass a restored `EventSetRef` to `await engine.load_events(event_ref)` to reload portable
`EventDetail` records without exposing relational ORM objects.

The host remains responsible for task scheduling and permission-to-scope resolution. Durable
mutations must use `process_source`, `delete_source`, or `delete_data_source` with an
`OperationContext`; SAG then owns the database fence, lease, checkpoint, generation switch, and
exact terminal replay. Hosts must not recreate those states in a compatibility adapter.

## Search profiles and options

Search strategy names and the untyped parameter bag are replaced:

| Old | New |
|---|---|
| `atomic` | `atomic` |
| `multi` | `full_expand` |
| `multi1` | removed |
| `hopllm` | removed — 多跳用 `full_expand` + `graph.max_hops` |
| `multi_es`, `mode="precise"` | `pruned_expand_llm` |
| `multi_es`, `mode="fast"` | `pruned_expand_rff` |

`SearchOptions.strategy` is required. Top-level `max_hops`, `return_graph`, and
`strategy_options` are removed in favor of typed fields:

```python
from zleap.sag.pipeline import (
    GraphSearchOptions,
    SearchOptions,
    SearchOutputOptions,
)

options = SearchOptions(
    strategy="pruned_expand_llm",
    graph=GraphSearchOptions(enabled=True, max_hops=2),
    output=SearchOutputOptions(return_graph=True),
)
```

The three production baselines use the same bounded production executor:
`pruned_expand_llm` applies LLM ranking, `pruned_expand_rerank` applies the configured Rerank
provider, and `pruned_expand_rff` applies deterministic RRF. Content filtering and forbidden-word
policy are no longer part of `SearchRequest`; hosts may apply independent moderation before or
after Search.

The built-in catalog now has explicit Vector, Atomic, Benchmark, and Production Executors. The
Production Executor runs direct Event-vector and Entity lexical/vector recall, then uses bounded
graph expansion and the selected ranking method. Every executor is built from engine-owned
repositories, model clients, and session resources. A host may replace a complete algorithm
through the engine-local registry; profiles never fall through to an old generic dispatcher.

## Extract options

`ExtractionOptions(strategy="default", strategy_options={...})` has been replaced by the
single `sag_extract` strategy and typed fields:

```python
from zleap.sag.pipeline import ExtractionLimits, ExtractionOptions

options = ExtractionOptions(
    strategy="sag_extract",
    custom_prompt="Extract one independently readable fact per event.",
    background="This source contains due-diligence material.",
    guidance_rules=("Keep company legal names.",),
    limits=ExtractionLimits(
        max_events_per_chunk=20,
        min_entities_per_event=1,
        max_entities_per_event=20,
    ),
    max_retries=5,
)
event_ref = await engine.extract(chunk_ref, options)
```

Unknown fields, `strategy_options`, `test_mode`, and request-level vector switches now fail
validation. Runtime entity types move to `EngineConfig.entity_types`; embedding dimensions
are configured independently through `EngineConfig.embedding.schema_dimensions`
(storage schema and returned-vector validation) and `request_dimensions`
(the API request parameter, omitted when unset). The former `dimensions` field
and `EMBEDDING_DIMENSIONS` environment variable are no longer supported. Replace
them with `EMBEDDING_SCHEMA_DIMENSIONS` and, only when the API requires it,
`EMBEDDING_REQUEST_DIMENSIONS`.

`max_retries=5` means five content-repair retries after the initial generation, for at most six
generations per Chunk. Network, timeout, and rate-limit retries are configured separately on
the LLM client.

Extract no longer returns partial persisted results. All Chunks must pass before the source is
replaced. If one Chunk exhausts its retries, `ExtractionBatchFailure` contains the failed Chunk
IDs and attempt counts, Saver is not called, and the previous events, parent event, and vectors
remain unchanged.

Article summaries are optional:

```bash
pip install "zleap-sag[summary]"
```

`enable_article_summary=True` lazily uses Sumy for text/article sources and caches by
`source_version`. It does not download NLTK resources at runtime. Parent summaries use the same
canonical event schema and are generated before the atomic commit. Parent input is reduced in the
fixed order `content → summary → title → drop`; the first, last, and HIGH-priority events are
protected, and an insufficient budget fails the batch instead of producing a misleading parent.

`storage_mode` now owns the complete Extract write manifest. Request-level Event/Entity/relation
vector switches have been removed. Both modes use the same four formal collections. Normal
matches LOCAL and writes every embedding. Lite matches SAAS: Entity and SourceChunk metadata are
still written, while Entity, Event-title, and SourceChunk embeddings are omitted; Event-content
embeddings remain enabled, and EventEntity embeddings are truncated to 128 dimensions for both
write and query. Neither mode writes the relational `event_entity_embedding` byte table. A
configured embedding dimension below 128 is rejected before Extract invokes the LLM. If the
embedding dimension is not configured, model-dependent collections are created lazily from the
first returned vector rather than being precreated with a guessed dimension. Lite does not support
the `vector` search profile because it intentionally omits SourceChunk embeddings. Lite also does
not support `atomic` or `full_expand`, because those profiles require Entity-vector and
Event-title-vector recall, which Lite does not write. Use Normal mode for those profiles.

SAG only validates and manages the tables declared by schema v4; unrelated host tables are left
untouched. Existing non-empty databases still need an explicit `sag_schema_meta` mode marker;
`start()` does not guess `normal` or `lite` from shared relation/vector structures.

## Host integration contract

The host adapter only translates authorized host values into public SAG contracts:

| Host responsibility | Package contract |
|---|---|
| Stable job identity and retry | `OperationContext` with operation/idempotency/digest/fence/owner fields |
| Published inline content | `ProcessSourceRequest` with caller-owned data-source/source IDs |
| Document or namespace removal | `DeleteSourceRequest` / `DeleteDataSourceRequest` |
| Uncertain response recovery | `get_operation_status(operation_id)` and exact terminal replay |
| Authorized retrieval scope | `SearchScope` with non-empty data-source IDs and optional source/type/time filters |
| Stable pagination | `SearchPageRequest` with request-bound signed cursor and revision validation |
| Progress and metrics | public observer events with bounded enum attributes |

The host retains users, permissions, jobs, source documents, and publication truth. SAG retains
derived relations/vectors, operation state, fences, generations, cursors, deletion checkpoints,
and cleanup debt. A failed process never activates a partial generation, and a failed delete
remains hidden and resumable.
