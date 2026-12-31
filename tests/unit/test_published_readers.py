"""Exercise the public read API on a real database with overlapping input IDs."""

from datetime import datetime, timedelta

import pytest
from sqlalchemy import func
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateTable

from aimlab.sag.db.models import (
    Article,
    Entity,
    EventEntity,
    SAGDataSourceManifest,
    SAGSourceManifest,
    SourceChunk,
    SourceEvent,
)
from aimlab.sag.exceptions import InvalidInputError
from aimlab.sag.modules.load.parser import MarkdownParser
from aimlab.sag.readers import ContentQueries, EventQueries, GraphQueries


@pytest.fixture
async def session():
    db = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with db.begin() as connection:
            for model in (
                SourceEvent,
                Entity,
                EventEntity,
                SourceChunk,
                Article,
                SAGDataSourceManifest,
                SAGSourceManifest,
            ):
                await connection.execute(CreateTable(model.__table__))
        async with async_sessionmaker(db, expire_on_commit=False)() as s:
            s.add_all(
                [
                    SAGDataSourceManifest(data_source_id="parked", active=False),
                    SAGSourceManifest(
                        data_source_id="a",
                        source_id="doc",
                        source_type="ARTICLE",
                        status="ready",
                        active_generation_id="g2",
                        operation_id="read",
                        fence_scope="test",
                        fence_token=1,
                    ),
                    Article(
                        id="doc",
                        data_source_id="a",
                        title="Document",
                        content="pending",
                        extra_data={"sag_pipeline": {"generation_id": "g1"}},
                    ),
                    Entity(
                        id="entity",
                        name="Topic",
                        normalized_name="topic",
                        type="topic",
                        entity_type_id="type",
                        data_source_id="a",
                    ),
                ]
            )
            for index, (partition, doc, generation, name) in enumerate(
                (
                    ("a", "doc", "g1", "stale"),
                    ("a", "doc", None, "masked"),
                    ("a", "doc", "g2", "head"),
                    ("a", "doc", "g2", "tail"),
                    ("a", "doc", "g2", "deleted"),
                    ("a", "other", "pending", "orphan"),
                    ("b", "other", None, "legacy"),
                    ("b", "doc", None, "different"),
                    ("parked", "doc", None, "parked"),
                )
            ):
                fields = {
                    "data_source_id": partition,
                    "source_id": doc,
                    "source_type": "ARTICLE",
                    "generation_id": generation,
                    "rank": index,
                }
                s.add(SourceChunk(id=f"c-{name}", content=f"100%_ {name}", **fields))
                s.add(
                    SourceEvent(
                        id=name,
                        title=name,
                        summary=name,
                        content=name,
                        chunk_id=f"c-{name}",
                        start_time=datetime(2024, 1, 1),
                        status="DELETED" if name == "deleted" else "COMPLETED",
                        **fields,
                    )
                )
                s.add(EventEntity(id=f"link-{name}", entity_id="entity", event_id=name, weight=1))
            await s.commit()
            yield s
    finally:
        await db.dispose()


@pytest.mark.parametrize(
    ("reference", "query"),
    [
        ("images/甲%20乙.png", "images/甲 乙.png"),
        ("images/甲%20乙.png", "images/甲%20乙.png"),
        ("images/甲 乙.png", "images/甲%20乙.png"),
        ("images/%E7%94%B2%20%E4%B9%99.png", "images/甲 乙.png"),
        ("./images/甲%20乙.png", "images/甲 乙.png"),
        ("doc.assets/images/甲%20乙.png", "doc.assets/images/甲 乙.png"),
    ],
)
async def test_image_references_prioritize_encoded_relative_paths(session, reference, query):
    head = await session.get(SourceChunk, "c-head")
    head.content = (
        "![other](elsewhere/images/甲%20乙.png) "
        "![case](Doc.assets/images/甲%20乙.png) "
        "![prefix](xdoc.assets/images/甲%20乙.png) "
        "![suffix](doc.assets/images/甲%20乙.png.bak)"
    )
    tail = await session.get(SourceChunk, "c-tail")
    tail.raw_content = f"![图]({reference})"
    await session.commit()
    content = ContentQueries(session, {"a": ("doc",)})
    rows = await content.image_references([query], limit=1)
    assert [row.id for row in rows] == ["c-tail"]


async def test_image_references_match_literal_html_paths_before_filename_fallbacks(session):
    head = await session.get(SourceChunk, "c-head")
    head.content = (
        '<img src="docXassets/images/figure11.png"><img src="doc.assets/images/figure[1]+.png.bak">'
    )
    tail = await session.get(SourceChunk, "c-tail")
    tail.content = "<IMG SRC='./doc.assets/images/figure[1]+.png'>"
    await session.commit()
    content = ContentQueries(session, {"a": ("doc",)})
    rows = await content.image_references(["doc.assets/images/figure[1]+.png"], limit=1)
    assert [row.id for row in rows] == ["c-tail"]


async def test_literal_locations_share_grep_scope_order_and_limit(session):
    reader = ContentQueries(session, {"a": ("doc",)})
    location = {
        "sheet_name": "cost",
        "table_index": 0,
        "cell_range": {"row_start": 2, "row_end": 5, "column_start": 2, "column_end": 6},
        "record_group_id": "record",
    }
    head = await session.get(SourceChunk, "c-head")
    head.extra_data = {"chunk_type": "TABLE", **location, "display_rows": [["private"]]}
    tail = await session.get(SourceChunk, "c-tail")
    tail.extra_data = {"chunk_type": "TEXT", "table_index": 3}
    await session.commit()

    plain = await reader.grep("100%_", limit=3)
    located = await reader.grep_with_locations("100%_", limit=3)
    assert [hit[:4] for hit in located] == plain
    assert all(len(hit) == 4 for hit in plain)
    assert [hit.id for hit in located] == ["c-head", "c-tail", "c-deleted"]
    assert [hit.metadata for hit in located] == [location, {}, {}]
    assert await reader.grep_with_locations("100%_", limit=1) == located[:1]
    assert await reader.grep_with_locations("100_X", limit=8) == []
    assert await reader.grep_with_locations("100%_", limit=0) == []
    with pytest.raises(InvalidInputError):
        await reader.grep_with_locations("100%_", limit=-1)


async def test_readers_enforce_partition_input_pairs_before_ranking(session):
    sources = {"a": ["doc", "other"], "b": ["other"], "parked": ["doc"]}
    content = ContentQueries(session, sources)
    graph = GraphQueries(session, sources)
    # Changes to the caller's allowlist must not expand an in-flight read.
    sources["b"].append("doc")
    hits = await content.grep("100%_", limit=8)
    assert {item.id for item in hits} == {"c-head", "c-tail", "c-deleted", "c-legacy"}
    assert await content.grep("100_X", limit=8) == []
    assert await content.chunk("c-stale") is None
    assert await content.article("doc") is None
    assert [
        row.id
        for row in await graph.candidates(
            chunks={"a": ["c-head"]},
            events={"a": ["stale"], "b": ["different"]},
            limit=1,
            per_chunk=1,
        )
    ] == ["head"]
    assert [
        row.event_id
        for row in await graph.associations(
            ["stale", "legacy", "deleted", "head", "parked"],
            limit=5,
        )
    ] == ["head"]
    assert (await graph.entities(limit=1))[0].heat == 2
    assert {row.title for row in await graph.context("entity", limit=8)} == {"head", "tail"}
    assert await ContentQueries(session, {"b": ()}).headings(limit=1) == []
    assert await EventQueries(session, {}).event("head") is None
    assert await EventQueries(session, {"A": ("doc",)}).event("head") is None
    assert await EventQueries(session, {"a": ("doc ",)}).event("head") is None
    assert await EventQueries(session, {"a": ("doc",)}).event("head ") is None
    with pytest.raises(InvalidInputError):
        ContentQueries(session, {"a": "doc"})


async def test_reads_follow_publication_changes_without_reviving_tombstones(session):
    scope = {"a": ("doc",)}
    events, content = EventQueries(session, scope), ContentQueries(session, scope)
    assert await events.event("deleted") is None
    assert (await events.overview(buckets=3, categories=2)).event_count == 2
    assert (await session.get(SourceEvent, "deleted")).status == "DELETED"
    assert [r.id for r in await content.section_headings(limit=None)] == [
        "c-head",
        "c-tail",
        "c-deleted",
    ]
    manifest = await session.get(SAGSourceManifest, ("a", "doc"))
    manifest.active_generation_id = "g1"
    await session.commit()
    assert await content.chunk("c-head") is None
    assert await content.article("doc") == "pending"
    assert [r.id for r in await content.section_headings(limit=None)] == ["c-stale"]
    assert (await events.event("stale")).title == "stale"
    manifest.status = "deleted"
    await session.commit()
    assert await content.article("doc") is None
    assert await content.section_headings(limit=None) == []
    assert await events.entity("entity") is None
    assert await events.event("masked") is None


@pytest.mark.parametrize("extra", [None, {"sag_pipeline": {"generation_id": ""}}])
async def test_early_article_is_visible_only_for_a_published_input(session, extra):
    content = ContentQueries(session, {"a": ("doc",)})
    article = await session.get(Article, "doc")
    manifest = await session.get(SAGSourceManifest, ("a", "doc"))
    article.extra_data = extra
    article.content = "early carrier"
    await session.flush()
    assert await content.article("doc") == "early carrier"
    assert await content.chunk("c-masked") is None
    manifest.active_generation_id = None
    await session.flush()
    assert await content.article("doc") is None
    manifest.active_generation_id = "g2"
    manifest.status = "deleted"
    await session.flush()
    assert await content.article("doc") is None


async def test_limited_reads_break_ties_by_id(session):
    # Tie every ordering key except ID, both within a document and across documents.
    stamp = datetime(2024, 1, 1)
    for doc, key in (("first", "z2"), ("first", "z1"), ("second", "a1")):
        fields = {
            "data_source_id": "a",
            "source_id": doc,
            "source_type": "ARTICLE",
            "created_time": stamp,
        }
        session.add(SourceChunk(id=f"c-{key}", content="match", **fields))
        session.add(SourceEvent(id=key, title=key, summary="", content="", **fields))
        session.add(
            EventEntity(id=f"edge-{key}", entity_id="entity", event_id=key, created_time=stamp)
        )
        await session.flush()

    scope = {"a": ("first", "second")}
    content, graph = ContentQueries(session, scope), GraphQueries(session, scope)
    assert (await content.headings(limit=1))[0].id == "c-a1"
    assert (await content.grep("match", limit=1))[0].id == "c-a1"
    assert (await graph.context("entity", limit=1))[0].title == "a1"
    assert (await graph.associations(["z2", "z1", "a1"], limit=1))[0].event_id == "a1"
    _, rows = await graph.events_by_input(limit=2)
    assert [row.id for row in rows] == ["a1", "z1"]


async def test_heading_pages_preserve_order_and_distinguish_repeated_sections(session):
    content = ContentQueries(session, {"a": ["long"]})
    article = "# Details\nOne.\n\n## Details\nTwo.\n\n## Details\nThree."
    parser = MarkdownParser(chunk_mode="heading_strict")
    chunks = await parser.parse_content_with_plan_async(article)
    rows = [
        SourceChunk(
            id=f"chunk-{i:03}",
            data_source_id="a",
            source_type="ARTICLE",
            source_id="long",
            rank=i // 2,
            heading=f"H{i}",
            content=f"# H{i}",
        )
        for i in range(301)
    ]
    for i, chunk in zip((297, 298, 300), chunks.source_chunks, strict=True):
        rows[i].heading = chunk.heading
        rows[i].raw_content = chunk.raw_content
        rows[i].references = [f"section-{i}"]
    rows[299].heading, rows[299].content = "Details", "Continuation."
    session.add_all(rows)
    await session.flush()

    first = await content.headings(limit=300)
    assert len(first) == 300 and first[0] == ("chunk-000", "H0", 0)
    assert await content.headings(limit=300, offset=300) == [("chunk-300", "Details", 150)]
    assert await content.headings(limit=300, offset=301) == []
    all_sections = await content.section_headings(limit=None)
    assert [row.id for row in all_sections] == [chunk.id for chunk in rows]
    assert await content.section_headings(limit=2, offset=299) == all_sections[-2:]
    assert [(r.heading, r.section_id, r.level) for r in all_sections[-4:]] == [
        ("Details", "section-297", 1),
        ("Details", "section-298", 2),
        ("Details", None, None),
        ("Details", "section-300", 2),
    ]
    assert (all_sections[0].section_id, all_sections[0].level) == ("chunk-000", 1)
    for read in (content.headings, content.section_headings):
        with pytest.raises(InvalidInputError, match="offset"):
            await read(limit=1, offset=-1)


async def test_entity_names_are_filtered_and_exact_matches_ranked_before_limit(session):
    graph = GraphQueries(session, {"a": ["doc"]})
    names = ["A-CAD", *(f"B{i:03}" for i in range(198)), "CAD", "École %_"]
    for i, name in enumerate(names):
        session.add(
            Entity(
                id=f"name-{i}",
                name=name,
                normalized_name=name.lower(),
                type="topic",
                entity_type_id="type",
                data_source_id="a",
            )
        )
        session.add(EventEntity(id=f"edge-{i}", entity_id=f"name-{i}", event_id="head"))
    session.add(EventEntity(id="edge-hot", entity_id="name-0", event_id="tail"))
    await session.flush()

    # The pre-existing Topic and A-CAD are both hotter than the exact match.
    assert (await graph.entities(limit=201))[-1].name == "CAD"
    assert (await graph.entities(limit=1, name="cad"))[0].name == "CAD"
    assert [row.name for row in await graph.entities(limit=3, name="cad")] == ["CAD", "A-CAD"]
    assert (await graph.entities(limit=1, name="éCOLE %_"))[0].name == "École %_"
    assert await graph.entities(limit=1, name="B%_") == []
    assert await graph.entities(limit=1, name="  ") == []
    assert await graph.entities(limit=1, name="CAD", types=["other"]) == []
    assert await GraphQueries(session, {"b": None}).entities(limit=1, name="CAD") == []
    # A name in the partition is not proof that it occurs in a permitted input.
    other = GraphQueries(session, {"a": ["unpublished"]})
    assert await other.entities(limit=1, name="CAD") == []
    assert await GraphQueries(session, {"a": ()}).entities(limit=1, name="CAD") == []


async def test_negative_limits_cannot_disable_sql_row_bounds(session):
    scope = {"a": None}
    content, graph = ContentQueries(session, scope), GraphQueries(session, scope)
    events = EventQueries(session, scope)
    for read, arguments in (
        (content.headings, {}),
        (content.section_headings, {}),
        (content.grep, {"pattern": "head"}),
        (content.image_references, {"paths": ["head"]}),
        (graph.candidates, {"chunks": {}, "events": {"a": ["head"]}, "per_chunk": 1}),
        (graph.events_by_input, {}),
        (graph.associations, {"event_ids": ["head"]}),
        (graph.entities, {}),
        (graph.context, {"entity_id": "entity"}),
        (events.events_for_entity, {"entity_id": "entity", "as_of": datetime(2099, 1, 1)}),
    ):
        with pytest.raises(InvalidInputError, match="limit"):
            await read(limit=-1, **arguments)


async def test_entity_interval_includes_sqlite_server_and_orm_times(session):
    start = datetime(2024, 1, 1)
    head = await session.get(SourceEvent, "head")
    head.start_time = None
    head.created_time = func.datetime("2024-01-01")
    await session.commit()

    events = EventQueries(session, {"a": None})
    total, rows = await events.events_for_entity(
        "entity", as_of=datetime(2099, 1, 1), limit=5, after=start, before=start
    )
    assert total == 2
    assert {row.event_id for row in rows} == {"head", "tail"}


async def test_mixed_sqlite_timestamp_spellings_share_one_timeline_position(session):
    # Both events occur at midnight. The server timestamp omits the .000000
    # suffix, but the earlier narrative rank and stronger link must still win.
    head = await session.get(SourceEvent, "head")
    head.start_time = None
    head.created_time = func.datetime("2024-01-01")
    (await session.get(EventEntity, "link-head")).weight = 2
    await session.flush()

    events = EventQueries(session, {"a": None})
    as_of = datetime(2099, 1, 1)
    first = await events.timeline(as_of=as_of, limit=1)
    assert [row.id for row in first.rows] == ["head"]
    second = await events.timeline(as_of=as_of, limit=1, boundary=(head.rank, "head"))
    assert (second.rows[0].id, second.first_ordinal) == ("tail", 1)
    back = await events.timeline(
        as_of=as_of, limit=1, older=False, boundary=(second.rows[0].rank, "tail")
    )
    assert (back.rows[0].id, back.first_ordinal) == ("head", 0)

    total, rows = await events.events_for_entity("entity", as_of=as_of, limit=1)
    assert (total, rows[0].event_id) == (2, "head")
    _, rows = await events.events_for_entity("entity", as_of=as_of, limit=1, boundary=(2, "head"))
    assert [row.event_id for row in rows] == ["tail"]


async def test_graph_sorts_mixed_sqlite_times_by_instant_then_id(session):
    graph = GraphQueries(session, {"a": ["doc"]})
    head = await session.get(SourceEvent, "head")
    tail = await session.get(SourceEvent, "tail")
    head.rank = tail.rank = 0
    head.created_time = func.datetime("2024-01-01")
    tail.created_time = datetime(2024, 1, 1)
    (await session.get(EventEntity, "link-head")).created_time = datetime(2024, 1, 1)
    (await session.get(EventEntity, "link-tail")).created_time = func.datetime("2024-01-01")
    await session.flush()
    assert (await graph.context("entity", limit=1))[0].title == "head"
    assert (await graph.events_by_input(limit=1))[1][0].id == "head"
    assert (await graph.associations(["head", "tail"], limit=1))[0].event_id == "head"

    tail.created_time = datetime(2024, 1, 1, microsecond=1)
    await session.flush()
    assert (await graph.context("entity", limit=1))[0].title == "tail"
    assert (await graph.events_by_input(limit=1))[1][0].id == "tail"


@pytest.mark.parametrize("minutes", [5, 60])
async def test_overview_week_supports_large_bucket_counts(session, minutes):
    first = datetime(2024, 1, 1)
    last = first + timedelta(days=7)
    (await session.get(SourceEvent, "tail")).start_time = last
    session.add(
        SourceEvent(
            id="boundary",
            data_source_id="a",
            source_id="doc",
            source_type="ARTICLE",
            generation_id="g2",
            title="boundary",
            summary="",
            content="",
            start_time=first + timedelta(minutes=128 * minutes),
        )
    )
    await session.flush()

    buckets = 7 * 24 * 60 // minutes
    stats = await EventQueries(session, {"a": None}).overview(buckets=buckets, categories=0)
    assert len(stats.time_buckets) == buckets
    assert stats.time_buckets[0].start == first and stats.time_buckets[-1].end == last
    assert sum(bucket.count for bucket in stats.time_buckets) == stats.event_count == 3
    occupied = [i for i, bucket in enumerate(stats.time_buckets) if bucket.count]
    assert occupied == [0, 128, buckets - 1]


async def test_overview_counts_sqlite_server_times_in_the_right_bucket(session):
    for name, second in (("head", 0), ("tail", 1)):
        row = await session.get(SourceEvent, name)
        row.start_time = None
        row.created_time = func.datetime("2024-01-01", f"+{second} seconds")
    session.add(
        SourceEvent(
            id="end",
            data_source_id="a",
            source_id="doc",
            source_type="ARTICLE",
            generation_id="g2",
            title="end",
            summary="",
            content="",
            start_time=datetime(2024, 1, 1, 0, 0, 2),
        )
    )
    await session.commit()

    stats = await EventQueries(session, {"a": None}).overview(buckets=2, categories=0)
    assert stats.event_count == 3
    assert [bucket.count for bucket in stats.time_buckets] == [1, 2]


@pytest.mark.parametrize("microseconds", [1, 1_000_001])
async def test_overview_preserves_endpoints_at_microsecond_precision(session, microseconds):
    end = datetime(2024, 1, 1) + timedelta(microseconds=microseconds)
    (await session.get(SourceEvent, "tail")).start_time = end
    await session.commit()

    stats = await EventQueries(session, {"a": None}).overview(buckets=8, categories=0)
    assert stats.time_buckets[-1].end == end
    assert [bucket.count for bucket in stats.time_buckets] == [1, 0, 0, 0, 0, 0, 0, 1]


async def test_timeline_and_neighbors_count_only_visible_pairs(session):
    events = EventQueries(session, {"a": None})
    as_of = datetime(2099, 1, 1)
    stats = await events.overview(buckets=4, categories=2)
    assert (stats.event_count, stats.entity_count, stats.relation_count) == (2, 1, 2)
    assert sum(b.count for b in stats.time_buckets) == 2
    head = await events.timeline(as_of=as_of, limit=1)
    assert (head.rows[0].id, head.total, head.first_ordinal, head.has_more) == ("head", 2, 0, True)
    tail = await events.timeline(as_of=as_of, limit=1, boundary=(head.rows[0].rank, "head"))
    assert (tail.rows[0].id, tail.first_ordinal, tail.has_more) == ("tail", 1, False)
    links = await events.entity_links(["stale", "head", "legacy"], as_of=as_of, per_event=1)
    assert [(link.event_id, link.entity_id) for link in links] == [("head", "entity")]
    total, rows = await events.events_for_entity("entity", as_of=as_of, limit=1)
    assert total == 2 and len(rows) == 1
    assert await events.entity_event_counts(["entity"], as_of=as_of) == {"entity": 2}


async def test_chunk_search_for_ideographs_and_digits_skips_casefold_without_losing_scope(session):
    reader = ContentQueries(session, {"a": ("doc",)})
    for chunk_id in ("c-tail", "c-stale", "c-different"):
        chunk = await session.get(SourceChunk, chunk_id)
        chunk.content = "泵站42ß甲 㐀2026阀"
    await session.flush()
    for value in ("泵站42", "42", "㐀2026阀", "甲"):
        assert [hit.id for hit in await reader.grep(value, limit=1)] == ["c-tail"]
        assert "aimlab_casefold" not in str(await reader._grep_query(value, 1))
    assert [hit.id for hit in await reader.grep("42SS甲", limit=1)] == ["c-tail"]
    for missing in ("泵站43", "42甲", "泵站%", "站_2"):
        assert not await reader.grep(missing, limit=1)


async def test_sqlite_grep_casefolds_unicode_before_limit_and_keeps_literals(session):
    text = r"ALPHA ÉCOLE ΔP Straße 100%_\path"
    for chunk_id in ("c-tail", "c-stale", "c-different"):
        row = await session.get(SourceChunk, chunk_id)
        row.content = text
    await session.flush()
    reader = ContentQueries(session, {"a": ("doc",)})
    for pattern in ("ALPHA", "alpha", "ÉCOLE", "école", "δp", "STRASSE", r"100%_\PATH"):
        assert [hit.id for hit in await reader.grep(pattern, limit=1)] == ["c-tail"]
    for pattern in ("ecole", "100__", "100%X", "100%_path"):
        assert await reader.grep(pattern, limit=5) == []
    assert await reader.grep("école", limit=0) == []
