"""Exercise physical LanceDB behavior without model requests or application dependencies."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pyarrow as pa
import pytest

from aimlab.sag.multimodal import ImageIndex
from aimlab.sag.multimodal.lance import (
    LanceImageStore,
    image_table_dimensions,
    image_table_schema,
)
from aimlab.sag.multimodal.types import (
    IMAGE_FIELDS,
    IMAGE_TABLE_NAME,
    ImageIndexDimensionMismatch,
    ImageIndexSchemaMismatch,
    ImageScope,
    publication_query,
)

_SOURCE = "book's source"
_PUBLICATION = "rev/+一"
_BOOK = ImageScope(publication=(_SOURCE, "doc", _PUBLICATION))


def _row(
    path="a.png", *, publication=_PUBLICATION, source=_SOURCE, directory="book.assets", **updates
):
    url = f"/images/{directory}/{path}"
    if publication:
        url += "?" + publication_query(publication)
    return {
        "id": f"doc:{path}",
        "source_id": source,
        "document_id": "doc",
        "assets_dir": directory,
        "image_path": path,
        "image_url": url,
        "input_fingerprint": "same",
        "vector": [1.0, 0.0],
        **updates,
    }


def test_probe_and_legacy_column_upgrade_are_non_destructive(tmp_path):
    path = tmp_path / "lancedb"
    store = LanceImageStore(path)
    assert ImageIndex.open_lance_table(path) is None
    assert store.dimensions(strict=True) is None
    assert not list(store.rows(_BOOK))
    assert not store.nearest(_BOOK, [1, 0], 1)
    store.merge(_BOOK, 2, [], replace=True, keep_urls=())
    assert not path.exists()

    schema = ImageIndex.lance_table_schema(2)
    legacy = schema.remove(schema.get_field_index("input_fingerprint"))
    db = ImageIndex.connect_lance(path)
    table = db.create_table(IMAGE_TABLE_NAME, schema=legacy)
    old = _row(publication=None)
    del old["input_fingerprint"]
    table.add([old])
    assert ImageIndex.lance_table_dimensions(ImageIndex.open_lance_table(path).schema) == 2
    assert store.dimensions(strict=True) == 2
    old_scope = ImageScope(publication=(_SOURCE, "doc", None))
    assert list(store.rows(old_scope, columns=("input_fingerprint",))) == [
        {"input_fingerprint": None}
    ]
    [hit] = store.nearest(old_scope, [1.0, 0.0], 1)
    assert hit["input_fingerprint"] is None and hit["_distance"] == 0
    assert not list(store.rows(_BOOK))
    with pytest.raises(ImageIndexDimensionMismatch) as mismatch:
        store.writable_table(image_table_schema(3))
    assert (mismatch.value.actual, mismatch.value.expected) == (2, 3)
    assert db.open_table(IMAGE_TABLE_NAME).schema == legacy

    store.merge(_BOOK, 2, [_row(vector=[0.0, 1.0])], replace=False, keep_urls=())
    assert db.open_table(IMAGE_TABLE_NAME).schema == schema
    assert next(store.rows(old_scope))["vector"] == [1.0, 0.0]
    assert next(store.rows(_BOOK))["vector"] == [0.0, 1.0]


def test_malformed_index_never_becomes_an_empty_database(tmp_path):
    dataset = tmp_path / f"{IMAGE_TABLE_NAME}.lance"
    dataset.mkdir()
    store = LanceImageStore(tmp_path)
    assert store.dimensions() is None
    with pytest.raises(ImageIndexSchemaMismatch):
        store.dimensions(strict=True)
    assert list(tmp_path.iterdir()) == [dataset]
    schema = image_table_schema(2)
    field = schema.get_field_index("vector")
    with pytest.raises(ImageIndexSchemaMismatch):
        image_table_dimensions(schema.set(field, pa.field("vector", pa.list_(pa.float64(), 2))))


def test_cosine_prefilter_intersects_sources_publications_and_asset_pairs(tmp_path):
    store = LanceImageStore(tmp_path)
    target = _row("a's.png", vector=[0.0, 1.0])
    store.writable_table(image_table_schema(2)).add(
        [
            _row("a's.png", source="other"),
            _row("a's.png", source=""),
            _row("a's.png", publication="parked"),
            _row("a's.png", directory="other.assets"),
            _row("a's.png", document_id="other"),
            target,
        ]
    )
    scope = ImageScope(
        source_ids=(_SOURCE, "other"),
        document_ids=("doc",),
        publications_by_source={_SOURCE: (_PUBLICATION,), "other": ("parked",)},
        assets=(("book.assets", "a's.png"), ("other.assets", "b.png")),
        row_ids=(target["id"],),
    )
    [hit] = store.nearest(scope, [1.0, 0.0], 1)
    assert set(hit) == {*IMAGE_FIELDS, "_distance"}
    assert hit["image_url"] == target["image_url"]
    assert hit["_distance"] == pytest.approx(1.0)
    assert list(store.rows(scope, columns=("image_url",))) == [{"image_url": target["image_url"]}]
    assert len(list(store.rows(ImageScope(), limit=2))) == 2
    for columns in ((), ("unknown",)):
        with pytest.raises(ValueError, match="projection"):
            list(store.rows(scope, columns=columns))
    for empty in (
        ImageScope(source_ids=()),
        ImageScope(source_ids=("",)),
        ImageScope(publications_by_source={"": (_PUBLICATION,)}),
        ImageScope(publications_by_source={}),
        ImageScope(publications_by_source={_SOURCE: ()}),
        ImageScope(document_ids=()),
        ImageScope(row_ids=()),
        ImageScope(assets=()),
    ):
        assert not store.nearest(empty, [1.0, 0.0], 1)
        assert not list(store.rows(empty))


def test_atomic_replace_guards_retained_assets_and_parked_publications(tmp_path):
    store = LanceImageStore(tmp_path)
    store.writable_table(image_table_schema(2)).add(
        [_row(), _row("stale.png"), _row(publication="parked")]
    )
    before = store.open_table().version
    with pytest.raises(ValueError, match="scope"):
        store.delete(ImageScope())
    with pytest.raises(ValueError, match="publication"):
        store.merge(ImageScope(), 2, [], replace=True, keep_urls=())
    with pytest.raises(ValueError):
        store.merge(_BOOK, 2, [_row(vector=[1e-90, 0])], replace=True, keep_urls=())
    assert store.open_table().version == before
    store.merge(_BOOK, 2, [_row("b.png")], replace=True, keep_urls=(_row()["image_url"],))
    assert store.open_table().version == before + 1
    assert {row["image_path"] for row in store.rows(_BOOK)} == {"a.png", "b.png"}
    store.delete(
        _BOOK, obsolete={("book.assets", "b.png"): "old", ("book.assets", "a.png"): "same"}
    )
    assert [row["image_path"] for row in store.rows(_BOOK)] == ["b.png"]
    store.delete(_BOOK, keep=(("other.assets", "b.png"), ("book.assets", "a.png")))
    [parked] = store.rows(ImageScope())
    assert parked["image_url"] == _row(publication="parked")["image_url"]


def test_concurrent_first_writers_preserve_both_documents(tmp_path):
    start = Barrier(2, timeout=15)

    def write(doc):
        store = LanceImageStore(tmp_path)
        start.wait()
        store.merge(
            ImageScope(publication=(_SOURCE, doc, _PUBLICATION)),
            2,
            [_row(document_id=doc)],
            replace=False,
            keep_urls=(),
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(write, ("left", "right")))
    rows = LanceImageStore(tmp_path).rows(ImageScope(), columns=("document_id",))
    assert sorted(row["document_id"] for row in rows) == ["left", "right"]


def test_concurrent_replays_merge_each_asset_once(tmp_path):
    # Exercise an existing table so the schema creation lock cannot mask the race.
    index = ImageIndex(LanceImageStore(tmp_path))
    index.merge((_SOURCE, "doc", "parked"), 2, [_row(publication="parked")])
    assets = [_row(f"{i}.png") for i in range(4)]
    start = Barrier(2, timeout=15)

    def write():
        writer = ImageIndex(LanceImageStore(tmp_path))
        start.wait()
        writer.merge(_BOOK.publication, 2, assets)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(write) for _ in range(2)]
        for future in futures:
            future.result()

    expected = {("book.assets", row["image_path"]): "same" for row in assets}
    assert not index.verify(_BOOK.publication, 2, expected)
    assert len(list(index.rows(ImageScope()))) == len(assets) + 1


def test_replay_repairs_only_duplicate_assets_in_the_batch(tmp_path):
    store = LanceImageStore(tmp_path)
    table = store.writable_table(image_table_schema(2))
    table.add(
        [
            _row(),
            _row(input_fingerprint="conflicting"),
            _row(directory="other.assets"),
            _row(publication="parked"),
        ]
    )
    fresh = _row(vector=[0.0, 1.0], input_fingerprint="fresh")
    ImageIndex(store).merge(_BOOK.publication, 2, [fresh, _row("new.png")])
    repaired = list(store.rows(_BOOK))
    assert len(repaired) == 3
    assert sorted(
        (row["assets_dir"], row["image_path"], row["vector"], row["input_fingerprint"])
        for row in repaired
    ) == [
        ("book.assets", "a.png", [0.0, 1.0], "fresh"),
        ("book.assets", "new.png", [1.0, 0.0], "same"),
        ("other.assets", "a.png", [1.0, 0.0], "same"),
    ]
    assert len(list(store.rows(ImageScope()))) == 4


def test_incremental_merge_changes_url_without_duplicating_or_pruning_assets(tmp_path):
    index = ImageIndex(LanceImageStore(tmp_path))
    target = _row()
    index.merge(_BOOK.publication, 2, [target, _row("b.png"), _row(directory="other.assets")])
    index.merge((_SOURCE, "doc", "parked"), 2, [_row(publication="parked")])
    key = ("book.assets", "a.png")
    moved = {**target, "image_url": "/new" + target["image_url"]}
    changed = {**moved, "input_fingerprint": "new", "vector": [0.0, 1.0]}
    for row in (moved, moved, changed):
        index.merge(_BOOK.publication, 2, [row])
        assert not index.verify(
            _BOOK.publication,
            2,
            {key: row["input_fingerprint"]},
            expected_urls={key: moved["image_url"]},
            batch=True,
        )
    rows = list(index.rows(ImageScope()))
    assert len(rows) == 4
    assert {row["image_url"] for row in rows} == {
        moved["image_url"],
        _row("b.png")["image_url"],
        _row(directory="other.assets")["image_url"],
        _row(publication="parked")["image_url"],
    }
    assert next(row for row in rows if row["image_url"] == moved["image_url"])["vector"] == [0, 1]


def test_lance_rejects_duplicate_assets_before_writing(tmp_path):
    store = LanceImageStore(tmp_path)
    with pytest.raises(ValueError, match="重复"):
        store.merge(_BOOK, 2, [_row(), _row()], replace=False, keep_urls=())
    assert store.open_table() is None
