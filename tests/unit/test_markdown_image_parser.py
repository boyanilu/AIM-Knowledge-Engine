from __future__ import annotations

import re

from aimlab.sag.modules.load.chunking import MarkdownBlockParser, MarkdownInputNormalizer
from aimlab.sag.pipeline import markdown_image_references


def test_exclude_tracks_the_image_marker_inside_an_outer_link() -> None:
    markdown = "intro\r\n\r\n[![skip](a.png)](page) ![skip](b.png) [![keep](c.png)](page)"
    assert list(markdown_image_references(markdown, exclude=re.compile(r"!\[skip\]"))) == ["c.png"]


def _types(markdown: str, *, enabled: bool) -> list[str]:
    doc = MarkdownInputNormalizer().normalize(markdown)
    return [
        block.block_type.value
        for block in MarkdownBlockParser(parse_images=enabled).parse_blocks(doc)
    ]


def test_image_parsing_is_opt_in_to_preserve_text_only_behavior() -> None:
    markdown = "before\n\n![roadmap](./roadmap.png)\n\nafter"
    assert _types(markdown, enabled=False) == ["TEXT"]
    assert _types(markdown, enabled=True) == ["TEXT", "IMAGE", "TEXT"]


def test_image_block_keeps_heading_and_reference_metadata() -> None:
    markdown = "# Plan\n\n[![Q1](./q1.png)](https://example.com/detail)"
    doc = MarkdownInputNormalizer().normalize(markdown)
    blocks = MarkdownBlockParser(parse_images=True).parse_blocks(doc)
    image = next(block for block in blocks if block.block_type.value == "IMAGE")

    assert image.heading == "Plan"
    assert image.metadata == {
        "alt_text": "Q1",
        "image_src": "./q1.png",
        "link": "https://example.com/detail",
    }


def test_image_syntax_inside_code_table_and_formula_is_not_extracted() -> None:
    markdown = """# Samples

```md
![code](code.png)
```

| value |
| --- |
| ![table](table.png) |

<table>
  <tr><td>![html-table](html-table.png)</td></tr>
</table>

$$
![formula](formula.png)
$$

![real](real.png)
"""
    doc = MarkdownInputNormalizer().normalize(markdown)
    images = [
        block
        for block in MarkdownBlockParser(parse_images=True).parse_blocks(doc)
        if block.block_type.value == "IMAGE"
    ]

    assert len(images) == 1
    assert images[0].metadata["image_src"] == "real.png"


def test_consecutive_images_remain_distinct_blocks() -> None:
    assert _types("![a](a.png)\n![b](b.png)", enabled=True) == [
        "IMAGE",
        "TEXT",
        "IMAGE",
    ]


def test_image_destination_supports_parentheses_and_title() -> None:
    markdown = '![plot](images/plot(1).png "Quarterly plot")'
    doc = MarkdownInputNormalizer().normalize(markdown)
    blocks = MarkdownBlockParser(parse_images=True).parse_blocks(doc)

    assert len(blocks) == 1
    assert blocks[0].raw_content == markdown
    assert blocks[0].metadata == {
        "alt_text": "plot",
        "image_src": "images/plot(1).png",
        "link": None,
        "title": "Quarterly plot",
    }


def test_linked_image_supports_balanced_destinations() -> None:
    markdown = '[![plot](images/plot(1).png "Preview")](details/page(2))'
    doc = MarkdownInputNormalizer().normalize(markdown)
    blocks = MarkdownBlockParser(parse_images=True).parse_blocks(doc)

    assert len(blocks) == 1
    assert blocks[0].raw_content == markdown
    assert blocks[0].metadata["image_src"] == "images/plot(1).png"
    assert blocks[0].metadata["link"] == "details/page(2)"
    assert blocks[0].metadata["title"] == "Preview"


def test_angle_bracket_destination_supports_local_paths_with_spaces() -> None:
    markdown = "![diagram](<images/my diagram.png>)"
    doc = MarkdownInputNormalizer().normalize(markdown)
    blocks = MarkdownBlockParser(parse_images=True).parse_blocks(doc)

    assert len(blocks) == 1
    assert blocks[0].metadata["image_src"] == "images/my diagram.png"
