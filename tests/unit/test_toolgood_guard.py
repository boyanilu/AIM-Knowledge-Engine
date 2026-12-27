from __future__ import annotations

from aimlab.sag.config import GuardConfig
from aimlab.sag.guard import GuardLevel, GuardText
from aimlab.sag.guard.providers.toolgood import ToolgoodGuard, _load_keywords


def test_keyword_parser_handles_bom_comments_blanks_and_duplicates(tmp_path) -> None:
    path = tmp_path / "words.txt"
    path.write_text("\ufeffalpha\n\n# comment\nbeta\nalpha\n", encoding="utf-8")

    assert _load_keywords(path) == ["alpha", "beta"]


async def test_toolgood_guard_returns_aligned_verdicts_and_masked_text(tmp_path) -> None:
    path = tmp_path / "words.txt"
    path.write_text("restricted\n", encoding="utf-8")
    guard = ToolgoodGuard(GuardConfig(words_file=str(path)))

    await guard.warmup()
    verdicts = await guard.inspect(
        (
            GuardText(text="clean"),
            GuardText(text=None),
            GuardText(text="contains restricted content"),
        )
    )

    assert [item.level for item in verdicts] == [
        GuardLevel.PASS,
        GuardLevel.PASS,
        GuardLevel.BLOCK,
    ]
    assert verdicts[2].words == ("restricted",)
    assert verdicts[2].masked == "contains ********** content"
    assert verdicts[2].raw["hits"]
