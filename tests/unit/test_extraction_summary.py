from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from aimlab.sag.modules.extract.config import ExtractConfig, ExtractionWritePlan
from aimlab.sag.modules.extract.extractor import EventExtractor
from aimlab.sag.modules.extract.summarizer import (
    ArticleSummary,
    SumyArticleSummarizer,
    _LocalTokenizer,
)
from aimlab.sag.pipeline import RelatedEventContextOptions


class _Session:
    def __init__(self, article) -> None:
        self.article = article

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        del exc_type, exc, tb
        return False

    async def get(self, model, source_id):
        del model
        return self.article if source_id == self.article.id else None

    async def commit(self) -> None:
        return None


class _SessionFactory:
    def __init__(self, article) -> None:
        self.article = article

    def __call__(self):
        return _Session(self.article)


class _Summarizer:
    def __init__(self) -> None:
        self.calls = 0

    async def summarize(self, text, *, language, source_version):
        self.calls += 1
        return ArticleSummary(
            text=f"{language}:{source_version}:{text[:8]}",
            algorithm="fake",
            algorithm_version="1",
            content_hash=hashlib.sha256(text.encode()).hexdigest(),
        )


def _config(source_version: str) -> ExtractConfig:
    return ExtractConfig(
        storage_mode="normal",
        write_plan=ExtractionWritePlan.from_storage_mode("normal"),
        data_source_id="ds",
        source_type="ARTICLE",
        source_id="article",
        source_version=source_version,
        chunk_ids=("chunk",),
        enable_article_summary=True,
        related_events=RelatedEventContextOptions(enabled=False),
    )


async def test_article_summary_is_cached_by_source_version() -> None:
    article = SimpleNamespace(
        id="article",
        content="第一版文章正文。",
        summary=None,
        extra_data={},
    )
    summarizer = _Summarizer()
    extractor = EventExtractor(
        prompt_manager=SimpleNamespace(language="zh"),
        session_factory=_SessionFactory(article),
        repositories=object(),
        embedding=object(),
        llm=object(),
        article_summarizer=summarizer,
    )

    first = await extractor._ensure_article_summary(_config("v1"))
    second = await extractor._ensure_article_summary(_config("v1"))

    assert first["article_summary_status"] == "generated"
    assert second["article_summary_status"] == "cached"
    assert summarizer.calls == 1

    article.content = "第二版文章正文。"
    third = await extractor._ensure_article_summary(_config("v2"))

    assert third["article_summary_status"] == "generated"
    assert summarizer.calls == 2
    assert article.extra_data["sag_summary"]["source_version"] == "v2"


async def test_sumy_adapter_is_deterministic_and_does_not_download(monkeypatch, capsys) -> None:
    pytest.importorskip("sumy.parsers.plaintext")
    import nltk

    monkeypatch.setattr(
        nltk,
        "download",
        lambda *args, **kwargs: pytest.fail("运行时不能下载 NLTK 资源"),
    )
    summarizer = SumyArticleSummarizer(output_sentences=2)
    text = "第一句话介绍公司。 第二句话介绍融资。 第三句话介绍产品。"

    first = await summarizer.summarize(text, language="zh", source_version="v1")
    second = await summarizer.summarize(text, language="zh", source_version="v1")

    assert first == second
    assert first.text
    assert capsys.readouterr().out == ""


def test_local_tokenizer_splits_chinese_sentences_without_spaces() -> None:
    sentences = _LocalTokenizer("zh").to_sentences("第一句话。第二句话！第三句话？")

    assert sentences == ("第一句话。", "第二句话！", "第三句话？")
