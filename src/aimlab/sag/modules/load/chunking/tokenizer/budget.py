"""Fit rendered text to the tokenizer used to report final chunk sizes."""

from __future__ import annotations

from collections.abc import Callable, Iterator

from aimlab.sag.exceptions import InvalidInputError

from .estimator import TokenizerTokenEstimator


def fitting_prefix(length: int, fits: Callable[[int], bool]) -> int:
    """Find a verified prefix without repeatedly encoding an entire long input."""

    low, high = 0, min(1, length)
    while high and fits(high):
        low = high
        if high == length:
            return high
        high = min(length, 2 * high)
    while low + 1 < high:
        mid = (low + high) // 2
        if fits(mid):
            low = mid
        else:
            high = mid
    return low


def text_budget(max_tokens: int, overlap_tokens: int) -> int:
    # Leave room for a newline and at least one Unicode code point in a
    # byte-level tokenizer. Any excess overlap is trimmed against the final text.
    if not overlap_tokens:
        return max_tokens
    return min(max_tokens, max(4, max_tokens - overlap_tokens - 1))


def split_text(text: str, max_tokens: int, estimator: TokenizerTokenEstimator) -> Iterator[str]:
    """Split oversized plain text on character boundaries without decoding token IDs."""

    if estimator.estimate_tokens(text.strip() or text) <= max_tokens:
        yield text
        return
    start = 0

    def fits(length: int) -> bool:
        part = text[start : start + length]
        return estimator.estimate_tokens(part.strip() or part) <= max_tokens

    while start < len(text):
        length = fitting_prefix(len(text) - start, fits)
        if not length:
            raise InvalidInputError("单个字符超过分块词元预算")
        yield text[start : start + length]
        start += length
