# Copyright 2026 STARGA, Inc.
"""When a one-digit word of a question names a thing and when it only counts.

"phase 3 gateway" names a phase, "give me 3 facts" counts. The question alone does not say which, but a block does: the
digit of a name stands beside the same neighbour word there. So the full-text index is asked for the digit with its
neighbour, as a phrase. The walk without an index asks for each word alone: there the phrase found one name less.
"""

from __future__ import annotations

from itertools import pairwise

from ._recall_constants import _STOPWORDS
from .word_split import runs

__all__ = ["digit_neighbours"]

Pairs = frozenset[tuple[str, str]]


def _is_digit(word: str) -> bool:
    return len(word) == 1 and word.isdigit()


def digit_neighbours(question: str) -> dict[str, Pairs]:
    """One-digit word of *question* -> the pairs of raw words that it makes there with a neighbour.

    Empty for a question with no such word, and for one that holds nothing else.
    """
    spoken = runs(question.lower())
    if not any(map(_is_digit, spoken)) or all(_is_digit(word) or word in _STOPWORDS for word in spoken):
        return {}
    found: dict[str, set[tuple[str, str]]] = {word: set() for word in spoken if _is_digit(word)}
    content = [word for word in spoken if word not in _STOPWORDS]  # as the words of a block are kept: "5 May 2026" is 5, 2026
    for pair in (*pairwise(spoken), *pairwise(content)):
        for word, other in (pair, pair[::-1]):
            if word in found and other not in _STOPWORDS:
                found[word].add(pair)
    return {word: frozenset(pairs) for word, pairs in found.items()}
