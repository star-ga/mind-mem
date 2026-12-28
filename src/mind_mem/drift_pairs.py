# Copyright 2026 STARGA, Inc.
"""Which decisions the drift scan compares, and how alike two of them are.

Up to :data:`MAX_PAIRS` pairs, each decision meets each other one. Above it the scan compares only pairs that share a
word, the rarest shared word first, and stops at the same limit. :class:`Pairs` says how many pairs were left out, so
the report of a scan can name the limit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import combinations

from .word_split import words

__all__ = ["MAX_PAIRS", "Pairs"]

#: The most pairs of decisions that one scan compares: each pair of up to 1,414 decisions.
MAX_PAIRS = 1_000_000


def _masks(sets: Sequence[set[str]]) -> list[int]:
    """Each set as one integer with a bit per member: the shared members of two sets are then one ``&``."""
    known = Counter(member for one in sets for member in one)
    bit = {member: at for at, (member, _count) in enumerate(known.most_common())}  # the common ones low: short integers
    masks = []
    for one in sets:
        raw = bytearray(len(bit) // 8 + 1)
        for member in one:
            raw[bit[member] >> 3] |= 1 << (bit[member] & 7)
        masks.append(int.from_bytes(raw, "little"))
    return masks


@dataclass
class Pairs:
    """The pairs of one scan over *texts*, whose features are *sets*."""

    texts: Sequence[str]
    sets: Sequence[set[str]]
    limit: int = field(default_factory=lambda: MAX_PAIRS)
    compared: int = field(default=0, init=False)

    @property
    def possible(self) -> int:
        return len(self.sets) * (len(self.sets) - 1) // 2

    def _near(self) -> Iterator[tuple[int, int]]:
        """The pairs that share a word, the rarest word first, each pair one time, at most :attr:`limit`."""
        holders: dict[str, list[int]] = {}
        for at, text in enumerate(self.texts):
            for word in set(words(text.lower())):
                holders.setdefault(word, []).append(at)
        shared = sorted({tuple(held) for held in holders.values() if len(held) > 1}, key=lambda held: (len(held), held))
        seen: set[int] = set()
        steps = 0
        for held in shared:
            for one, other in combinations(held, 2):
                steps += 1
                if steps > 4 * self.limit:  # the same pairs, met again by one more shared word
                    return
                key = one * len(self.sets) + other
                if key in seen:
                    continue
                if len(seen) >= self.limit:
                    return
                seen.add(key)
                yield one, other

    def alike(self, threshold: float) -> Iterator[tuple[int, int, float]]:
        """``(one, other, similarity)`` of each compared pair whose Jaccard similarity is at least *threshold*."""
        masks, sizes = _masks(self.sets), [len(one) for one in self.sets]
        chosen = combinations(range(len(masks)), 2) if self.possible <= self.limit else self._near()
        for one, other in chosen:
            self.compared += 1
            small, large = sizes[one], sizes[other]
            if small > large:
                small, large = large, small
            if not small or small < threshold * large:  # the similarity is at most small / large
                similarity = 0.0
            else:
                both = (masks[one] & masks[other]).bit_count()
                similarity = both / (small + large - both)
            if similarity >= threshold:
                yield one, other, similarity
