# Copyright 2026 STARGA, Inc.
"""``--max-transcripts`` counts the transcripts that bring something new.

A finished transcript takes no place of the limit, so each run goes on where
the one before it stopped. Up to 5.0.7 the limit cut the list first: with more
transcripts than the limit, every run read the same first ones.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator

from .sealed_text import text_of

_DIGEST = re.compile(r"^TranscriptHash: ([0-9a-f]{16})\s*$", re.MULTILINE)


class TranscriptLimit:
    """The places of one run. With *limit* 0 there is no limit, and nothing is read."""

    def __init__(self, workspace: str, limit: int) -> None:
        self._workspace, self._left = workspace, limit
        self.on = limit > 0
        self.note = f", at most {limit} new one(s) in this run" if self.on else ""
        self.read = 0
        self._done = _summarised(workspace) if self.on else frozenset()

    def over(self, transcripts: list[str]) -> Iterator[str]:
        """The *transcripts* one by one, as long as a place is free."""
        for path in transcripts:
            if self.on and self._left <= 0:
                return
            yield path

    def finished(self, digest: str) -> bool:
        """True when a summary of these exact bytes is stored, of any day; every other transcript counts as read."""
        done = digest in self._done
        self.read += not done
        return done

    def count(self, landed: bool, signals: list[dict], dry_run: bool) -> None:
        """Take a place for a transcript that landed something, or for one that would (*dry_run*)."""
        if self.on and (landed or (dry_run and self._holds_new(signals))):
            self._left -= 1

    def _holds_new(self, signals: list[dict]) -> bool:
        from .capture import _hash_index, signal_key
        from .secret_text import scrubbed

        try:
            held = _hash_index(text_of(os.path.join(self._workspace, "intelligence", "SIGNALS.md")))
        except FileNotFoundError:
            return False  # with no signal file nothing lands
        return any(signal_key(scrubbed(sig)) not in held for sig in signals)


def _summarised(workspace: str) -> frozenset[str]:
    """The digest of every transcript that has a stored summary."""
    folder = os.path.join(workspace, "summaries", "daily")
    names = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    return frozenset(d for name in names if name.endswith(".md") for d in _DIGEST.findall(text_of(os.path.join(folder, name))))
