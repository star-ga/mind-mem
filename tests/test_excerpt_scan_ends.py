# Copyright 2026 STARGA, Inc.
"""``excerpt_sources`` ends for every text and excerpt, and names each block an occurrence overlaps.

The scan steps from one occurrence of the excerpt to the next. It ends when no
further occurrence exists, also when the excerpt does not occur at all, occurs
once at the start, once later in the text, or several times. Each call runs on
its own thread with a time limit, so a scan that never ends fails the test
instead of stopping the run.
"""

from __future__ import annotations

import threading

import pytest

from mind_mem.derivation_sources import excerpt_sources

TEXT = "[D-20260101-001]\nStatement: alpha one\n\n[D-20260101-002]\nStatement: beta alpha\n\n[D-20260101-003]\nStatement: gamma\n"
CASES = (
    ("alpha", ("D-20260101-001", "D-20260101-002")),
    ("beta", ("D-20260101-002",)),
    ("gamma", ("D-20260101-003",)),
    ("[D-20260101-001]", ("D-20260101-001",)),
    ("absent text", ()),
    ("", ()),
)
LIMIT_S = 60.0


def _scan(text: str, excerpt: str) -> tuple[str, ...]:
    result: list[tuple[str, ...]] = []
    worker = threading.Thread(target=lambda: result.append(excerpt_sources(text, excerpt)), daemon=True)
    worker.start()
    worker.join(LIMIT_S)
    assert not worker.is_alive(), f"the scan for {excerpt!r} did not end within {LIMIT_S:.0f} s"
    assert result, "the scan raised"
    return result[0]


@pytest.mark.parametrize(("excerpt", "expected"), CASES, ids=[repr(c[0]) for c in CASES])
def test_the_scan_ends_and_names_each_block_an_occurrence_overlaps(excerpt: str, expected: tuple[str, ...]) -> None:
    assert _scan(TEXT, excerpt) == expected


def test_a_text_with_no_block_names_nothing_and_ends() -> None:
    assert _scan("alpha with no header\n", "alpha") == ()
