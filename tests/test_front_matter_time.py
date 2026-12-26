# Copyright 2026 STARGA, Inc.
"""A front matter header that never closes costs about the time of a normal note of the same size."""

from __future__ import annotations

import time
from typing import Callable

import pytest

from mind_mem.agent_bridge import _parse_frontmatter
from mind_mem.compiled_truth import parse_truth_page

NEWLINES = 64000
_OPEN = "---\n" + "\n" * NEWLINES
_HEAD = "---\nentity_id: PRJ-x\nentity_type: project\nlast_compiled: 2026-01-01\nversion: 1\n"


def _fastest(action: Callable[[], object]) -> float:
    best = float("inf")
    for _ in range(3):
        started = time.perf_counter()
        action()
        best = min(best, time.perf_counter() - started)
    return best


def _refused(text: str) -> None:
    with pytest.raises(ValueError):
        parse_truth_page(text)


def test_a_vault_note_that_never_closes_its_header_is_read_in_linear_time() -> None:
    normal = "---\n" + "key: value\n" * (NEWLINES // 11) + "---\nbody\n"
    assert _parse_frontmatter(normal)[1] == "body\n"
    assert _parse_frontmatter(_OPEN) == ({}, _OPEN)

    assert _fastest(lambda: _parse_frontmatter(_OPEN)) < 20 * _fastest(lambda: _parse_frontmatter(normal))


def test_a_truth_page_that_never_closes_its_header_is_refused_in_linear_time() -> None:
    normal = _HEAD + "note: value\n" * (NEWLINES // 12) + "---\n## Current Understanding\n\nx\n"
    assert parse_truth_page(normal).entity_id == "PRJ-x"

    assert _fastest(lambda: _refused(_OPEN)) < 20 * _fastest(lambda: parse_truth_page(normal))


@pytest.mark.parametrize("gap", ["", "\n", "\n\n"])
def test_blank_lines_around_the_header_keys_parse_as_before(gap: str) -> None:
    text = f"---  \n{gap}id: D-1\n{gap}--- \n{gap}body\n"
    fields, body = _parse_frontmatter(text)
    assert fields == {"id": "D-1"}
    assert body.strip() == "body"
