# Copyright 2026 STARGA, Inc.
"""The white space between ``Key:`` and its value: how much of it there is never changes the parsed value."""

from __future__ import annotations

import time

import pytest

from mind_mem.block_parser import parse_blocks


def _field(line: str) -> object:
    return parse_blocks(f"[D-20260101-001]\n{line}\n")[0]["Statement"]


@pytest.mark.parametrize("gap", [" ", "  ", "\t", " \t ", " " * 40])
def test_the_gap_before_a_value_is_not_part_of_it(gap: str) -> None:
    assert _field(f"Statement:{gap}a  b ") == "a  b"


def test_a_value_of_white_space_only_is_empty_text_and_no_value_opens_a_list() -> None:
    assert _field("Statement:  ") == ""
    assert _field("Statement: ") == []
    assert _field("Statement:") == []


@pytest.mark.parametrize(
    "head",
    [
        "Statement:",
        "ConstraintSignatures:\n- id:",
        "ConstraintSignatures:\n- id: CS-1\n  scope:",
        "Ops:\n- op: x\n  a:",
        "Ops:\n- op: x\n    a:",
    ],
)
def test_a_long_run_of_white_space_is_read_in_linear_time(head: str) -> None:
    text = f"[D-20260101-001]\n{head}" + " " * 1_000_000 + "x\n"
    start = time.monotonic()
    parse_blocks(text)
    assert time.monotonic() - start < 5
