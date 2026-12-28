# Copyright 2026 STARGA, Inc.
"""The spaces between a key and its value are no part of the value, at every depth of a block.

Each ``key: value`` line form of the parser (a field, a signature id, a
signature field, its nested and its time fields, an op field) reads the same
value for any run of spaces and tabs around it. A value of spaces only is the
empty text, and a key with nothing after the colon stays a key with no value.
"""

from __future__ import annotations

import pytest

from mind_mem.block_lookup import get_by_id_in_file
from mind_mem.block_parser import parse_blocks, parse_file

SIGNATURE = """[D-20261221-001]
Statement:{gap}a value{end}
ConstraintSignatures:
- id:{gap}CS-one{end}
  domain:{gap}store{end}
  scope:
    kind:{gap}global{end}
    time:
      start:{gap}2026-12-21{end}
"""

OPS = """[P-20261221-001]
ProposalId:{gap}P-20261221-001{end}
Ops:
- op: replace_range
  file:{gap}decisions/DECISIONS.md{end}
  range:
    start:{gap}first{end}
"""


@pytest.mark.parametrize("gap,end", [("   ", ""), ("\t", ""), (" \t ", "  "), (" ", "\t"), (" " * 5000, " ")])
def test_the_spaces_around_a_value_are_not_part_of_it(gap: str, end: str) -> None:
    signed = parse_blocks(SIGNATURE.format(gap=gap, end=end))[0]
    assert signed["Statement"] == "a value"
    signature = signed["ConstraintSignatures"][0]
    assert (signature["id"], signature["domain"]) == ("CS-one", "store")
    assert signature["scope"] == {"kind": "global", "time": {"start": "2026-12-21"}}
    for text in (SIGNATURE, OPS):
        assert parse_blocks(text.format(gap=gap, end=end)) == parse_blocks(text.format(gap=" ", end=""))
    assert parse_blocks(OPS.format(gap=gap, end=end))[0]["Ops"][0]["file"] == "decisions/DECISIONS.md"


def test_a_signature_id_needs_no_space_and_every_other_key_does() -> None:
    assert parse_blocks(SIGNATURE.replace("- id:{gap}", "- id:").format(gap=" ", end=""))[0]["ConstraintSignatures"][0]["id"] == "CS-one"
    block = parse_blocks("[D-20261221-001]\nStatement: a value\nLink:value\n")[0]
    assert "Link" not in block


def test_a_value_of_spaces_only_is_the_empty_text() -> None:
    assert parse_blocks("[D-20261221-001]\nStatement:  \nStatus: active\n")[0]["Statement"] == ""


def test_a_file_with_a_byte_that_is_not_utf8_still_gives_its_blocks(tmp_path) -> None:
    """A legacy codepage byte (an em dash as 0x97) costs one character, never the block, on both ways to read a file."""
    path = tmp_path / "DECISIONS.md"
    path.write_bytes(b"[D-20261221-001]\nStatement: a \x97 dash\nStatus: active\n")
    assert [block["Statement"] for block in parse_file(str(path))] == ["a \ufffd dash"]
    assert (get_by_id_in_file(str(path), "D-20261221-001") or {})["Statement"] == "a \ufffd dash"
