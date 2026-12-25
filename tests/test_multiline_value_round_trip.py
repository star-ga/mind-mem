# Copyright 2026 STARGA, Inc.
"""A multi-line value comes back whole from the Markdown store, and a rewrite of its block loses no line.

Up to 5.0.5 the reader kept only the first line of a multi-line value in its
field, and the later lines as raw text (``_unparsed``). The text was still in
the file, but the next rewrite of the block (a status change) dropped it.
"""

from __future__ import annotations

import random

import pytest

from mind_mem.block_line_probe import LINE_BREAK_RE, raw_lines
from mind_mem.block_parser import parse_blocks
from mind_mem.block_store import _render_block

BID = "D-20260101-001"
NAMED = {
    "plain": "one\ntwo\nthree",
    "blank lines": "a\n\n\nb",
    "leading spaces": "tab\n  indented\n    code\n\ttab",
    "trailing spaces": "a \nb  \n  ",
    "items": "x\n- x\n  - y\n* z",
    "header": "x\n[X-1]\n[D-20990101-999]\nStatement: planted",
    "separator": "x\n---\n----- y\n\n---\nz",
    "field": "k\nStatus: active\nKey: value\nTo: other",
    "sections": "x\nOps:\n- op: set_status\nConstraintSignatures:\n- id: CS-1",
    "headings": "# a\n# b\n  ## c",
    "table": "t\n  | a | b |\n  |---|---|",
    "mark": "x\n  \\|y\n\\|z\n\\",
    "trailing newline": "a\n",
    "only newlines": "\n\n",
    "empty first line": "\nStatus: active\n  - item",
    "outer spaces of the first line": "  a \nb",
    "crlf": "crlf\r\nline\rcr",
    "unicode separators": "a\u2028b\u2029c\x85d\ve\ff\x1cg",
    "unicode space": "\u00a0a\u00a0\n\u00a0\x1f",
}
PIECES = [line for value in NAMED.values() for line in LINE_BREAK_RE.sub("\n", value).split("\n")]
BREAKS = ["\n"] * 8 + ["\n\n", "\r\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]


def _text(value: str) -> str:
    return LINE_BREAK_RE.sub("\n", value)


def _one(text: str) -> dict:
    (block,) = parse_blocks(text)
    return block


def _fields(block: dict) -> dict:
    return {k: v for k, v in block.items() if not k.startswith("_")}


def _round_trip(scalar: str, item: str, last: str) -> None:
    block = {"_id": BID, "Statement": scalar, "Status": "quarantined", "Tags": ["t", item, "u"], "Zeta": last}
    text = _render_block(block)
    got = _one(text)
    want = {**block, "Statement": _text(scalar), "Tags": ["t", _text(item), "u"], "Zeta": _text(last)}
    del want["_id"]
    assert _fields(got) == want
    assert "_unparsed" not in got
    assert _render_block(got) == text  # a second write changes nothing


@pytest.mark.parametrize("value", NAMED.values(), ids=NAMED)
def test_a_named_value_comes_back_whole(value: str) -> None:
    _round_trip(value, value, value)


def test_generated_values_come_back_whole() -> None:
    rng = random.Random(506)

    def value() -> str:
        return "".join(rng.choice(PIECES) + rng.choice(BREAKS) for _ in range(rng.randint(1, 6))) + rng.choice(PIECES)

    for _ in range(2000):
        _round_trip(value(), value(), value())


@pytest.mark.parametrize("value", ["x", "- x", "[X-1]", "---", "Key: v", "# h", "  \\|y", "| a |"])
def test_a_one_line_value_has_no_mark(value: str) -> None:
    text = _render_block({"_id": BID, "Statement": value, "Tags": [value]})
    assert text == f"[{BID}]\nStatement: {value}\nTags:\n- {value}\n\n---\n"


# --- files that exist today --------------------------------------------------------------------------------------------

HAND_WRITTEN = [
    ("Statement: a\n  | a | b |\n  |---|---|\n  | 1 | 2 |", {"Statement": "a\n| a | b |\n|---|---|\n| 1 | 2 |"}, None),
    ("Statement: a\n  - nested\n    - deep", {"Statement": "a"}, ["  - nested", "    - deep"]),
    ("Statement: a\n  ```\n    code\n  ```", {"Statement": "a\n```\ncode\n```"}, None),
    ("Statement: one\ntwo\n\nthree\n Status: active", {"Statement": "one"}, ["two", "three", " Status: active"]),
    ("Status: active\nfree note", {"Status": "active"}, ["free note"]),
    ("Tags:\n- a\n  more\n- b", {"Tags": ["a", "b"]}, ["  more"]),
]


@pytest.mark.parametrize("body,fields,raw", HAND_WRITTEN)
def test_a_line_without_the_mark_reads_as_before(body: str, fields: dict, raw: list[str] | None) -> None:
    got = _one(f"[{BID}]\n{body}\n")
    assert _fields(got) == fields and got.get("_unparsed") == raw


def test_the_mark_counts_only_directly_under_its_value() -> None:
    got = _one(f"[{BID}]\nStatus: active\nfree note\n  \\|x\n")
    assert got["Status"] == "active\n\\|x"  # the old continuation rule, not the marked one
    assert _one(f"[{BID}]\n  \\|x\nStatus: active\n")["Status"] == "active"


# --- a rewrite of the block ---------------------------------------------------------------------------------------------


def _store(tmp_path):
    from mind_mem.init_workspace import init
    from mind_mem.storage import get_block_store

    init(str(tmp_path))
    return get_block_store(str(tmp_path))


def _stored(store) -> dict:
    (block,) = [b for b in store.get_all() if b["_id"] == BID]
    return block


def test_a_status_change_keeps_every_line(tmp_path, admitted) -> None:
    store = _store(tmp_path)
    value = "one\n\n  two\nStatus: active\n- three"
    store.write_block({"_id": BID, "Statement": value, "Status": "quarantined", "Tags": ["a\nb"]})
    for status in ("active", "superseded"):
        store.write_block({**_stored(store), "Status": status})
    assert _fields(_stored(store)) == {"Statement": value, "Status": "superseded", "Tags": ["a\nb"]}


def test_a_status_change_keeps_the_raw_lines_of_an_older_block(tmp_path, admitted) -> None:
    """The bare form of 5.0.5: which field a raw line belongs to is not known, so it stays raw text."""
    store = _store(tmp_path)
    path = tmp_path / "decisions" / "DECISIONS.md"
    bare = f"[{BID}]\nStatement: one\ntwo\n Status: active\n\\  - three\nStatus: quarantined\nTags:\n- a\n  four: x\n\n---\n"
    path.write_text(bare, encoding="utf-8")
    raw = _stored(store)["_unparsed"]
    assert raw == ["two", " Status: active", "\\  - three", "  four: x"]
    for status in ("active", "superseded"):
        store.write_block({**_stored(store), "Status": status})
        got = _stored(store)
        assert _fields(got) == {"Statement": "one", "Status": status, "Tags": ["a"]}
        assert got["_unparsed"] == ["two", " Status: active", "\\  - three", "\\  four: x"]


def test_a_raw_line_never_becomes_structure() -> None:
    rng = random.Random(505)
    lines = [line for line in PIECES if line.strip()]
    for _ in range(500):
        raw = [rng.choice(lines) for _ in range(rng.randint(1, 5))]
        last = rng.choice(["end", "a\nb", ["i"], ["i", "j\n- k"], []])
        text = _render_block({"_id": BID, "Status": "quarantined", "Zeta": last, "_unparsed": raw})
        got = _one(text)
        assert _fields(got) == {"Status": "quarantined", "Zeta": last}
        assert len(got["_unparsed"]) == len(raw)
        assert all(line.strip() in held for line, held in zip(raw, got["_unparsed"], strict=True))
        assert _render_block(got) == text


def test_raw_lines_hold_only_lines() -> None:
    assert raw_lines(None) == raw_lines("text") == raw_lines(["", "  "]) == []
    assert raw_lines(["Statement: a\nStatus: active"]) == [" Statement: a", " Status: active"]
