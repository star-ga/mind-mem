# Copyright 2026 STARGA, Inc.
"""A create-only write costs work in proportion to the change, and keeps every 5.0.4 guarantee.

In 5.0.4 before this fix, each ``create_block`` parsed every corpus file
(the ABSENT check fell back to ``store.get_by_id``) and the write's capture
hook scanned every record of the file twice. Seeding N records into one
file was O(N^2): the A/B harness seed test took 531 s against 6.29 s on
main. The bounds below count work (parses, scanned characters), not time.
"""

from __future__ import annotations

import os
import random
import re

import pytest

from mind_mem import apply_writes, block_lookup, block_parser, block_store, storage
from mind_mem.block_cas import StaleBlockError, read_for_write, write_unchanged
from mind_mem.block_create import BlockExistsError, create_block
from mind_mem.governance_gate import get_gate
from mind_mem.init_workspace import init
from mind_mem.record_diff import write_parts
from mind_mem.record_gaps import gaps, spans

BID = "D-20261207-901"


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    return path


def _block(n: int) -> dict:
    return {
        "_id": f"D-20261207-{n:03d}",
        "Type": "decision",
        "Statement": f"Decision number {n} keeps plan {n}.",
        "Date": "2026-12-07",
        "Status": "active",
        "Rationale": "seed",
        "Sources": ["seed"],
    }


def _create(path: str, block: dict) -> str:
    with get_gate(path).admit_proposal(proposal_id="P-SEED", content="[]", actor="seed"):
        return create_block(storage.get_block_store(path), dict(block))


def _raw_append(path: str, rel: str, block_id: str, statement: str = "Planted by another writer.") -> None:
    with open(os.path.join(path, rel), "a", encoding="utf-8") as handle:
        handle.write(f"\n[{block_id}]\nStatement: {statement}\nStatus: active\n")


# ---------------------------------------------------------------------------
# Work bounds: red on the quadratic path
# ---------------------------------------------------------------------------


def test_seeding_parses_no_file_and_scans_linear_text(ws, monkeypatch):
    parses: list[int] = []
    scanned: list[int] = []
    real_parse, real_segments = block_parser.parse_blocks, apply_writes.record_segments

    def counted_parse(text):
        parses.append(len(text))
        return real_parse(text)

    def counted_segments(text):
        scanned.append(len(text))
        return real_segments(text)

    monkeypatch.setattr(block_parser, "parse_blocks", counted_parse)
    monkeypatch.setattr(apply_writes, "record_segments", counted_segments)
    count = 80
    for n in range(1, count + 1):
        _create(ws, _block(n))
    size = os.path.getsize(os.path.join(ws, "decisions", "DECISIONS.md"))
    # Fresh ids: no file names them, so no file is parsed (the quadratic path parsed 13 files per create).
    assert parses == [], f"{len(parses)} parses for {count} creates of fresh ids"
    # Each write scans the tail from the last shared header: a few records, not the whole file (quadratic: ~count/2 files).
    assert sum(scanned) <= 8 * size, f"scanned {sum(scanned)} chars for a {size}-char file over {count} writes"
    assert storage.get_block_store(ws).get_by_id(_block(count)["_id"])["Statement"] == _block(count)["Statement"]


# ---------------------------------------------------------------------------
# The guarantees
# ---------------------------------------------------------------------------


def test_create_refused_when_the_id_lives_in_another_file(ws):
    _raw_append(ws, "tasks/TASKS.md", BID)
    with pytest.raises(BlockExistsError):
        _create(ws, {**_block(1), "_id": BID})
    assert f"[{BID}]" not in open(os.path.join(ws, "decisions", "DECISIONS.md"), encoding="utf-8").read()


@pytest.mark.parametrize("rel", ["tasks/TASKS.md", "decisions/DECISIONS.md"])
def test_create_refused_when_another_writer_adds_the_id_after_the_read(ws, monkeypatch, rel):
    """The create's first read (under the create lock) finds the id free; another writer adds it before the write's own check."""
    _create(ws, _block(2))  # the target file holds a record before the race
    real_read = block_store._read_corpus_for_edit
    reads: list[str] = []

    def racing_read(target):
        reads.append(target)
        if len(reads) == 2:  # write_block's read, under the file lock: the create's first read already passed
            _raw_append(ws, rel, BID)
        return real_read(target)

    monkeypatch.setattr(block_store, "_read_corpus_for_edit", racing_read)
    with pytest.raises(BlockExistsError):
        _create(ws, {**_block(1), "_id": BID})
    assert len(reads) == 2
    text = open(os.path.join(ws, "decisions", "DECISIONS.md"), encoding="utf-8").read()
    assert text.count(f"[{BID}]") == (1 if rel.startswith("decisions") else 0)


@pytest.mark.parametrize("when", ["before_the_door_check", "under_the_write_lock"])
def test_compare_and_set_refused_on_a_changed_record(ws, monkeypatch, when):
    _create(ws, {**_block(1), "_id": BID})
    store = storage.get_block_store(ws)
    block, seen = read_for_write(store, BID)
    target = os.path.join(ws, "decisions", "DECISIONS.md")

    def other_writer() -> None:  # outside the store, as another process would
        text = open(target, encoding="utf-8").read()
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(text.replace("keeps plan 1.", "keeps plan 9."))

    if when == "before_the_door_check":
        other_writer()
    else:  # after write_unchanged's own early check passed: only the check inside write_block can see it
        real_read = block_store._read_corpus_for_edit

        def racing_read(path):
            other_writer()
            return real_read(path)

        monkeypatch.setattr(block_store, "_read_corpus_for_edit", racing_read)
    with get_gate(ws).admit_proposal(proposal_id="P-CAS", content="[]", actor="door"):
        with pytest.raises(StaleBlockError):
            write_unchanged(store, {**block, "Rationale": "stale copy"}, seen)
    assert "keeps plan 9." in open(target, encoding="utf-8").read()
    assert "stale copy" not in open(target, encoding="utf-8").read()


def test_an_external_write_is_seen_by_the_next_check(ws):
    """No read is cached across writes: a file changed outside the store is read again by the next create and the next read."""
    store = storage.get_block_store(ws)
    assert store.get_by_id(BID) is None
    _create(ws, _block(1))
    _raw_append(ws, "entities/tools.md", BID, "first text")
    assert store.get_by_id(BID)["Statement"] == "first text"
    path = os.path.join(ws, "entities", "tools.md")
    text = open(path, encoding="utf-8").read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace("first text", "second text"))
    assert store.get_by_id(BID)["Statement"] == "second text"
    with pytest.raises(BlockExistsError):
        _create(ws, {**_block(3), "_id": BID})


def test_get_by_id_in_file_equals_a_full_parse(tmp_path):
    path = tmp_path / "c.md"
    path.write_text("﻿[D-1-a]\nStatement: one\n\n---\n\nnote [D-1-b] in text\n  [D-1-c]\nStatement: indented\n[D-1-d]\n", encoding="utf-8")
    for block_id in ("D-1-a", "D-1-b", "D-1-c", "D-1-d", "D-1-e"):
        assert block_lookup.get_by_id_in_file(str(path), block_id) == block_parser.get_by_id(block_parser.parse_file(str(path)), block_id)


@pytest.mark.parametrize(
    "text",
    ["[D-1-f] \nStatement: trailing space\n", "[D-1-f]\r\nStatement: crlf\r\n", "Statement: before\n\n---\n\n[D-1-f]"],
    ids=["trailing-space", "crlf", "last-line-no-newline"],
)
def test_the_substring_guards_see_every_header_form_the_parser_takes(tmp_path, text):
    """The two "[id]" text guards must not skip a header the parser and the locator accept."""
    path = tmp_path / "c.md"
    path.write_bytes(text.encode("utf-8"))
    full = block_parser.get_by_id(block_parser.parse_file(str(path)), "D-1-f")
    assert full is not None, "positive control: the parser takes this header form"
    assert block_lookup.get_by_id_in_file(str(path), "D-1-f") == full
    assert block_lookup._locate_block_in_text(path.read_text(encoding="utf-8"), "D-1-f") is not None


# ---------------------------------------------------------------------------
# Tail scan == full scan for everything note_file_write uses
# ---------------------------------------------------------------------------

_HEADER = re.compile(r"^\[([A-Z]+-[^\]]*)\]$")
_NEXT = re.compile(r"^\[[A-Z]+-")


def _ref_segments(text: str) -> dict[str, str]:
    """``record_segments`` as it was before the boundary-line scan (the oracle)."""
    lines = text.split("\n")
    out: dict[str, str] = {}
    bid, start = None, 0
    for i, line in enumerate(lines + ["[END-OF-TEXT]"]):
        ends = line.startswith("[") and bool(_NEXT.match(line.strip())) and line.strip().endswith("]")
        separator = bid is not None and line.startswith("---") and (i == 0 or lines[i - 1].strip() == "")
        if bid is not None and (ends or separator):
            out.setdefault(bid, "\n".join(lines[start : i + 1 if separator else i]))
            bid = None
        match = _HEADER.match(line.strip()) if line.startswith("[") else None
        if match and i < len(lines):
            bid, start = match.group(1), i
    return out


def _ref_spans(text: str) -> dict[str, tuple[int, int]]:
    """``record_gaps.spans`` as it was before the boundary-line scan (the oracle)."""
    lines = text.split("\n")
    out: dict[str, tuple[int, int]] = {}
    bid, prev, gap_from = None, "", 0
    for i, line in enumerate(lines + ["[END-OF-TEXT]"]):
        ends = line.startswith("[") and bool(_NEXT.match(line.strip())) and line.strip().endswith("]")
        separator = bid is not None and line.startswith("---") and (i == 0 or lines[i - 1].strip() == "")
        if bid is not None and (ends or separator):
            prev, gap_from, bid = bid, (i + 1 if separator else i), None
        match = _HEADER.match(line.strip()) if line.startswith("[") and i < len(lines) else None
        if match:
            if bid is None:
                out.setdefault("~gap:" + prev, (gap_from, i))
            bid = match.group(1)
    if bid is None:
        out.setdefault("~gap:" + prev, (gap_from, len(lines)))
    return out


def _ref_gaps(text: str) -> dict[str, str]:
    lines = text.split("\n")
    return {k: "".join(x + "\n" for x in lines[a:b]) for k, (a, b) in _ref_spans(text).items() if b > a}


_PIECES = [
    "[D-{n}]\nStatement: s{n}\nStatus: active\n",
    "[D-{n}]\nStatement: s{n}\n\n---\n",
    "[D-{n}] \nStatement: trailing space header\n",
    "  [D-{n}]\nindented header\n",
    "free text line {n}\n",
    "---\n",
    "\n",
    "[not a header {n}]\n",
    "[D-{n}]x\n",
    "> Schema: [D-{n}]\n",
    "[T-{n}]\nTitle: t{n}\n---\n",
]


def _random_text(rng: random.Random, ids: int) -> str:
    return "".join(rng.choice(_PIECES).format(n=rng.randrange(ids)) for _ in range(rng.randrange(0, 30)))


def _edit(rng: random.Random, text: str, ids: int) -> str:
    piece = rng.choice(_PIECES).format(n=rng.randrange(ids))
    kind = rng.randrange(5)
    if kind == 0 or not text:
        return text + piece
    cut = rng.randrange(len(text) + 1)
    if kind == 1:
        return text[:cut] + piece + text[cut:]
    if kind == 2:
        return text[:cut] + text[min(len(text), cut + rng.randrange(1, 40)) :]
    if kind == 3:
        return text
    return text[:cut] + piece


def _uses(before: str, after: str, parts, stamp) -> tuple:
    """What note_file_write derives from the four maps: changed, moved, stamped ids present, journal values."""
    seg_b, seg_a, gap_b, gap_a = parts
    changed = {k for k in seg_b.keys() | seg_a.keys() if seg_b.get(k) != seg_a.get(k)} | (set(stamp) & seg_a.keys())
    moved = {k for k in gap_b.keys() | gap_a.keys() if gap_b.get(k) != gap_a.get(k)}
    values = {k: ({**seg_b, **gap_b}.get(k), {**seg_a, **gap_a}.get(k)) for k in changed | moved}
    return changed, moved, changed & seg_a.keys(), changed - seg_a.keys(), values


@pytest.mark.parametrize("seed", range(6))
def test_tail_scan_gives_note_file_write_what_the_full_scan_gives(seed):
    rng = random.Random(seed)
    for _ in range(400):
        ids = rng.choice((3, 12, 400))
        before = _random_text(rng, ids)
        after = _edit(rng, before, ids)
        stamp = tuple(f"D-{rng.randrange(ids)}" for _ in range(rng.randrange(2)))
        assert apply_writes.record_segments(before) == _ref_segments(before)
        assert spans(before) == _ref_spans(before)
        assert gaps(before) == _ref_gaps(before)
        full = (_ref_segments(before), _ref_segments(after), _ref_gaps(before), _ref_gaps(after))
        assert _uses(before, after, write_parts(before, after, stamp), stamp) == _uses(before, after, full, stamp), (before, after, stamp)
