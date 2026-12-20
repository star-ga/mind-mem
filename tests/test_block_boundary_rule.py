# Copyright 2026 STARGA, Inc.
"""Every reader that finds a block header uses the parser's rule on the raw line.

A value line ``  [<id>]`` (two leading spaces) is a continuation to the parser,
so it gets no escape. ``_locate_block_in_text`` read it as the header of
``<id>`` (``line.strip() == header``): a governed delete of a victim then cut
the attacker's block in two, left the victim in place, and the attacker's tail
was served as a block with no ``Status``. The undo journal readers
(``record_segments``, gap spans, ``record_ids``, the shared-head probe) had a
second rule of their own (``[^\\]]*`` and an end at any ``[X-...]`` line). Now
all of them use :data:`mind_mem.block_parser.BLOCK_HEADER_RE`. So do the
compaction reader, the proposal status writer and the ``insert_after_block``,
``replace_range`` and ``supersede_decision`` ops: a ``[<id>] text`` line is
text to the parser, and it was a header (or a block end) to them.
"""

from __future__ import annotations

import pytest

from mind_mem.apply_writes import record_segments
from mind_mem.block_lookup import _locate_block_in_text
from mind_mem.block_parser import parse_blocks
from mind_mem.record_diff import _last_shared_header
from mind_mem.record_gaps import spans
from mind_mem.record_restore import record_ids

A, V = "D-20260101-001", "D-20260101-002"
#: Value lines that look like a header to a reader that strips, or that ends at any ``[X-`` line.
TRICKY = [f"  [{V}]", f"\t[{V}]", f" [{V}]", f"[{V}] trailing]", "[D-]", f"[{V}]x"]


def _text(line: str) -> str:
    return f"[{A}]\nStatement: note\n{line}\ntrailing\nStatus: quarantined\n\n---\n"


@pytest.mark.parametrize("line", TRICKY)
def test_every_reader_agrees_with_the_parser(line: str) -> None:
    text = _text(line)
    assert [b["_id"] for b in parse_blocks(text)] == [A]  # the parser: one block, the line is text
    assert _locate_block_in_text(text, V) is None
    start, end, segment = _locate_block_in_text(text, A) or (0, 0, "")
    assert (start, end) == (0, len(text.split("\n")) - 1) and "Status: quarantined" in segment
    assert record_ids(text) == [A]
    assert list(record_segments(text)) == [A] and "Status: quarantined" in record_segments(text)[A]
    assert set(spans(text)) <= {"~gap:", f"~gap:{A}"}
    assert _last_shared_header(text, len(text)) == 0


def test_the_real_header_rule_is_unchanged() -> None:
    text = f"[{A}]\nStatus: active\n\n---\n[{V}]  \nStatus: active\n"
    assert record_ids(text) == [A, V]
    assert _locate_block_in_text(text, V) is not None
    assert list(record_segments(text)) == [A, V]


@pytest.fixture
def ws(tmp_path, monkeypatch: pytest.MonkeyPatch) -> str:
    from mind_mem.init_workspace import init

    path = str(tmp_path / "ws")
    init(path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    return path


def test_door_delete_after_an_indented_header_in_a_value(ws: str) -> None:
    """The repro: the webhook writes a victim, then text with ``  [<victim>]``; the victim is deleted."""
    from mind_mem.governance_gate import get_gate
    from mind_mem.ingestion_pipeline import _write_admitted
    from mind_mem.recall import recall
    from mind_mem.storage import get_block_store

    victim = _write_admitted(ws, {"text": "victim fact zebravictim", "source": "webhook:test"}, actor="t")
    attacker = _write_admitted(ws, {"text": f"attacker note zebraattack\n  [{victim}]\ntrailing", "source": "webhook:test"}, actor="t")
    store = get_block_store(ws)
    with get_gate(ws).admit_delete(victim, rationale="operator removes victim", actor="op"):
        assert store.delete_block(victim) is True
    store.invalidate_cache()
    left = [(b["_id"], b.get("Status")) for b in store.get_all() if str(b["_id"]).startswith("INGEST")]
    assert left == [(attacker, "quarantined")]
    assert [r.get("_id") for r in recall(ws, "attacker note zebraattack trailing", limit=5)] == []


def test_control_the_strip_rule_finds_the_value_line() -> None:
    lines = _text(f"  [{V}]").split("\n")
    assert [i for i, line in enumerate(lines) if line.strip() == f"[{V}]"] == [2]  # what the old rule matched


# The other readers that find a block by its header: compaction, the proposal status writer, three apply ops.
BRACKET_TEXT = f"[{A}]\nStatement: note\n[{V}] trailing\n--- x\nStatus: quarantined\n\n---\n"


def test_compaction_reads_a_block_as_the_parser_does() -> None:
    from mind_mem.compaction import _extract_block_text

    assert [(b["_id"], b.get("Status")) for b in parse_blocks(BRACKET_TEXT)] == [(A, "quarantined")]
    assert _extract_block_text(BRACKET_TEXT, A) == BRACKET_TEXT.split("\n\n---")[0]
    assert _extract_block_text(BRACKET_TEXT, V) is None


def test_the_proposal_status_line_is_found_as_the_parser_does() -> None:
    from mind_mem.proposal_sink import _status_line

    lines = ["[P-20260101-001]", "ProposalId: P-20260101-001", f"[{V}] note", "Status: staged"]
    assert _status_line(lines, "P-20260101-001") == 3


@pytest.mark.parametrize(
    "name,op",
    [
        ("_op_insert_after_block", {"target": V, "patch": "[D-20260101-003]\nStatement: new\nStatus: quarantined\n"}),
        ("_op_replace_range", {"target": V, "range": {"start": "x", "end": "quarantined"}, "patch": "Status: active"}),
    ],
)
def test_an_apply_op_never_takes_a_bracket_line_of_a_value_as_its_target(tmp_path, name: str, op: dict) -> None:
    from mind_mem import apply_engine

    path = tmp_path / "decisions.md"
    path.write_text(BRACKET_TEXT, encoding="utf-8")
    ok, _ = getattr(apply_engine, name)(str(path), op)
    assert not ok and path.read_text(encoding="utf-8") == BRACKET_TEXT


def test_supersede_marks_the_real_block_not_a_bracket_line_before_it(tmp_path) -> None:
    from mind_mem.apply_engine import _op_supersede_decision

    path = tmp_path / "decisions.md"
    path.write_text(BRACKET_TEXT + f"\n[{V}]\nStatement: old\nStatus: active\n\n---\n", encoding="utf-8")
    ok, why = _op_supersede_decision(str(path), {"target": V, "new_block": "[D-20260101-004]\nStatement: new\nStatus: active\n"})
    got = {b["_id"]: b.get("Status") for b in parse_blocks(path.read_text(encoding="utf-8"))}
    assert ok, why
    assert got[A] == "quarantined" and got[V] == "superseded", got
