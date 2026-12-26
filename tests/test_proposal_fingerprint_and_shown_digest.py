# Copyright 2026 STARGA, Inc.
"""The fingerprint covers every field of an op, and an approval holds for the text that the reviewer was shown."""

from __future__ import annotations

import contextlib
import io
import json
from typing import Any

import pytest
from test_apply_rollback_rows import folders  # noqa: F401  (a fixture)
from test_undo_journal_rules import _stage_ops

from mind_mem import apply_engine
from mind_mem.apply_engine import apply_proposal, compute_fingerprint, find_proposal, validate_proposal
from mind_mem.storage import get_block_store

TARGET, OTHER = "D-20261201-001", "D-20261201-002"
CORPUS = "decisions/DECISIONS.md"
PID = "P-20261226-501"
MARKDOWN = pytest.mark.parametrize("folders", ["markdown"], indirect=True)
UPDATE = {"op": "update_field", "file": CORPUS, "target": TARGET, "field": "Tags", "value": "blue"}


def _proposal(op: dict[str, Any]) -> dict[str, Any]:
    return {"Type": "edit", "TargetBlock": TARGET, "Ops": [op]}


def _legacy(proposal: dict[str, Any]) -> str:
    """The 5.0.6 rule, written out again: a stored fingerprint of that release must stay valid."""
    import hashlib

    ops = [
        {"op": o.get("op"), "file": o.get("file"), "target": o.get("target"), "value": o.get("value", ""), "patch": o.get("patch", "")}
        | {"status": o.get("status", "")}
        for o in proposal["Ops"]
    ]
    canon = json.dumps({"type": proposal["Type"], "target": proposal["TargetBlock"], "ops": ops}, sort_keys=True)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


@pytest.mark.parametrize(
    ("name", "one", "two"),
    [
        ("field", "Tags", "Statement"),
        ("item", "a", "b"),
        ("list", "Lineage", "History"),
        ("history", "x", "y"),
        ("new_block", "[D-1]", "[D-2]"),
        ("range", {"start": "a", "end": "b"}, {"start": "a", "end": "c"}),
        ("agent", "x", "y"),
        ("reason", "x", "y"),
        ("target", TARGET, OTHER),
        ("value", "blue", "green"),
        ("patch", "a", "b"),
        ("status", "active", "revoked"),
        ("file", CORPUS, "tasks/TASKS.md"),
        ("op", "update_field", "append_list_item"),
    ],
)
def test_two_ops_that_differ_in_one_field_have_two_fingerprints(name: str, one: Any, two: Any) -> None:
    prints = {compute_fingerprint(_proposal({**UPDATE, name: value})) for value in (one, two)}
    assert len(prints) == 2


def test_an_op_reads_back_from_the_file_with_the_same_fingerprint() -> None:
    from mind_mem.block_parser import parse_blocks

    for value in ("5", "0.50", "true", "none", "plain text", "1e3"):
        op = {**UPDATE, "value": value}
        lines = "\n".join(f"  {k}: {v}" for k, v in op.items() if k != "op")
        block = parse_blocks(f"[{PID}]\nType: edit\nTargetBlock: {TARGET}\nOps:\n- op: {op['op']}\n{lines}\n")[0]
        assert compute_fingerprint(block) == compute_fingerprint(_proposal(op)), value


def _file(ws: str) -> str:
    return str(find_proposal(ws, PID)[1])


def _edit(ws: str, old: str, new: str) -> None:
    path = _file(ws)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert old in text, "positive control"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(old, new))


def _quiet_apply(ws: str) -> tuple[bool, str]:
    with contextlib.redirect_stdout(io.StringIO()):
        return apply_proposal(ws, PID)


@MARKDOWN
def test_a_changed_field_name_refuses_the_apply(folders, monkeypatch) -> None:  # noqa: F811
    ws = folders[0]
    _stage_ops(ws, PID, [UPDATE])
    _edit(ws, "  field: Tags", "  field: Statement")
    ok, message = _quiet_apply(ws)
    assert get_block_store(ws).get_by_id(TARGET)["Statement"] == "The alpha service uses plan 1."
    assert not ok and "Validation failed" in message


@MARKDOWN
def test_a_proposal_that_an_older_release_staged_stays_valid(folders) -> None:  # noqa: F811
    ws = folders[0]
    _stage_ops(ws, PID, [UPDATE])
    new = compute_fingerprint(_proposal(UPDATE))
    _edit(ws, f"Fingerprint: {new}", f"Fingerprint: {_legacy(_proposal(UPDATE))}")
    assert validate_proposal(find_proposal(ws, PID)[0]) == []
    assert _quiet_apply(ws)[0]


def test_an_older_staged_twin_is_still_a_duplicate(tmp_path: Any) -> None:
    from mind_mem.proposal_fingerprint import staged_already

    assert staged_already(f"[{PID}]\nFingerprint: {_legacy(_proposal(UPDATE))}\nStatus: staged\n", _proposal(UPDATE))
    assert staged_already(f"[{PID}]\nFingerprint: {compute_fingerprint(_proposal(UPDATE))}\n", _proposal(UPDATE))
    assert not staged_already(f"[{PID}]\nFingerprint: {compute_fingerprint(_proposal(UPDATE))}\n", _proposal({**UPDATE, "value": "red"}))


def _swap(ws: str) -> None:
    """Another writer replaces the whole op after the reviewer saw it, with a fingerprint that fits."""
    changed = {**UPDATE, "field": "Statement", "value": "Another text."}
    _edit(ws, "  field: Tags\n  value: blue", "  field: Statement\n  value: Another text.")
    _edit(ws, f"Fingerprint: {compute_fingerprint(_proposal(UPDATE))}", f"Fingerprint: {compute_fingerprint(_proposal(changed))}")
    assert validate_proposal(find_proposal(ws, PID)[0]) == [], "positive control: the swapped proposal is valid by itself"


@MARKDOWN
def test_the_review_refuses_a_proposal_that_changed_after_it_was_shown(folders, monkeypatch) -> None:  # noqa: F811
    from mind_mem.review_queue import load_queue
    from mind_mem.review_session import review_session

    ws = folders[0]
    monkeypatch.setattr(apply_engine, "check_no_touch_window", lambda _ws: (True, "test: no pause"))
    _stage_ops(ws, PID, [UPDATE])
    decisions = review_session(ws, load_queue(ws), keys="ac", out=io.StringIO())
    assert len(decisions) == 1, "positive control: nothing was approved"
    from mind_mem.review_batch import run_batch

    _swap(ws)
    outcome = run_batch(ws, decisions).outcomes[0]
    assert get_block_store(ws).get_by_id(TARGET)["Statement"] == "The alpha service uses plan 1."
    assert not outcome.succeeded and "not the one that was shown" in outcome.message
    again = review_session(ws, load_queue(ws), keys="ac", out=io.StringIO())
    assert run_batch(ws, again).outcomes[0].succeeded


@MARKDOWN
def test_the_flag_takes_the_digest_that_show_prints(folders, monkeypatch, capsys) -> None:  # noqa: F811
    from mind_mem import mm_cli

    ws = folders[0]
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    _stage_ops(ws, PID, [UPDATE])
    capsys.readouterr()
    assert mm_cli.main(["review", "--show", PID]) == 0
    digest = next(line for line in capsys.readouterr().out.split("\n") if line.startswith("Digest: ")).split()[1]
    _swap(ws)
    assert mm_cli.main(["review", "--approve", f"{PID}@{digest}"]) != 0
    assert "not the one that was shown" in capsys.readouterr().out
    assert mm_cli.main(["review", "--approve", f"{PID}@nonsense"]) != 0
    assert get_block_store(ws).get_by_id(TARGET)["Statement"] == "The alpha service uses plan 1."
