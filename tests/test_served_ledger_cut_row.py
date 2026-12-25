# Copyright 2026 STARGA, Inc.
"""A last row that a power failure cut stops the served ledger; ``mm doctor`` names it and repairs that one state."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mind_mem import mm_cli
from mind_mem.recall_digests import query_hash, served_set_digest
from mind_mem.served_ledger import ServedLedgerCorruptedError, append_served_run, ledger_path, verify_served_chain
from mind_mem.served_ledger_tail import TailNotRepairable, repair_cut_row, tail_state


def _append(ws: Path, name: str) -> None:
    append_served_run(
        str(ws),
        query_hash=query_hash(name),
        served_digest=served_set_digest([name]),
        ids=[name],
        pipeline_hash="a" * 64,
        index_anchor="b" * 64,
        scoring_instant="2026-12-23",
    )


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "mind-mem.json").write_text(json.dumps({"served_ledger": {"enabled": True}}), encoding="utf-8")
    for i in range(4):
        _append(root, f"D-20261223-00{i}")
    return root


def _cut(ws: Path, keep: float = 0.9) -> tuple[bytes, bytes]:
    """Cut the last row at *keep* of its length; the seal stays that of the cut row. Gives the whole rows and the cut row."""
    path = Path(ledger_path(str(ws)))
    data = path.read_bytes()
    start = data.rstrip(b"\n").rfind(b"\n") + 1
    row = data[start:].rstrip(b"\n")
    cut = row[: int(len(row) * keep)]
    path.write_bytes(data[:start] + cut)
    return data[:start], cut


def test_a_cut_row_stops_the_record_and_the_repair_starts_it_again(ws: Path) -> None:
    whole, cut = _cut(ws)
    with pytest.raises(ServedLedgerCorruptedError):
        _append(ws, "D-20261224-001")
    state = tail_state(ws)
    assert state["recording"] is False and "--repair-served-ledger" in state["advice"]

    done = repair_cut_row(ws)

    assert done["chain_ok"] and done["rows"] == 3 and Path(ledger_path(str(ws))).read_bytes() == whole
    aside = Path(done["moved_to"])
    assert (aside / "cut-row").read_bytes() == cut and (aside / "served.jsonl").read_bytes() == whole + cut
    assert (aside / "served.head").read_text(encoding="utf-8").strip()
    assert tail_state(ws) == {"recording": True}
    _append(ws, "D-20261224-001")
    assert verify_served_chain(str(ws)).ok


def test_a_cut_row_under_the_seal_of_the_row_before_it_is_repaired(ws: Path) -> None:
    """The row was cut before its seal was written, and too early to name the row before it."""
    seal = Path(ledger_path(str(ws))).with_name("served.head")
    before = seal.read_text(encoding="utf-8")
    _append(ws, "D-20261223-009")
    _cut(ws, keep=0.1)
    seal.write_text(before, encoding="utf-8")
    assert repair_cut_row(ws)["rows"] == 4


def _whole(ws: Path) -> None:
    """Nothing is damaged."""


def _row_removed(ws: Path) -> None:
    whole, cut = _cut(ws)
    rows = whole.splitlines(keepends=True)
    Path(ledger_path(str(ws))).write_bytes(b"".join(rows[:-1]) + cut)


def _only_a_cut_row(ws: Path) -> None:
    _, cut = _cut(ws)
    Path(ledger_path(str(ws))).write_bytes(cut)


@pytest.mark.parametrize("damage", [_whole, _row_removed, _only_a_cut_row])
def test_every_other_state_is_refused_and_nothing_is_written(ws: Path, damage: Any) -> None:
    damage(ws)
    folder = Path(ledger_path(str(ws))).parent
    before = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file() and p.suffix != ".lock"}
    with pytest.raises(TailNotRepairable):
        repair_cut_row(ws)
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file() and p.suffix != ".lock"} == before
    assert not [p for p in folder.iterdir() if p.is_dir()]


def test_the_doctor_names_the_state_and_repairs_it_only_when_asked(ws: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(ws))
    _cut(ws)
    path = Path(ledger_path(str(ws)))
    data = path.read_bytes()
    mm_cli.main(["doctor"])
    assert json.loads(capsys.readouterr().out)["served_ledger"]["recording"] is False and path.read_bytes() == data

    mm_cli.main(["doctor", "--repair-served-ledger"])
    report = json.loads(capsys.readouterr().out)
    assert report["served_ledger"] == {"recording": True} and report["actions"][0]["repair_served_ledger"]["chain_ok"]

    assert mm_cli.main(["doctor", "--repair-served-ledger"]) == 1  # nothing to repair is said, never passed over
    assert "repair_served_ledger" in json.loads(capsys.readouterr().out)["failed_checks"]
