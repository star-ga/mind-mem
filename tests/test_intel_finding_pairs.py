"""A detector writes a recorded finding once: a contradiction by its pair of signatures, a drift signal by its day.

The contradiction skip looked for "<id1> vs <id2>" in the recorded text, but a
recorded block holds the two ids on separate Evidence lines and never that
string, so every scan wrote the same pair again. The pair is now the
unordered set of the two signature ids read from the recorded blocks. The
drift skip looked for the signal name and today's date anywhere in the
recorded text, so it could skip a new signal or write a recorded one again.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import pytest

from mind_mem.init_workspace import init as init_workspace
from mind_mem.intel_scan import IntelReport, write_contradictions, write_drift
from mind_mem.storage import get_block_store


@pytest.fixture
def ws(tmp_path) -> str:
    workspace = str(tmp_path / "ws")
    os.makedirs(workspace)
    init_workspace(workspace)
    return workspace


def _sig(decision: str, sig: str, modality: str) -> dict[str, Any]:
    return {"decision": decision, "sig": {"id": sig, "domain": "deploy", "modality": modality}}


def _pair(
    first: str, second: str, decisions: tuple[str, str] = ("D-20260101-001", "D-20260101-002"), modality: str = "must"
) -> dict[str, Any]:
    return {
        "sig1": _sig(decisions[0], first, modality),
        "sig2": _sig(decisions[1], second, "must_not"),
        "severity": "critical",
        "reason": f"modality conflict: {modality} vs must_not on axis=deploy",
    }


def _swapped(pair: dict[str, Any]) -> dict[str, Any]:
    return {**pair, "sig1": pair["sig2"], "sig2": pair["sig1"]}


def _record(ws: str, body: str) -> None:
    """A block written straight into the file, as the text appender of earlier versions or a person did."""
    with open(os.path.join(ws, "intelligence", "CONTRADICTIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(body)


OLDER = (
    "\n[C-20250101-001]\nDate: 2025-01-01\nSeverity: critical\nType: decision_vs_decision\n"
    "Statement: modality conflict: must vs must_not on axis=deploy\nObjects:\n- D-20260101-002\n- D-20260101-001\n"
    "Evidence:\n- SIG-20260101-012: deploy/must_not\n- SIG-20260101-011: deploy/must\nProposedFix: manual_review\n"
    "Status: {status}\nResolution: none\nSources:\n- decisions/DECISIONS.md\n"
)


def _drift(signal: str) -> dict[str, Any]:
    return {"severity": "medium", "signal": signal, "summary": f"{signal} seen", "evidence": ["D-20260101-001"]}


def _found(ws: str, prefix: str) -> list[dict[str, Any]]:
    return [b for b in get_block_store(ws).get_all(active_only=False) if str(b.get("_id", "")).startswith(prefix + "-")]


def test_two_scans_of_one_contradiction_write_one_block(ws: str) -> None:
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    assert len(_found(ws, "C")) == 1


def test_the_pair_in_the_other_order_writes_no_second_block(ws: str) -> None:
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    write_contradictions([_swapped(_pair("SIG-20260101-011", "SIG-20260101-012"))], ws, IntelReport())
    assert len(_found(ws, "C")) == 1


def test_one_scan_that_finds_a_pair_twice_writes_one_block(ws: str) -> None:
    pairs = [_pair("SIG-20260101-011", "SIG-20260101-012"), _swapped(_pair("SIG-20260101-011", "SIG-20260101-012"))]
    write_contradictions(pairs, ws, IntelReport())
    assert len(_found(ws, "C")) == 1


def test_a_new_pair_that_shares_one_id_is_written(ws: str) -> None:
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-013")], ws, IntelReport())
    assert len(_found(ws, "C")) == 2


def test_a_block_recorded_by_an_older_version_is_recognised(ws: str) -> None:
    """The block that the text appender of earlier versions wrote, its two sides in the other order."""
    _record(ws, OLDER.format(status="open"))
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    assert [b["_id"] for b in _found(ws, "C")] == ["C-20250101-001"]


def test_a_recorded_block_without_evidence_stops_no_scan(ws: str) -> None:
    _record(ws, "\n[C-20250101-001]\nDate: 2025-01-01\nStatement: written by hand\nStatus: open\n")
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    assert len(_found(ws, "C")) == 2


def test_the_same_two_signature_ids_in_two_other_decisions_are_written(ws: str) -> None:
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012", ("D-20260101-003", "D-20260101-004"))], ws, IntelReport())
    assert len(_found(ws, "C")) == 2


def test_the_same_pair_after_one_side_changed_its_modality_is_written(ws: str) -> None:
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012", modality="should")], ws, IntelReport())
    assert len(_found(ws, "C")) == 2


def test_a_closed_block_of_an_unchanged_pair_is_not_written_again(ws: str) -> None:
    """A person closed it, and nothing changed."""
    _record(ws, OLDER.format(status="resolved"))
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    assert [b["_id"] for b in _found(ws, "C")] == ["C-20250101-001"]


@pytest.mark.parametrize(
    "lists",
    [
        "Evidence:\n- SIG-20260101-012: deploy/must_not\n- SIG-20260101-011: deploy/must\n",
        "Objects:\n- D-20260101-002\nEvidence:\n- SIG-20260101-012: deploy/must_not\n- SIG-20260101-011: deploy/must\n",
        "Objects:\n- D-20260101-002\n- D-20260101-001\n- D-20260101-009\nEvidence:\n- SIG-20260101-012: deploy/must_not\n"
        "- SIG-20260101-011: deploy/must\n",
    ],
    ids=["evidence-without-objects", "lists-of-other-lengths", "a-third-object"],
)
def test_a_block_without_two_matched_lists_stops_no_scan_and_the_finding_is_written(ws: str, lists: str) -> None:
    _record(ws, f"\n[C-20250101-001]\nDate: 2025-01-01\nStatement: by hand\n{lists}Status: open\n")
    write_contradictions([_pair("SIG-20260101-011", "SIG-20260101-012")], ws, IntelReport())
    assert len(_found(ws, "C")) == 2


def test_two_scans_of_one_drift_signal_on_one_day_write_one_block(ws: str) -> None:
    write_drift([_drift("stale_decisions")], ws, IntelReport())
    write_drift([_drift("stale_decisions")], ws, IntelReport())
    assert len(_found(ws, "DREF")) == 1


def test_one_scan_that_finds_a_drift_signal_twice_writes_one_block(ws: str) -> None:
    write_drift([_drift("stale_decisions"), _drift("stale_decisions")], ws, IntelReport())
    assert len(_found(ws, "DREF")) == 1


def test_a_drift_signal_recorded_on_an_earlier_day_is_written_again_today(ws: str) -> None:
    older = (
        "\n[DREF-20250101-001]\nDate: 2025-01-01\nSeverity: medium\nSignal: stale_decisions\nSummary: seen\n"
        "Metrics:\n- see snapshot\nEvidence:\n- D-20260101-001\nProposedAction: manual_review\nStatus: open\n"
        "Sources:\n- maintenance/intel-report.txt\n"
    )
    with open(os.path.join(ws, "intelligence", "DRIFT.md"), "a", encoding="utf-8") as handle:
        handle.write(older)
    write_drift([_drift("rising_contradictions")], ws, IntelReport())  # another signal recorded today
    write_drift([_drift("stale_decisions")], ws, IntelReport())
    today = datetime.now().strftime("%Y%m%d")
    assert sorted(b["Signal"] for b in _found(ws, "DREF") if f"-{today}-" in b["_id"]) == ["rising_contradictions", "stale_decisions"]


def test_a_drift_signal_whose_name_is_part_of_a_recorded_one_is_written(ws: str) -> None:
    write_drift([_drift("stale_decisions_long")], ws, IntelReport())
    write_drift([_drift("stale_decisions")], ws, IntelReport())
    assert sorted(b["Signal"] for b in _found(ws, "DREF")) == ["stale_decisions", "stale_decisions_long"]
