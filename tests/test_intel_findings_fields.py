# Copyright 2026 STARGA, Inc.
"""Every field of a contradiction and a drift finding as written, and the admitted blocks the scan loads."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init

D1, D2, D3 = "D-20260101-001", "D-20260101-002", "D-20260101-003"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return root


def _public(ws: str, rel: str) -> list[dict[str, Any]]:
    return [{k: v for k, v in block.items() if not k.startswith("_") or k == "_id"} for block in parse_file(os.path.join(ws, rel))]


def _contradiction(severity: str, second: dict[str, Any]) -> dict[str, Any]:
    return {
        "sig1": {"decision": D1, "sig": {"id": "SIG-20260101-001", "domain": "deploy", "modality": "must"}},
        "sig2": {"decision": D2, "sig": second},
        "severity": severity,
        "reason": "modality conflict: must vs must_not; axis deploy. See (ring)",
    }


def test_each_contradiction_is_written_with_every_field(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_contradictions

    report = IntelReport()
    before = datetime.now()
    write_contradictions(
        [
            _contradiction("critical", {"id": "SIG-20260101-002", "domain": "net", "modality": "must_not"}),
            _contradiction("low", {"id": "SIG-9"}),
        ],
        ws,
        report,
    )
    days = {before.strftime("%Y%m%d"), datetime.now().strftime("%Y%m%d")}
    got = _public(ws, "intelligence/CONTRADICTIONS.md")
    day = next(d for d in days if got[0]["_id"] == f"C-{d}-001")
    common = {
        "Date": f"{day[:4]}-{day[4:6]}-{day[6:]}",
        "Type": "decision_vs_decision",
        "Statement": "modality conflict: must vs must_not; axis deploy. See (ring)",
        "Objects": [D1, D2],
        "DerivedFrom": f"{D1}, {D2}",
        "ProposedFix": "manual_review",
        "Status": "open",
        "Resolution": "none",
        "Sources": ["decisions/DECISIONS.md"],
    }
    assert got == [
        {
            "_id": f"C-{day}-001",
            "Severity": "critical",
            "Evidence": ["SIG-20260101-001: deploy/must", "SIG-20260101-002: net/must_not"],
            **common,
        },
        {"_id": f"C-{day}-002", "Severity": "low", "Evidence": ["SIG-20260101-001: deploy/must", "SIG-9: None/None"], **common},
    ]
    assert report.lines == ["  INFO: Wrote 2 new contradiction(s) to CONTRADICTIONS.md"]


def test_repeated_contradictions_keep_each_decision_with_its_evidence(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_contradictions

    first = _contradiction("critical", {"id": "SIG-2"})
    reverse = {**first, "sig1": first["sig2"], "sig2": first["sig1"]}
    other = {**first, "sig2": {**first["sig2"], "decision": D3}}
    report = IntelReport()
    write_contradictions([first, reverse, other], ws, report)
    write_contradictions([reverse, first, other], ws, report)

    rows = _public(ws, "intelligence/CONTRADICTIONS.md")
    assert [row["Objects"] for row in rows] == [[D1, D2], [D1, D3]]
    assert [row["_id"][-3:] for row in rows] == ["001", "002"]
    assert report.lines == ["  INFO: Wrote 2 new contradiction(s) to CONTRADICTIONS.md"]


def test_contradictions_compare_prior_store_rows_one_pair_at_a_time(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import intel_scan, storage

    class RowStore:
        def get_all(self, *, active_only: bool) -> list[dict[str, Any]]:
            assert not active_only
            return [
                {
                    "_id": f"C-20000101-{i:03d}",
                    "Severity": "critical",
                    "Objects": [D1, D2],
                    "Evidence": [f"{left}: deploy/must", f"{right}: None/None"],
                    "Statement": _contradiction("critical", {})["reason"],
                }
                for i, (left, right) in enumerate([("SIG-20260101-001", "SIG-2"), ("SIG-3", "SIG-4")], 1)
            ]

    written: list[dict[str, Any]] = []
    monkeypatch.setattr(storage, "get_block_store", lambda root: RowStore())
    monkeypatch.setattr(intel_scan, "_write_findings", lambda root, store, blocks, **kwargs: written.extend(blocks))
    old = _contradiction("critical", {"id": "SIG-2"})
    new = _contradiction("critical", {"id": "SIG-4"})
    intel_scan.write_contradictions([old, new], ws, intel_scan.IntelReport())

    assert [row["Evidence"] for row in written] == [["SIG-20260101-001: deploy/must", "SIG-4: None/None"]]


@pytest.mark.parametrize("change", ["another reason", "the old one is resolved"])
def test_a_new_contradiction_of_the_same_pair_is_written(ws: str, change: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_contradictions

    first = _contradiction("critical", {"id": "SIG-2"})
    write_contradictions([first], ws, IntelReport())
    if change == "another reason":
        first = {**first, "reason": "different objects on one axis: X vs Z"}
    else:
        path = Path(ws) / "intelligence" / "CONTRADICTIONS.md"
        path.write_text(path.read_text(encoding="utf-8").replace("Status: open", "Status: resolved"), encoding="utf-8")
    for _ in range(2):
        write_contradictions([first], ws, IntelReport())
    rows = _public(ws, "intelligence/CONTRADICTIONS.md")
    assert [row["_id"][-3:] for row in rows] == ["001", "002"] and rows[1]["Statement"] == first["reason"]


def test_no_contradiction_writes_nothing(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_contradictions

    report = IntelReport()
    write_contradictions([], ws, report)
    assert report.lines == [] and _public(ws, "intelligence/CONTRADICTIONS.md") == []


def test_each_drift_signal_is_written_with_every_field_and_names_every_text_id_of_its_evidence(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_drift

    report = IntelReport()
    evidence: list[Any] = [f"D-20260101-{n:03d}" for n in range(12, 0, -1)] + [{"not": "an id"}, 7, D3]
    before = datetime.now()
    write_drift([{"severity": "medium", "signal": "stale_decisions", "summary": "12 stale: see list", "evidence": evidence}], ws, report)
    write_drift(
        [
            {"severity": "low", "signal": "orphans", "summary": "none"},
            {"severity": "high", "signal": "churn", "summary": "x", "evidence": []},
        ],
        ws,
        report,
    )
    days = {before.strftime("%Y%m%d"), datetime.now().strftime("%Y%m%d")}
    got = _public(ws, "intelligence/DRIFT.md")
    day = next(d for d in days if got[0]["_id"] == f"DREF-{d}-001")
    common = {"Date": f"{day[:4]}-{day[4:6]}-{day[6:]}", "Metrics": ["see snapshot"], "ProposedAction": "manual_review", "Status": "open"}
    sources = {"Sources": ["maintenance/intel-report.txt"]}
    names = ", ".join(dict.fromkeys(item for item in evidence if isinstance(item, str)))
    assert got == [
        {
            "_id": f"DREF-{day}-001",
            "Severity": "medium",
            "Signal": "stale_decisions",
            "Summary": "12 stale: see list",
            "Evidence": evidence[:10],
            "DerivedFrom": names,
            **common,
            **sources,
        },
        {"_id": f"DREF-{day}-002", "Severity": "low", "Signal": "orphans", "Summary": "none", "Evidence": [], **common, **sources},
        {"_id": f"DREF-{day}-003", "Severity": "high", "Signal": "churn", "Summary": "x", "Evidence": [], **common, **sources},
    ]
    assert report.lines == ["  INFO: Wrote 1 new drift signal(s) to DRIFT.md", "  INFO: Wrote 2 new drift signal(s) to DRIFT.md"]


def _blk(block_id: str, status: str) -> str:
    return f"[{block_id}]\nType: Decision\nDate: 2026-01-01\nStatement: s {block_id}\nStatus: {status}\n\n"


def test_the_scan_loads_only_admitted_blocks_and_names_the_file_of_each(ws: str) -> None:
    from mind_mem.intel_scan import load_all

    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as handle:
        handle.write(_blk(D1, "active") + _blk(D2, "tombstoned") + _blk(D3, "active"))
    data = load_all(ws)
    assert [b["_id"] for b in data["decisions"]] == [D1, D3]
    assert {b["_source_file"] for b in data["decisions"]} == {os.path.join("decisions", "DECISIONS.md")}
    for key, blocks in data.items():
        for block in blocks:
            assert not os.path.isabs(block["_source_file"]) and not block["_source_file"].startswith(".."), (key, block["_source_file"])
    assert "decisions" in data and "contradictions" in data and "drift" in data


def test_repeated_incidents_keep_distinct_classes_on_the_same_day(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_drift

    report = IntelReport()
    first = {"severity": "high", "signal": "repeated_incidents", "summary": "cause A", "evidence": [D1]}
    second = {**first, "summary": "cause B", "evidence": [D2]}
    third = {**second, "evidence": [D3]}
    write_drift([first], ws, report)
    write_drift([first, second, second, third], ws, report)
    write_drift([second, first, third], ws, report)
    rows = _public(ws, "intelligence/DRIFT.md")
    assert [(row["Summary"], row["Evidence"]) for row in rows] == [
        ("cause A", [D1]),
        ("cause B", [D2]),
        ("cause B", [D3]),
    ]
