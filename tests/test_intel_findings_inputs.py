# Copyright 2026 STARGA, Inc.
"""The scan reads every corpus file under its own key, and a drift finding names its evidence in every state of the file."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init

FILES = {
    "decisions": ("decisions/DECISIONS.md", "D-20260101-901"),
    "tasks": ("tasks/TASKS.md", "T-20260101-901"),
    "projects": ("entities/projects.md", "PRJ-901"),
    "people": ("entities/people.md", "PER-901"),
    "tools": ("entities/tools.md", "TOOL-901"),
    "incidents": ("entities/incidents.md", "INC-901"),
    "contradictions": ("intelligence/CONTRADICTIONS.md", "C-20260101-901"),
    "drift": ("intelligence/DRIFT.md", "DREF-20260101-901"),
    "impact": ("maintenance/derived/IMPACT.md", "IMP-901"),
}


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return root


def _add(ws: str, rel: str, block_id: str) -> None:
    path = os.path.join(ws, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"\n[{block_id}]\nType: Note\nDate: 2026-01-01\nStatement: s {block_id}\nStatus: active\n\n")


def test_the_scan_loads_each_corpus_file_under_its_own_key(ws: str) -> None:
    from mind_mem.intel_scan import load_all

    for rel, block_id in FILES.values():
        _add(ws, rel, block_id)
    data = load_all(ws)
    assert sorted(data) == sorted(FILES)
    for key, (rel, block_id) in FILES.items():
        assert block_id in [b["_id"] for b in data[key]], (key, [b["_id"] for b in data[key]])
        assert all(b["_source_file"] == os.path.normpath(rel) for b in data[key]), key


def _drift(evidence: Any, signal: str = "stale_decisions") -> dict[str, Any]:
    return {"severity": "medium", "signal": signal, "summary": "s", "evidence": evidence}


def _names(ws: str) -> list[str | None]:
    return [b.get("DerivedFrom") for b in parse_file(os.path.join(ws, "intelligence", "DRIFT.md"))]


def test_each_signal_of_one_run_names_its_evidence(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_drift

    write_drift([_drift(["D-20260101-001"], "a"), _drift(["D-20260101-002", "D-20260101-003"], "b")], ws, IntelReport())
    assert _names(ws) == ["D-20260101-001", "D-20260101-002, D-20260101-003"]


def test_a_signal_names_its_evidence_with_no_findings_file_and_after_earlier_findings(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_drift

    os.remove(os.path.join(ws, "intelligence", "DRIFT.md"))
    write_drift([_drift(["D-20260101-001"], "first")], ws, IntelReport())
    write_drift([_drift(["D-20260101-001", "D-20260101-004"], "second")], ws, IntelReport())
    assert _names(ws) == ["D-20260101-001", "D-20260101-001, D-20260101-004"], "an id already in the file is named again"


def test_evidence_text_that_also_appears_in_the_id_path_or_signal_is_still_named(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_drift

    year = datetime.now().strftime("%Y")
    evidence = ["DREF", "intelligence", year, os.path.basename(ws), "summary", "D-20260101-005"]
    write_drift([_drift(evidence)], ws, IntelReport())
    assert _names(ws) == [", ".join(evidence)]


def test_evidence_given_as_text_or_a_tuple_is_written_as_a_list(ws: str) -> None:
    from mind_mem.intel_scan import IntelReport, write_drift

    write_drift([_drift(("D-20260101-006", 7), "t"), _drift("D-7", "s")], ws, IntelReport())
    blocks = parse_file(os.path.join(ws, "intelligence", "DRIFT.md"))
    assert [b["Evidence"] for b in blocks] == [["D-20260101-006", "7"], ["D", "-", "7"]]


def test_an_empty_workspace_name_writes_the_finding_in_the_current_directory(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.intel_scan import IntelReport, write_drift

    monkeypatch.chdir(ws)
    write_drift([_drift(["D-20260101-007"], "here")], "", IntelReport())
    assert _names(ws) == ["D-20260101-007"]
