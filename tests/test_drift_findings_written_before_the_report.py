# Copyright 2026 STARGA, Inc.
"""A drift finding is written with the sources it names before the run report is used.

The report is used only for the closing summary line, after the governed write. So a run whose report
object cannot take that line still leaves each finding on disk with its ``DerivedFrom`` field, and an
erase of a named source reaches it.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mind_mem.block_parser import parse_file
from mind_mem.init_workspace import init
from mind_mem.intel_scan import write_drift


@pytest.mark.parametrize("report", [None, {}, ""], ids=["none", "empty-dict", "empty-text"])
def test_a_drift_finding_names_its_sources_before_the_report_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report: object
) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    signal = {"severity": "medium", "signal": "stale_decisions", "summary": "s", "evidence": ["D-20260101-881", 7, ""]}
    with pytest.raises(AttributeError, match="info_msg"):
        write_drift([signal], ws, report)
    names = [block.get("DerivedFrom") for block in parse_file(os.path.join(ws, "intelligence", "DRIFT.md"))]
    assert names == ["D-20260101-881"]
