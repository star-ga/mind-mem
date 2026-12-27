# Copyright 2026 STARGA, Inc.
"""More states that a stopped step leaves: the store of tool outputs, a busy lock in a scan, a cut receipt."""

from __future__ import annotations

import os
import sys

import pytest
from test_a_killed_apply_gets_its_receipt import _killed, _results
from test_landed_text_is_verified import ws as apply_ws  # noqa: F401  (a fixture)
from test_summary_waits_for_a_lock import _links, _write, transcript, ws  # noqa: F401  (fixtures)

from mind_mem import intel_scan, workspace_registry
from mind_mem.mind_filelock import LockTimeout
from mind_mem.tool_output.store import ToolOutputStore
from mind_mem.wal_resolve import wal_replay


@pytest.mark.parametrize("name", ["home", "clone"])
def test_only_the_home_store_of_a_tool_output_is_no_workspace(name: str, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Windows reads the home folder from here
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    folder = tmp_path / name
    path = folder / ".mind-mem" / "tool_outputs.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    store = ToolOutputStore(None if name == "home" else str(path))
    store.store_and_summarize("one line\n", "test", 0, ts="2026-01-01T00:00:00Z")
    assert path.exists()
    assert workspace_registry.holds_memory(str(folder)) is (name == "clone")


def test_a_scan_that_waits_too_long_says_so_in_one_line(ws: str, monkeypatch: pytest.MonkeyPatch, capsys) -> None:  # noqa: F811
    def busy(*_args: object, **_kwargs: object) -> None:
        raise LockTimeout("Lock timeout (10.0s) for: CONTRADICTIONS.md.lock")

    monkeypatch.setattr(intel_scan, "write_contradictions", busy)
    monkeypatch.setattr(sys, "argv", ["mind-mem-scan", ws])
    with pytest.raises(SystemExit) as end:
        intel_scan.main()
    said = [line for line in capsys.readouterr().err.splitlines() if line.startswith("ERROR: ")]
    assert end.value.code == 1 and len(said) == 1 and "CONTRADICTIONS.md.lock" in said[0]


def test_a_receipt_whose_last_line_was_cut_is_completed(apply_ws: str) -> None:  # noqa: F811
    _killed(apply_ws, "apply_receipt", "apply")
    snap, _ = _results(apply_ws)
    with open(os.path.join(snap, "APPLY_RECEIPT.md"), "a", encoding="utf-8") as handle:
        handle.write("PostChecks:\nDelta:\nResult: appl")
    assert wal_replay(apply_ws)[0]
    assert _results(apply_ws)[1][-1] == "Result: applied"
