# Copyright 2026 STARGA, Inc.
"""Each scanned file is mined, also with the content lifecycle policy on, and a validator names each dangling reference."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from _erase_doors import DER, LATE, SRC, make, write

POLICY = {"enabled": True, "content_categories": {"enabled": True, "ttl_days": {"infra": 30, "status": 7}}}
SIGNAL = "[{bid}]\nDate: 2026-01-01\nStatus: active\nExcerpt: see https://github.com/star-ga/{repo} now\n\n"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = make(tmp_path, monkeypatch)
    write(root, "tasks/TASKS.md", "")
    return root


def _decision(block_id: str, extra: str = "", status: str = "active") -> str:
    head = f"[{block_id}]\nDate: 2026-01-01\nStatus: {status}\nScope: global\nStatement: s\nRationale: r\n"
    return f"{head}Supersedes: none\nTags: x\nSources:\n- a\n{extra}\n"


def _report(ws: str) -> str:
    run = subprocess.run([sys.executable, "-m", "mind_mem.validate_py", ws], capture_output=True, text=True, encoding="utf-8")
    return run.stdout


def test_every_scanned_file_is_mined(ws: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem import entity_ingest

    write(ws, "intelligence/SIGNALS.md", SIGNAL.format(bid="SIG-20260101-001", repo="alphaone"))
    write(ws, f"memory/{date.today().isoformat()}.md", SIGNAL.format(bid="SIG-20260101-002", repo="betatwo"))
    monkeypatch.setattr(sys, "argv", ["entity_ingest", ws, "--dry-run"])
    entity_ingest.main()
    out = capsys.readouterr().out
    assert "alphaone" in out and "betatwo" in out, out


def test_the_dream_cycle_mines_a_daily_log_with_the_content_policy_on(ws: str) -> None:
    from mind_mem.dream_cycle import pass_entity_discovery

    path = Path(ws, "mind-mem.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("recall", {})["validity_gate"] = POLICY
    path.write_text(json.dumps(config), encoding="utf-8")
    write(ws, f"memory/{date.today().isoformat()}.md", SIGNAL.format(bid="SIG-20260101-009", repo="foozle"))
    assert "foozle" in [proposal.slug for proposal in pass_entity_discovery(ws)]


def test_an_unknown_status_of_the_first_block_is_refused(ws: str) -> None:
    write(ws, "decisions/DECISIONS.md", _decision(SRC, status="bogus") + _decision(LATE))
    assert f"invalid Status values in ['{SRC}']" in _report(ws)


def test_a_dangling_reference_of_the_first_live_block_is_named(ws: str) -> None:
    write(ws, "decisions/DECISIONS.md", _decision(LATE, "Note: see D-20260101-099\n") + _decision(DER, status="tombstoned"))
    assert "MISSING: D-20260101-099" in _report(ws)


def test_a_dangling_reference_in_the_first_line_of_a_file_is_named(ws: str) -> None:
    write(ws, "decisions/DECISIONS.md", _decision(LATE))
    write(ws, "summaries/weekly/a.md", "see D-20260101-098\n")
    assert "MISSING: D-20260101-098" in _report(ws)
