# Copyright 2026 STARGA, Inc.
"""The entity scan of the command line: each scanned file is named in its strip warning, and a released block is read.

The scan sanitizes each file and blanks each withheld block, through the admission of its own workspace, so a
block that a governance release admits gives its entities, and the operator warning about stripped invisible
code points names the file they came from.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from mind_mem import entity_ingest
from mind_mem.block_store import _render_block
from mind_mem.init_workspace import init

SIGNAL = "INBOX-20260101-002"


def _scan(ws: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    monkeypatch.setattr(sys, "argv", ["mind-mem-entities", str(ws), "--dry-run"])
    entity_ingest.main()
    return capsys.readouterr().out


def _workspace(tmp_path: Path, signals: str) -> Path:
    ws = tmp_path / "ws"
    init(str(ws))
    (ws / "intelligence" / "SIGNALS.md").write_text(signals, encoding="utf-8")
    return ws


def test_the_strip_warning_names_the_scanned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    ws = _workspace(tmp_path, "Notes on https://github.com/acme/wid​get today.\n")
    with caplog.at_level(logging.WARNING, logger="mind_mem.codepoint_sanitize"):
        _scan(ws, monkeypatch, capsys)
    sources = [getattr(r, "source", None) for r in caplog.records if r.getMessage() == "invisible_codepoints_stripped"]
    assert sources == ["SIGNALS.md"], f"the strip warning does not name the scanned file: {sources}"


def test_a_released_pending_block_gives_its_entities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pending = {"_id": SIGNAL, "Statement": "see https://github.com/acme/zebrafish", "Date": "2026-01-01", "Status": "pending"}
    ws = _workspace(tmp_path, _render_block(pending))
    assert "zebrafish" not in _scan(ws, monkeypatch, capsys), "positive control: a pending block was mined"
    release = {"_id": "D-20260102-001", "Statement": "Release approved.", "Date": "2026-01-02", "Status": "active", "Releases": [SIGNAL]}
    (ws / "decisions" / "DECISIONS.md").write_text(_render_block(release), encoding="utf-8")
    assert "zebrafish" in _scan(ws, monkeypatch, capsys), "a released block was blanked from the scan"
