# Copyright 2026 STARGA, Inc.
"""Review-after dates (``v4.agent_ergonomics``), entered through ``mm review``."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _ergonomics_ws import make_workspace, run_mm, set_flag, tree_digest, workspace_env

os.environ.setdefault("HF_HUB_OFFLINE", "1")

NOW = "2026-12-17T12:00:00+00:00"
BLOCKS = (
    ("D-20200101-001", "2020-01-01", "Ship the ledger on PostgreSQL.", "ReviewAfter: 2026-06-01"),
    ("D-20200101-002", "2020-01-01", "Keep the ledger append-only.", "ReviewAfter: 2099-01-01"),
    ("D-20200101-003", "2020-01-01", "Bill in whole cents.", ""),
    ("D-20200101-004", "2020-01-01", "Quarantined ledger import.", "ReviewAfter: 2026-01-01"),
    ("D-20200101-005", "2020-01-01", "Round half to even.", "ReviewAfter: someday"),
    ("T-20200101-001", "2020-01-01", "Migrate the ledger.", ""),
    ("T-20991201-001", "2099-12-01", "Retire the old ledger.", ""),
)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    from mind_mem import review_cli

    monkeypatch.setattr(review_cli, "_now_iso", lambda: NOW)
    workspace = make_workspace(tmp_path, blocks=())
    decisions, tasks = ["# Decisions", ""], ["# Tasks", ""]
    for block_id, day, statement, extra in BLOCKS:
        status = "quarantined" if "Quarantined" in statement else "active"
        lines = [f"[{block_id}]", f"Date: {day}", f"Statement: {statement}", f"Status: {status}", "Tags: billing"]
        (tasks if block_id.startswith("T-") else decisions).extend([*lines, *([extra] if extra else []), ""])
    Path(workspace, "decisions", "DECISIONS.md").write_text("\n".join(decisions), encoding="utf-8")
    Path(workspace, "tasks", "TASKS.md").write_text("\n".join(tasks), encoding="utf-8")
    return workspace


def _review(workspace: str) -> dict:
    code, out, err = run_mm(workspace, "review", "--json")
    assert code == 0, err
    return json.loads(out)


def test_passed_dates_join_the_review_queue_as_reverify(ws: str) -> None:
    rows = {row["block_id"]: row for row in _review(ws)["reverify"]}
    assert set(rows) == {"D-20200101-001", "D-20200101-005", "T-20200101-001"}
    assert rows["D-20200101-001"] == {
        "block_id": "D-20200101-001",
        "review_after": "2026-06-01",
        "source": "field",
        "statement": "Ship the ledger on PostgreSQL.",
        "action": "re-verify",
    }
    assert rows["D-20200101-005"]["source"] == "unreadable"


def test_tasks_get_a_default_and_decisions_get_none(ws: str) -> None:
    rows = {row["block_id"]: row for row in _review(ws)["reverify"]}
    assert rows["T-20200101-001"]["source"] == "default"
    assert rows["T-20200101-001"]["review_after"] == "2020-01-31"
    assert "D-20200101-003" not in rows
    assert "T-20991201-001" not in rows


def test_a_withheld_block_is_never_listed(ws: str) -> None:
    assert "D-20200101-004" not in {row["block_id"] for row in _review(ws)["reverify"]}


def test_the_text_listing_shows_the_reverify_panel(ws: str) -> None:
    code, out, _ = run_mm(ws, "review")
    assert code == 0
    assert "Re-verify (3):" in out
    assert "T-20200101-001  since 2020-01-31 (task default)" in out


def test_review_is_read_only_and_recall_rank_is_unchanged(ws: str, tmp_path: Path) -> None:
    from mind_mem.recall import recall

    before = tree_digest(ws)
    _review(ws)
    assert tree_digest(ws) == before
    with workspace_env(ws):
        ranked = [r["_id"] for r in recall(ws, "ledger", limit=10)]
    assert "D-20200101-001" in ranked
    plain = Path(ws, "decisions", "DECISIONS.md")
    plain.write_text(
        "\n".join(line for line in plain.read_text(encoding="utf-8").splitlines() if not line.startswith("ReviewAfter:")), encoding="utf-8"
    )
    with workspace_env(ws):
        assert [r["_id"] for r in recall(ws, "ledger", limit=10)] == ranked


def test_off_the_listing_is_unchanged(ws: str) -> None:
    from mind_mem.review_queue import load_queue, queue_health
    from mind_mem.review_render import render_queue

    set_flag(ws, False)
    payload = _review(ws)
    assert set(payload) == {"queue", "health", "now"}
    code, out, _ = run_mm(ws, "review")
    assert code == 0
    assert out == render_queue(load_queue(ws, limit=None), queue_health(ws), now_iso=NOW) + "\n"
