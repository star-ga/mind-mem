# Copyright 2026 STARGA, Inc.
"""A store error in the recompaction of the dream cycle is named in the summary, and the other passes go on."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from mind_mem import dream_cycle, recompact_cli
from mind_mem.block_create import BlockStoreError
from mind_mem.init_workspace import init


@pytest.fixture
def ws(tmp_path: Path) -> str:
    root = str(tmp_path / "ws")
    init(root)
    return root


def _summary(ws: str) -> str:
    found = [p for p in Path(ws, "memory").rglob("*.md") if "Dream Cycle" in p.read_text(encoding="utf-8")]
    assert len(found) == 1, found
    return found[0].read_text(encoding="utf-8")


def test_a_store_error_for_one_block_is_named_and_the_others_go_on(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def make(_workspace: str, block_id: str, **_options: Any) -> dict[str, Any]:
        if block_id == "D-20260107-001":
            raise BlockStoreError("the store does not answer")
        if block_id == "D-20260107-002":
            raise recompact_cli.RecompactError("active block not found: D-20260107-002")
        return {"status": "proposal", "source_ids": [block_id, "D-20260107-009"], "input_digest": "ab" * 32}

    monkeypatch.setattr(recompact_cli, "make_recompact_proposal", make)
    ids = ["D-20260107-001", "D-20260107-002", "D-20260107-003"]
    report = dream_cycle.run_dream_cycle(ws, auto_repair=True, recompact_ids=ids)
    assert [p["status"] for p in report.recompaction_proposals] == ["failed", "refused", "proposal"]
    assert report.errors == ("Recompaction of D-20260107-001 failed: BlockStoreError: the store does not answer",)
    text = _summary(ws)
    for named in (
        report.errors[0],
        "`refused` for `D-20260107-002`: RecompactError: active block not found",
        "`proposal` for 2 source blocks",
    ):
        assert named in text, text
    assert "Pass 6: Auto-Repair" in text


def test_a_pass_that_cannot_start_is_named_too(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: Any, **_options: Any) -> list[dict[str, Any]]:
        raise BlockStoreError(f"no connection below {os.path.join(ws, 'memory')}")

    monkeypatch.setattr(dream_cycle, "pass_recompaction", broken)
    report = dream_cycle.run_dream_cycle(ws, recompact_ids=["D-20260107-001"])
    assert len(report.errors) == 1 and report.errors[0].startswith("Recompaction failed: BlockStoreError") and ws not in report.errors[0]
    assert report.errors[0] in _summary(ws)
