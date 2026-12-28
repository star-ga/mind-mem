# Copyright 2026 STARGA, Inc.
"""The contradiction check of an apply runs before its lock, and under the lock again whenever a byte that it read has changed.

Each case counts the runs of the check and says for each one whether the apply
held its lock. The verdict from before the lock serves only the same proposal,
the same settings and the same corpus texts.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest
from test_gate_checks_run_under_the_lock import NEW, _live, _quiet_apply, _set_contradiction, _stage_pair, ws  # noqa: F401  (ws: a fixture)
from test_undo_journal_crash_points import _env

from mind_mem import apply_engine, contradiction_detector, contradiction_verdict
from mind_mem.apply_engine import find_proposal

DECISIONS = os.path.join("decisions", "DECISIONS.md")
RIVAL = f"\n[D-20261225-001]\nDate: 2026-12-25\nStatus: active\nType: decision\nScope: global\nStatement: {NEW[1]}\n"
RIVAL += "Rationale: planned hours of the door\nSupersedes: none\nTags: x\nSources:\n- another program\n"


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """``before`` or ``under`` (the lock) for each run of the check."""
    out: list[str] = []
    state = {"held": "before"}
    real_check, real_settle = contradiction_detector.check_proposal_contradictions, apply_engine.settle_before_apply

    def check(*args: Any, **kwargs: Any) -> Any:
        out.append(state["held"])
        return real_check(*args, **kwargs)

    def settle(*args: Any) -> Any:  # the first step under the lock
        state["held"] = "under"
        return real_settle(*args)

    monkeypatch.setattr(contradiction_detector, "check_proposal_contradictions", check)
    monkeypatch.setattr(apply_engine, "settle_before_apply", settle)
    return out


def _when_the_lock_is_held(monkeypatch: pytest.MonkeyPatch, change: Callable[[], None]) -> None:
    """Another program makes *change* after the check before the lock and before the one under it."""
    held = apply_engine.settle_before_apply

    def settle(*args: Any) -> Any:
        change()
        return held(*args)

    monkeypatch.setattr(apply_engine, "settle_before_apply", settle)


def _append(path: str, text: str) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)


def test_the_check_runs_one_time_and_before_the_lock(ws: str, runs: list[str]) -> None:  # noqa: F811
    assert _quiet_apply(ws, _stage_pair(ws)[0])[0]
    assert runs == ["before"]


def test_the_tool_and_the_apply_share_one_check(ws: str, runs: list[str], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from mind_mem.audit_context import bind_current_agent
    from mind_mem.mcp.tools.governance import approve_apply

    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    with bind_current_agent("proposer"):
        pid = _stage_pair(ws)[0]
    with bind_current_agent("reviewer"):
        assert json.loads(approve_apply(pid, dry_run=False))["status"] == "applied"
    assert runs == ["before"]


def test_a_rival_that_lands_before_the_lock_is_seen_under_it(ws: str, runs: list[str], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pid = _stage_pair(ws)[0]
    _when_the_lock_is_held(monkeypatch, lambda: _append(os.path.join(ws, DECISIONS), RIVAL))
    assert _quiet_apply(ws, pid) == (False, "Blocked: contradictions detected")
    assert runs == ["before", "under"] and _live(ws) == [NEW[1]]


@pytest.mark.parametrize("name", [os.path.join("tasks", "TASKS.md"), "MEMORY.md", os.path.join("entities", "people.md"), "AGENTS.md"])
def test_a_change_of_any_file_that_is_compared_runs_the_check_again(
    ws: str,  # noqa: F811
    runs: list[str],
    name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = _stage_pair(ws)[0]
    _when_the_lock_is_held(monkeypatch, lambda: _append(os.path.join(ws, name), "\none more line\n"))
    _quiet_apply(ws, pid)
    assert runs == ["before", "under"]


def test_changed_settings_run_the_check_again(ws: str, runs: list[str], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    pid = _stage_pair(ws)[0]
    _when_the_lock_is_held(monkeypatch, lambda: _set_contradiction(ws, {"threshold": 0.1}))
    _quiet_apply(ws, pid)
    assert runs == ["before", "under"]


@pytest.mark.parametrize("folder", ["shared", os.path.join("agents", "bob"), "team notes", "."])
def test_every_folder_that_recall_can_read_is_an_input(ws: str, folder: str) -> None:  # noqa: F811
    """The table file and one that only the walk of the folder finds."""
    proposal = find_proposal(ws, _stage_pair(ws)[0])[0]
    seen = {contradiction_verdict._inputs(ws, proposal)}
    for name in ("DECISIONS.md", "MORE.md"):
        path = os.path.join(ws, folder, "decisions", name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        for _change in range(2):  # it appears, then it changes
            _append(path, RIVAL)
            seen.add(contradiction_verdict._inputs(ws, proposal))
    assert len(seen) == 5


def test_the_digest_covers_every_text_that_the_check_opens(ws: str) -> None:  # noqa: F811
    """An audit hook lists the Markdown and settings files that one check opens: each one is an input of the digest."""
    code = """
import os, sys
ws, pid = sys.argv[1:3]
from mind_mem import contradiction_detector, contradiction_verdict
from mind_mem.apply_engine import find_proposal
from mind_mem.audit_context import bind_current_agent
for folder in ("shared", "agents/bob", "team"):
    os.makedirs(os.path.join(ws, folder, "decisions"), exist_ok=True)
    open(os.path.join(ws, folder, "decisions", "DECISIONS.md"), "w").write("\\n[D-20261225-009]\\nStatus: active\\nStatement: door\\n")
proposal, opened = find_proposal(ws, pid)[0], set()
def hook(event, args):
    if event == "open" and str(args[0]).startswith(ws) and str(args[0]).endswith((".md", "mind-mem.json", "acl.json")):
        opened.add(os.path.relpath(str(args[0]), ws))
sys.addaudithook(hook)
with bind_current_agent("bob"):
    contradiction_detector.check_proposal_contradictions(ws, proposal)
seen = set(opened)
print(len(seen), sorted(seen - {os.path.normpath(name) for name in contradiction_verdict._texts(ws)}))
"""
    pid = _stage_pair(ws)[0]
    config = os.path.join(ws, "mind-mem.json")
    with open(config, encoding="utf-8") as handle:
        data = json.load(handle)
    data.setdefault("recall", {})["namespace_properties"] = {"team": {"reachability": "searchable", "floor": "none"}}
    with open(config, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    run = subprocess.run(
        [sys.executable, "-c", code, os.path.realpath(ws), pid], env=_env(), capture_output=True, encoding="utf-8", timeout=120
    )
    count, _, missed = run.stdout.strip().partition(" ")
    assert run.returncode == 0 and int(count) > 5 and missed == "[]", run.stdout + run.stderr[-2000:]


def test_a_file_that_goes_away_is_a_change(ws: str, tmp_path: Any) -> None:  # noqa: F811
    proposal = find_proposal(ws, _stage_pair(ws)[0])[0]
    before = contradiction_verdict._inputs(ws, proposal)
    assert before == contradiction_verdict._inputs(ws, proposal), "positive control: nothing changed"
    os.replace(os.path.join(ws, "MEMORY.md"), tmp_path / "MEMORY.md")
    assert contradiction_verdict._inputs(ws, proposal) != before


def test_a_write_during_the_check_leaves_no_verdict(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    proposal, runs = find_proposal(ws, _stage_pair(ws)[0])[0], []
    real = contradiction_detector.check_proposal_contradictions

    def written_meanwhile(*args: Any, **kwargs: Any) -> Any:
        runs.append(1)
        report = real(*args, **kwargs)
        if len(runs) == 1:
            _append(os.path.join(ws, DECISIONS), RIVAL)
        return report

    monkeypatch.setattr(contradiction_detector, "check_proposal_contradictions", written_meanwhile)
    with contradiction_verdict.remembering():
        assert not contradiction_verdict.check(ws, proposal)["has_contradictions"]
        assert contradiction_verdict.check(ws, proposal)["has_contradictions"]
    assert len(runs) == 2


def test_no_verdict_outlives_its_approval(ws: str) -> None:  # noqa: F811
    proposal = find_proposal(ws, _stage_pair(ws)[0])[0]
    with contradiction_verdict.remembering():
        contradiction_verdict.check(ws, proposal)
        assert contradiction_verdict._SEEN.get()
    assert contradiction_verdict._SEEN.get() is None


def test_a_corpus_that_is_no_plain_file_is_checked_under_the_lock(ws: str, runs: list[str], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from mind_mem import landed_text

    monkeypatch.setattr(landed_text, "in_markdown", lambda _ws: False)
    assert _quiet_apply(ws, _stage_pair(ws)[0])[0]
    assert runs == ["under"]
