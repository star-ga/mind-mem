# Copyright 2026 STARGA, Inc.
"""``mm skill optimize`` stores the id of a signal that is there already in the row of its mutation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _ended import run_until

from mind_mem import mm_cli
from mind_mem.init_workspace import init
from mind_mem.skill_opt.history import HistoryStore
from mind_mem.storage import get_block_store

#: The command with a fleet that answers at once: each run proposes the mutation that the environment names.
STUBS = """
import os
from types import SimpleNamespace
from mind_mem.skill_opt import adapters, analyzer, fleet_bridge, mutator, test_runner, validator
from mind_mem.skill_opt._types import Mutation, SkillSpec, ValidationResult

def given(value):
    async def answer(*_args, **_kwargs):
        return value
    return answer

async def mutations(*_args, **_kwargs):
    name = os.environ["MUTATION"]
    return [Mutation(name, "skill-a", "0" * 64, f"the text of {name}", "why")] if name else []

async def verdict(_spec, mutation, *_args, **_kwargs):
    return ValidationResult(mutation.mutation_id, "skill-a", 0.5, 0.75, True, critic_votes={"a": True, "b": True, "c": True})

STUBBED = [
    (adapters, "discover_all", lambda _sources: [SkillSpec("skill-a", "claude", "/x", "md", "a", "a", "body")]),
    (analyzer, "aggregate_analysis", lambda *_args, **_kwargs: {"consensus_score": 0.5}),
    (analyzer, "analyze_skill", given([])),
    (fleet_bridge, "FleetBridge", SimpleNamespace),
    (mutator, "propose_mutations", mutations),
    (test_runner, "generate_test_cases", given([])),
    (test_runner, "run_tests", given([])),
    (validator, "validate_mutation", verdict),
]
"""
COMMAND = (
    STUBS
    + """
for owner, name, value in STUBBED:
    setattr(owner, name, value)
from mind_mem import mm_cli
mm_cli.main(["skill", "optimize", "skill-a"])
"""
)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    monkeypatch.setenv("MUTATION", "M-first")
    names: dict = {}
    exec(STUBS, names)  # noqa: S102 -- the text above
    for owner, name, value in names["STUBBED"]:
        monkeypatch.setattr(owner, name, value)
    return path


def _signals(ws: str) -> dict[str, str]:
    return {b["Object"]: b["_id"] for b in get_block_store(ws).get_all(active_only=False) if b.get("Type") == "auto-capture-skill-mutation"}


def _row(ws: str, mutation: str) -> dict:
    with HistoryStore(os.path.join(ws, ".mind-mem-skill-opt", "history.db")) as store:
        return store.get_mutation(mutation) or {}


def _optimize(capsys: pytest.CaptureFixture[str]) -> dict:
    assert mm_cli.main(["skill", "optimize", "skill-a"]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("second", ["M-second", "", "M-first"], ids=["another mutation", "no mutation", "the same mutation"])
def test_the_next_run_links_the_signal_of_a_run_that_ended(ws: str, monkeypatch, capsys, second: str) -> None:
    run_until("mind_mem.skill_opt.history:HistoryStore.update_mutation_status", COMMAND, ws)
    signal = _signals(ws)["M-first"]
    assert not _row(ws, "M-first")["governance_signal_id"], "control: the signal is there, the row does not name it"
    monkeypatch.setenv("MUTATION", second)
    for _ in range(2):
        out = _optimize(capsys)
        row = _row(ws, "M-first")
        assert (row["governance_signal_id"], row["status"]) == (signal, "validated")
        assert _signals(ws)["M-first"] == signal
        assert (out["best_accepted"] or {}).get("governance_signal", "") == _signals(ws).get(second, "")
    assert len(_signals(ws)) == (2 if second == "M-second" else 1), "nothing is staged twice"


def test_a_signal_with_another_text_is_not_taken_for_the_one_of_the_row(ws: str, monkeypatch, capsys) -> None:
    run_until("mind_mem.skill_opt.history:HistoryStore.update_mutation_status", COMMAND, ws)
    path = Path(ws, "intelligence", "SIGNALS.md")
    text = path.read_text(encoding="utf-8")
    digest = next(b["ContentHash"] for b in get_block_store(ws).get_all(active_only=False) if b.get("Object") == "M-first")
    path.write_text(text.replace(digest, "0" * 16), encoding="utf-8")
    monkeypatch.setenv("MUTATION", "")
    _optimize(capsys)
    assert not _row(ws, "M-first")["governance_signal_id"]
