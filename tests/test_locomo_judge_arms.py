# Copyright 2026 STARGA, Inc.
"""The LoCoMo judge harness passes both arms through, and changes nothing when off.

Recall, the answerer and the judge are replaced by scripted stubs; the
scripted answerer returns the packed context, so each record shows exactly
what the answerer would have seen.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import pytest

_BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

import bench_arms  # noqa: E402
import locomo_judge as lj  # noqa: E402
from test_bench_arms import SAMPLE, _hit  # noqa: E402

RANKED = [_hit("D2:1", "The cat is called Miso."), _hit("D1:1", "I adopted a cat."), _hit("D1:2", "What is its name?", "Noah")]


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    limits: list[int] = []

    def fake_recall(workspace: str, question: str, limit: int, active_only: bool) -> list[dict]:
        limits.append(limit)
        return [dict(h) for h in RANKED[:limit]]

    monkeypatch.setattr(lj, "recall", fake_recall)
    monkeypatch.setattr(lj, "detect_query_type", lambda q: "single-hop")
    monkeypatch.setattr(lj, "CATEGORY_NAMES", {1: "single-hop"})
    monkeypatch.setattr(lj, "answer_question", lambda q, ctx, adv, model: ctx)
    monkeypatch.setattr(lj, "judge_answer", lambda *a, **k: {"score": 100, "reason": "scripted"})
    for name in ("MIND_MEM_SELF_CONSISTENCY", "MIND_MEM_TWO_STAGE", "MIND_MEM_PREJUDGE", "MIND_MEM_VERIFY"):
        monkeypatch.delenv(name, raising=False)
    return limits


def _run(arms: argparse.Namespace | None, top_k: int = 3) -> list[dict]:
    sample = dict(SAMPLE, qa=[{"question": "What is the cat called?", "answer": "Miso", "category": 1}])
    kwargs = {} if arms is None else {"arms": arms}
    return lj.evaluate_sample_with_judge(sample, "/nonexistent", top_k=top_k, rate_limit_delay=0, **kwargs)


def _arms(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    bench_arms.add_arm_args(parser)
    return parser.parse_args(list(argv))


def test_arms_off_is_byte_identical(scripted: list[int]) -> None:
    base = json.dumps(_run(None))
    assert json.dumps(_run(_arms())) == base
    assert scripted == [3, 3]


def test_time_order_arm_reaches_the_answerer(scripted: list[int]) -> None:
    ctx = _run(_arms("--evidence-time-order", "all"))[0]["generated_answer"]
    assert ctx.index("Source: D1:1") < ctx.index("Source: D1:2") < ctx.index("Source: D2:1")
    off = _run(None)[0]["generated_answer"]
    assert off.index("Source: D2:1") < off.index("Source: D1:1")


def test_window_arm_reaches_the_answerer(scripted: list[int]) -> None:
    rec = _run(_arms("--recent-window", "2"))[0]
    assert scripted == [5]  # widened by the window
    assert rec["context_blocks"] == 3
    ctx = rec["generated_answer"]
    assert "Source: D2:2" in ctx and "Source: D2:3" in ctx and "Source: D2:1" not in ctx


def test_cli_registers_both_arms() -> None:
    out = subprocess.run(
        [sys.executable, os.path.join(_BENCH, "locomo_judge.py"), "--help"], capture_output=True, text=True, encoding="utf-8", check=True
    )
    assert "--evidence-time-order" in out.stdout and "--recent-window" in out.stdout


def _orchestrate(monkeypatch: pytest.MonkeyPatch, tmp_path, *flags: str) -> tuple[list[list[str]], dict]:
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    out = tmp_path / "out.json"
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["locomo_judge.py", "--dry-run", "--output", str(out), *flags])
    lj.main()
    return [c for c in calls if "--single-conv" in c], json.loads(out.read_text(encoding="utf-8"))


def test_orchestrator_passes_the_arms_to_each_conversation(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    child, card = _orchestrate(monkeypatch, tmp_path, "--evidence-time-order", "all", "--recent-window", "2")
    assert child and child[0][-4:] == ["--evidence-time-order", "all", "--recent-window", "2"]
    assert card["arms"] == {"evidence_time_order": "all", "recent_window": 2}


def test_orchestrator_with_arms_off_adds_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    child, card = _orchestrate(monkeypatch, tmp_path)
    assert child and not any(flag in child[0] for flag in ("--evidence-time-order", "--recent-window"))
    assert "arms" not in card
