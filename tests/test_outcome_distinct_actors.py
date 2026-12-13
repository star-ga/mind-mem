"""Outcome corroboration counts distinct reporters, not report rows.

A block is "corroborated" when successful outcomes confirm it. Before this
gate, the signal counted ROWS: one ``actor_id`` filing three distinct
success reports reached the threshold alone. Corroboration means
independent confirmation, so it now counts DISTINCT ``actor_id`` values.
A blank ``actor_id`` is the one anonymous actor (the same rule the
calibration projection uses), so unattributed reports add at most one.

Every negative test has a positive control at the same volume.
"""

from __future__ import annotations

import os

import pytest

from mind_mem.calibration import CalibrationManager
from mind_mem.init_workspace import init
from mind_mem.outcome_attribution import MIN_OUTCOME_EVIDENCE, outcome_stats, report_outcome

_ID = "D-20261212-101"
_STAMP = "2026-12-12T09:00:00Z"

_DECISIONS_BODY = f"""
[{_ID}]
Date: 2026-12-12
Status: active
Scope: global
Statement: Distinct actor corroboration fixture entry
Rationale: Distinct actor regression fixture
Tags: outcome-actors
"""


@pytest.fixture()
def ws(tmp_path) -> str:
    workspace = str(tmp_path / "ws")
    os.makedirs(workspace)
    init(workspace)
    with open(os.path.join(workspace, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as fh:
        fh.write(_DECISIONS_BODY)
    return workspace


def _report(ws: str, verdict: str, actor: str, index: int) -> None:
    report_outcome(ws, [_ID], verdict, task_id=f"{actor or 'anon'}-{verdict}-{index}", actor_id=actor, recorded_at=_STAMP)


def _signal_corroborated(ws: str) -> bool:
    return CalibrationManager(ws).get_outcome_signals([_ID])[_ID].corroborated


def _report_corroborated(ws: str) -> bool:
    return _ID in {row["block_id"] for row in outcome_stats(ws)["corroborated"]}


def test_one_actor_cannot_corroborate_alone(ws: str) -> None:
    for index in range(MIN_OUTCOME_EVIDENCE):
        _report(ws, "success", "pumper", index)
    signal = CalibrationManager(ws).get_outcome_signals([_ID])[_ID]
    assert signal.success == MIN_OUTCOME_EVIDENCE  # every row is still counted
    assert signal.corroborated is False
    assert _report_corroborated(ws) is False


def test_threshold_of_distinct_actors_corroborates(ws: str) -> None:
    for index in range(MIN_OUTCOME_EVIDENCE):
        _report(ws, "success", f"actor-{index}", index)
    assert _signal_corroborated(ws) is True
    assert _report_corroborated(ws) is True


def test_one_actor_short_of_the_threshold_does_not_corroborate(ws: str) -> None:
    for index in range(MIN_OUTCOME_EVIDENCE - 1):
        for repeat in range(5):
            _report(ws, "success", f"actor-{index}", repeat)
    assert _signal_corroborated(ws) is False
    assert _report_corroborated(ws) is False


def test_anonymous_reports_add_at_most_one_actor(ws: str) -> None:
    for index in range(10):
        _report(ws, "success", "", index)
    assert _signal_corroborated(ws) is False
    # Anonymous plus (threshold - 2) named actors is one short: anonymous is ONE.
    for index in range(MIN_OUTCOME_EVIDENCE - 2):
        _report(ws, "success", f"named-{index}", index)
    assert _signal_corroborated(ws) is False
    assert _report_corroborated(ws) is False
    # Positive control: one more named actor reaches the threshold, so the
    # anonymous reports counted as exactly one actor, not as zero.
    _report(ws, "success", "named-last", 0)
    assert _signal_corroborated(ws) is True
    assert _report_corroborated(ws) is True


def test_one_actor_filing_failures_is_one_dissent(ws: str) -> None:
    for index in range(MIN_OUTCOME_EVIDENCE):
        _report(ws, "success", f"actor-{index}", index)
    for repeat in range(10):
        _report(ws, "failure", "detractor", repeat)
    assert _signal_corroborated(ws) is True
    # Positive control: dissent from as many distinct actors removes it.
    for index in range(MIN_OUTCOME_EVIDENCE - 1):
        _report(ws, "failure", f"critic-{index}", index)
    assert _signal_corroborated(ws) is False
