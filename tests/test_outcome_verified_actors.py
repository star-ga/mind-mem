"""Corroboration counts VERIFIED actors: an actor the transport did not bind is the one anonymous actor.

A declared ``actor_id`` with no bound principal is kept in the row for audit
and nothing else. Identities fold as approvals do (strip, casefold, blank).
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

import pytest

from mind_mem.audit_context import bind_current_agent
from mind_mem.calibration import CalibrationManager
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace
from mind_mem.outcome_actors import _counted_actor, init_outcome_schema
from mind_mem.outcome_attribution import report_outcome

_ID = "D-20261212-101"
_STAMP = "2026-12-12T09:00:00Z"


@pytest.fixture()
def ws(tmp_path: Any) -> str:
    path = str(tmp_path / "ows")
    os.makedirs(path)
    init(path)
    with open(os.path.join(path, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as fh:
        fh.write(f"\n[{_ID}]\nDate: 2026-12-12\nStatus: active\nScope: global\nStatement: s\nRationale: r\nTags: t\n")
    return path


def _signal(ws: str) -> Any:
    return CalibrationManager(ws).get_outcome_signals([_ID])[_ID]


def _rows(ws: str) -> list[tuple[str, int]]:
    with sqlite3.connect(os.path.join(ws, ".mind-mem-index", "recall.db")) as conn:
        return list(conn.execute("SELECT actor_id, actor_verified FROM recall_outcome ORDER BY task_id"))


def test_one_unbound_mcp_caller_cannot_corroborate_alone(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review reproduction: no transport identity, three declared actor ids."""
    from mind_mem.mcp.tools.calibration import report_outcome as mcp_report

    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    with use_workspace(ws):
        for i, actor in enumerate(("a1", "a2", "a3")):
            assert "error" not in json.loads(mcp_report(block_ids=[_ID], outcome="success", task_id=f"t{i}", actor_id=actor))
        assert (_signal(ws).success, _signal(ws).success_actors, _signal(ws).corroborated) == (3, 1, False)
        assert _rows(ws) == [("a1", 0), ("a2", 0), ("a3", 0)]  # the declared values are kept for audit
        for i, actor in enumerate(("a1", "a2", "a3")):  # positive control: three bound callers corroborate
            with bind_current_agent(actor):
                mcp_report(block_ids=[_ID], outcome="success", task_id=f"v{i}", actor_id=actor)
    assert _signal(ws).success_actors == 4 and _signal(ws).corroborated is True


def test_case_variants_of_anonymous_are_one_actor(ws: str) -> None:
    """Review reproduction: '', 'Anonymous' and 'ANONYMOUS ' were three actors."""
    for i, actor in enumerate(("", "Anonymous", "ANONYMOUS ")):
        with bind_current_agent(actor):
            report_outcome(ws, [_ID], "success", task_id=f"x{i}", actor_id=actor, recorded_at=_STAMP)
    assert (_signal(ws).success_actors, _signal(ws).corroborated) == (1, False)


def test_unbound_blank_and_anonymous_reports_are_stored_unverified(ws: str) -> None:
    """Review reproduction: with no bound principal, '' and every case of 'anonymous' were stored as verified."""
    for actor in ("", "anonymous", "Anonymous", "ANONYMOUS"):
        report_outcome(ws, [_ID], "success", task_id="same", actor_id=actor, recorded_at=_STAMP, project_to_calibration=True)
    assert {verified for _actor, verified in _rows(ws)} == {0}
    with sqlite3.connect(os.path.join(ws, ".mind-mem-index", "recall.db")) as conn:
        votes = conn.execute("SELECT COUNT(*) FROM calibration_feedback WHERE block_id = ?", (_ID,)).fetchone()[0]
    assert votes == 1  # one unbound reporter, one calibration vote


def test_a_verified_actor_differing_only_in_case_is_one_actor(ws: str) -> None:
    for i, (bound, actor) in enumerate((("dana", "dana"), ("Dana", "Dana"), ("DANA ", "dana"))):
        with bind_current_agent(bound):
            report_outcome(ws, [_ID], "success", task_id=f"d{i}", actor_id=actor, recorded_at=_STAMP)
    assert _signal(ws).success_actors == 1


def test_a_bound_caller_declaring_another_actor_is_unverified(ws: str) -> None:
    with bind_current_agent("alice"):
        for i, actor in enumerate(("bob", "carol", "erin")):
            report_outcome(ws, [_ID], "success", task_id=f"b{i}", actor_id=actor, recorded_at=_STAMP)
    assert _signal(ws).success_actors == 1 and all(verified == 0 for _actor, verified in _rows(ws))


def test_a_verified_replay_upgrades_an_unverified_row(ws: str) -> None:
    """An unbound caller cannot pre-record a payload so the verified report of it is a no-op."""
    report_outcome(ws, [_ID], "success", task_id="same", actor_id="dana", recorded_at=_STAMP)
    with bind_current_agent("dana"):
        report_outcome(ws, [_ID], "success", task_id="same", actor_id="dana", recorded_at=_STAMP)
        again = report_outcome(ws, [_ID], "success", task_id="same", actor_id="dana", recorded_at=_STAMP)
    assert _rows(ws) == [("dana", 1)] and again["recorded"] == 0  # one row, verified; a second replay changes nothing
    report_outcome(ws, [_ID], "success", task_id="same", actor_id="dana", recorded_at=_STAMP)
    assert _rows(ws) == [("dana", 1)]  # an unverified replay never downgrades it


def test_the_projection_gives_unverified_reporters_one_vote(ws: str) -> None:
    for i, actor in enumerate(("p1", "p2", "p3")):
        report_outcome(ws, [_ID], "success", task_id=f"p{i}", actor_id=actor, recorded_at=_STAMP, project_to_calibration=True)
    with sqlite3.connect(os.path.join(ws, ".mind-mem-index", "recall.db")) as conn:
        votes = list(conn.execute("SELECT query_id FROM calibration_feedback WHERE block_id = ?", (_ID,)))
    assert votes == [("outcome:anonymous",)]


def test_an_older_table_gains_the_column_and_its_rows_stay_unverified(tmp_path: Any) -> None:
    conn = sqlite3.connect(str(tmp_path / "old.db"))
    conn.execute(
        "CREATE TABLE recall_outcome (outcome_id TEXT NOT NULL, block_id TEXT NOT NULL, outcome TEXT NOT NULL, "
        "query_id TEXT NOT NULL DEFAULT '', task_id TEXT NOT NULL DEFAULT '', actor_id TEXT NOT NULL DEFAULT '', "
        "session_id TEXT NOT NULL DEFAULT '', tool_id TEXT NOT NULL DEFAULT '', evidence TEXT NOT NULL DEFAULT '', "
        "payload_hash TEXT NOT NULL, recorded_at TEXT NOT NULL, PRIMARY KEY (outcome_id, block_id))"
    )
    conn.executemany(
        "INSERT INTO recall_outcome VALUES (?, ?, 'success', '', '', ?, '', '', '', 'h', 't')", [(f"o{i}", _ID, f"a{i}") for i in range(3)]
    )
    from mind_mem.outcome_actors import read_actor_signals

    assert read_actor_signals(conn)[_ID].success_actors == 1  # read before the migration: no verified row
    init_outcome_schema(conn)
    init_outcome_schema(conn)  # idempotent
    assert [row[0] for row in conn.execute("SELECT actor_verified FROM recall_outcome")] == [0, 0, 0]
    assert read_actor_signals(conn)[_ID].success_actors == 1
    conn.close()


@pytest.mark.parametrize(
    ("actor", "verified", "counted"),
    [
        ("alice", True, "alice"),
        (" Alice ", True, "alice"),
        ("alice", False, "anonymous"),
        ("", True, "anonymous"),
        ("ANONYMOUS", True, "anonymous"),
    ],
)
def test_counted_actor(actor: str, verified: bool, counted: str) -> None:
    assert _counted_actor(actor, verified) == counted


_SEP = "\x1f"


def test_a_separator_in_a_field_cannot_upgrade_another_actor(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review reproduction: unbound rows name bob and carol, then bound alice replays payloads built to share their ids."""
    from mind_mem.mcp.tools.calibration import report_outcome as mcp_report

    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    calls: list[dict[str, Any]] = []
    with use_workspace(ws):
        for victim in ("bob", "carol"):
            calls.append(
                json.loads(
                    mcp_report(block_ids=[_ID], outcome="success", task_id="t", actor_id=victim, session_id=f"s1{_SEP}alice{_SEP}s2")
                )
            )
        with bind_current_agent("alice"):
            for victim in ("bob", "carol"):
                tid = f"t{_SEP}{victim}{_SEP}s1"
                calls.append(json.loads(mcp_report(block_ids=[_ID], outcome="success", task_id=tid, actor_id="alice", session_id="s2")))
            assert "error" not in json.loads(mcp_report(block_ids=[_ID], outcome="success", task_id="own", actor_id="alice"))
    assert all("error" in out for out in calls)  # every field that holds a control character is refused
    assert (_signal(ws).success_actors, _signal(ws).corroborated) == (1, False)


def test_the_outcome_id_has_no_separator_collision() -> None:
    from mind_mem.outcome_attribution import canonical_outcome_id

    left = canonical_outcome_id([_ID], "success", task_id="t", actor_id="bob", session_id=f"s1{_SEP}alice{_SEP}s2")
    right = canonical_outcome_id([_ID], "success", task_id=f"t{_SEP}bob{_SEP}s1", actor_id="alice", session_id="s2")
    assert left != right
    assert canonical_outcome_id(["a\x1eb"], "success") != canonical_outcome_id(["a", "b"], "success")


@pytest.mark.parametrize("field", ["query_id", "run_id", "task_id", "actor_id", "session_id", "tool_id", "evidence"])
@pytest.mark.parametrize("char", ["\x00", "\n", "\r", "\x1e", "\x1f", "\x7f", "\x85"])
def test_every_field_refuses_a_control_character(ws: str, field: str, char: str) -> None:
    with pytest.raises(ValueError, match=f"{field} must not contain a control character"):
        report_outcome(ws, [_ID], "success", recorded_at=_STAMP, **{field: f"a{char}b"})
    assert _ID not in CalibrationManager(ws).get_outcome_signals([_ID])  # nothing was written


def test_a_verified_replay_never_upgrades_the_row_of_another_actor(ws: str) -> None:
    """A stored row under alice's report id that names bob stays unverified when alice replays her report."""
    from mind_mem.outcome_attribution import canonical_outcome_id

    oid, digest = canonical_outcome_id([_ID], "success", task_id="same", actor_id="alice")
    os.makedirs(os.path.join(ws, ".mind-mem-index"), exist_ok=True)
    with sqlite3.connect(os.path.join(ws, ".mind-mem-index", "recall.db")) as conn:
        init_outcome_schema(conn)
        conn.execute(
            "INSERT INTO recall_outcome (outcome_id, block_id, outcome, task_id, actor_id, payload_hash, recorded_at, actor_verified) "
            "VALUES (?, ?, 'success', 'same', 'bob', ?, ?, 0)",
            (oid, _ID, digest, _STAMP),
        )
    with bind_current_agent("alice"):
        report_outcome(ws, [_ID], "success", task_id="same", actor_id="alice", recorded_at=_STAMP)
    assert _rows(ws) == [("bob", 0)] and _signal(ws).success_actors == 1
