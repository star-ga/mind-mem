"""RA.1 counters: ``returned_count`` and ``used_count`` beside ``access_count``.

The counters are state-writing only. ``access_count`` keeps counting exactly as
before; ``returned_count`` increments beside it when recall returns a block;
``used_count`` increments only when ``report_outcome`` records a ``success``
through the run-bound join (an explicit served ``run_id``). Both sit behind the
default-off ``access_counters.enabled`` flag.

Binding limits checked here:

* flag OFF: no ``ALTER TABLE``, no write, no log line;
* flag OFF and ON give the same recall render bytes and the same telemetry the
  ranking and tier code read;
* no scoring, tier, truth, forgetting or consolidation code reads the counters
  (a source rail, with a planted reader that turns it red).
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from mind_mem import access_counters
from mind_mem.block_metadata import BlockMetadataManager, block_meta_db_path
from mind_mem.outcome_attribution import report_outcome
from mind_mem.served_ledger import read_served_runs

INSTANT = date(2026, 12, 1)
CORPUS = (
    "[D-20260101-001]\nStatement: Use PostgreSQL for the database\nStatus: active\nDate: 2026-01-01\nTags: database\n"
    "\n---\n\n"
    "[D-20260102-001]\nStatement: Use Redis for caching layer\nStatus: active\nDate: 2026-01-02\nTags: caching\n"
    "\n---\n\n"
    "[D-20260103-001]\nStatement: Cache database reads for the report page\nStatus: active\nDate: 2026-01-03\nTags: database,caching\n"
)
TELEMETRY = ("id", "importance", "access_count", "last_accessed", "keywords", "connections")


def _workspace(tmp_path: Path, name: str, *, enabled: bool | None) -> str:
    ws = tmp_path / name
    (ws / "decisions").mkdir(parents=True)
    (ws / "decisions" / "DECISIONS.md").write_text(CORPUS, encoding="utf-8")
    config: dict = {}
    if enabled is not None:
        config["access_counters"] = {"enabled": enabled}
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    return str(ws)


def _columns(ws: str) -> set[str]:
    conn = sqlite3.connect(block_meta_db_path(ws))
    try:
        return {row[1] for row in conn.execute("PRAGMA table_info(block_meta)")}
    finally:
        conn.close()


def _row(ws: str, block_id: str, *cols: str) -> tuple:
    conn = sqlite3.connect(block_meta_db_path(ws))
    try:
        return conn.execute(f"SELECT {', '.join(cols)} FROM block_meta WHERE id = ?", (block_id,)).fetchone()
    finally:
        conn.close()


def _telemetry(ws: str) -> list[tuple]:
    conn = sqlite3.connect(block_meta_db_path(ws))
    try:
        return conn.execute(f"SELECT {', '.join(TELEMETRY)} FROM block_meta ORDER BY id").fetchall()
    finally:
        conn.close()


def _session(ws: str) -> str:
    """Recall, credit the first hit through its run, recall twice more.

    Returns the sha256 of every rendered result list, in order.
    """
    from mind_mem.recall import recall

    renders: list[str] = []
    first = recall(ws, "database caching", limit=10, scoring_instant=INSTANT)
    renders.append(json.dumps(list(first), sort_keys=True, default=str))
    run = read_served_runs(ws)[-1]
    report_outcome(ws, [first[0]["_id"]], "success", run_id=run.run_id)
    for query in ("database caching", "report page reads"):
        again = recall(ws, query, limit=10, scoring_instant=INSTANT)
        renders.append(json.dumps(list(again), sort_keys=True, default=str))
    return hashlib.sha256("\n".join(renders).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# The flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (None, False),
        ({}, False),
        ({"access_counters": {"enabled": True}}, True),
        ({"access_counters": {"enabled": "true"}}, False),
        ({"access_counters": {"enabled": 1}}, False),
        ({"access_counters": True}, False),
    ],
)
def test_flag_is_off_unless_literally_true(tmp_path: Path, config: dict | None, expected: bool) -> None:
    if config is not None:
        (tmp_path / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    assert access_counters.counters_enabled(str(tmp_path)) is expected


def test_flag_is_off_for_a_malformed_config(tmp_path: Path) -> None:
    (tmp_path / "mind-mem.json").write_text("{not json", encoding="utf-8")
    assert access_counters.counters_enabled(str(tmp_path)) is False


# ---------------------------------------------------------------------------
# OFF: nothing happens
# ---------------------------------------------------------------------------


def test_off_path_makes_no_alter_no_write_and_no_log(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    ws = _workspace(tmp_path, "off", enabled=False)
    mgr = BlockMetadataManager(block_meta_db_path(ws))
    statements: list[str] = []
    try:
        mgr._conn_mgr.get_write_connection().set_trace_callback(statements.append)
        with caplog.at_level(logging.DEBUG):
            mgr.record_access(["D-20260101-001"], query="database")
            access_counters.record_used(ws, {"outcome": "success", "run_id": "a" * 64, "outcome_id": "o1", "block_ids": ["D-20260101-001"]})
    finally:
        mgr.close()

    assert not [s for s in statements if "returned_count" in s or "used_count" in s or "ALTER" in s.upper()]
    assert "returned_count" not in _columns(ws)
    assert "used_count" not in _columns(ws)
    assert not [r for r in caplog.records if "counter" in r.getMessage().lower()]
    tables = sqlite3.connect(block_meta_db_path(ws)).execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    assert ("access_counter_credits",) not in tables


def test_off_path_control_sees_the_on_path_statements(tmp_path: Path) -> None:
    """Positive control for the OFF test: the trace really sees counter SQL."""
    ws = _workspace(tmp_path, "on", enabled=True)
    mgr = BlockMetadataManager(block_meta_db_path(ws))
    statements: list[str] = []
    try:
        mgr._conn_mgr.get_write_connection().set_trace_callback(statements.append)
        mgr.record_access(["D-20260101-001"], query="database")
    finally:
        mgr.close()
    assert [s for s in statements if "returned_count" in s]


# ---------------------------------------------------------------------------
# ON: the counters
# ---------------------------------------------------------------------------


def test_returned_count_increments_beside_access_count(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "on", enabled=True)
    mgr = BlockMetadataManager(block_meta_db_path(ws))
    try:
        mgr.record_access(["D-20260101-001", "D-20260102-001"], query="database")
        mgr.record_access(["D-20260101-001"], query="database")
    finally:
        mgr.close()
    assert _row(ws, "D-20260101-001", "access_count", "returned_count", "used_count") == (2, 2, 0)
    assert _row(ws, "D-20260102-001", "access_count", "returned_count", "used_count") == (1, 1, 0)


def test_first_enablement_starts_returned_count_at_access_count(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "late", enabled=False)
    mgr = BlockMetadataManager(block_meta_db_path(ws))
    try:
        mgr.record_access(["D-20260101-001"])
        mgr.record_access(["D-20260101-001"])
    finally:
        mgr.close()
    Path(ws, "mind-mem.json").write_text(json.dumps({"access_counters": {"enabled": True}}), encoding="utf-8")
    mgr = BlockMetadataManager(block_meta_db_path(ws))
    try:
        mgr.record_access(["D-20260101-001"])
    finally:
        mgr.close()
    assert _row(ws, "D-20260101-001", "access_count", "returned_count") == (3, 3)


def test_used_count_counts_run_bound_successes_once(tmp_path: Path) -> None:
    from mind_mem.recall import recall

    ws = _workspace(tmp_path, "used", enabled=True)
    hits = recall(ws, "database caching", limit=10, scoring_instant=INSTANT)
    run = read_served_runs(ws)[-1]
    top = hits[0]["_id"]

    report_outcome(ws, [top], "success", run_id=run.run_id)
    assert _row(ws, top, "used_count") == (1,)

    report_outcome(ws, [top], "success", run_id=run.run_id)  # idempotent replay
    assert _row(ws, top, "used_count") == (1,)

    report_outcome(ws, [top], "success", run_id=run.run_id, task_id="second task")
    assert _row(ws, top, "used_count") == (2,)

    report_outcome(ws, [top], "failure", run_id=run.run_id, task_id="third task")
    report_outcome(ws, [top], "neutral", run_id=run.run_id, task_id="fourth task")
    assert _row(ws, top, "used_count") == (2,)


def test_used_count_ignores_an_unbound_success(tmp_path: Path) -> None:
    from mind_mem.recall import recall

    ws = _workspace(tmp_path, "legacy", enabled=True)
    hits = recall(ws, "database caching", limit=10, scoring_instant=INSTANT)
    top = hits[0]["_id"]
    report_outcome(ws, [top], "success", query_id="legacy-label")
    assert _row(ws, top, "used_count") == (0,)


def test_a_failing_counter_write_never_loses_the_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _workspace(tmp_path, "fail", enabled=True)

    def boom(*_a: object, **_k: object) -> None:
        raise sqlite3.OperationalError("planted")

    monkeypatch.setattr(access_counters, "_bump", boom)
    mgr = BlockMetadataManager(block_meta_db_path(ws))
    try:
        mgr.record_access(["D-20260101-001"])
    finally:
        mgr.close()
    assert _row(ws, "D-20260101-001", "access_count") == (1,)


def test_read_counters_reports_both(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "read", enabled=True)
    assert access_counters.read_counters(ws, ["D-20260101-001"]) == {}
    mgr = BlockMetadataManager(block_meta_db_path(ws))
    try:
        mgr.record_access(["D-20260101-001"])
    finally:
        mgr.close()
    assert access_counters.read_counters(ws, ["D-20260101-001", "D-x"]) == {"D-20260101-001": (1, 0)}


# ---------------------------------------------------------------------------
# Same render sha OFF and ON
# ---------------------------------------------------------------------------


def test_render_and_ranking_telemetry_are_identical_off_and_on(tmp_path: Path) -> None:
    off = _workspace(tmp_path, "off", enabled=None)
    on = _workspace(tmp_path, "on", enabled=True)

    assert _session(off) == _session(on)
    assert _telemetry(off) == _telemetry(on)
    assert "used_count" in _columns(on) and "used_count" not in _columns(off)
    assert any(row[0] for row in [_row(on, i, "used_count") for i, *_ in _telemetry(on)])


def test_render_comparison_can_fail(tmp_path: Path) -> None:
    """Positive control: a changed importance shows in the compared render."""
    off = _workspace(tmp_path, "off", enabled=None)
    on = _workspace(tmp_path, "on", enabled=True)
    BlockMetadataManager(block_meta_db_path(on)).close()
    conn = sqlite3.connect(block_meta_db_path(on))
    conn.execute("INSERT INTO block_meta (id, importance) VALUES ('D-20260103-001', 1.5)")
    conn.commit()
    conn.close()
    assert _session(off) != _session(on)


# ---------------------------------------------------------------------------
# Rail: nothing that ranks, tiers, scores truth, forgets or consolidates reads
# ---------------------------------------------------------------------------

_SRC = Path(__file__).resolve().parents[1] / "src" / "mind_mem"
_COUNTER_NAMES = ("returned_count", "used_count", "access_counter_credits")
#: Modules that may touch the counters, and the only names each may import.
_WRITERS = {"block_metadata": {"bump_returned"}, "outcome_attribution": {"record_used"}}


def counter_readers(sources: dict[str, str]) -> list[str]:
    """Return every module (other than the owner) that reaches the counters."""
    found: list[str] = []
    for module, text in sorted(sources.items()):
        if module == "access_counters":
            continue
        if any(name in text for name in _COUNTER_NAMES):
            found.append(f"{module}: names a counter")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            names: set[str] = set()
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("access_counters"):
                names = {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and any(a.name == "access_counters" for a in node.names):
                names = {"*"}
            elif isinstance(node, ast.Import) and any(a.name.endswith("access_counters") for a in node.names):
                names = {"*"}
            elif isinstance(node, ast.Call) and "import" in ast.unparse(node.func):
                if any(isinstance(a, ast.Constant) and "access_counters" in str(a.value) for a in node.args):
                    names = {"*"}
            if names and not names <= _WRITERS.get(module, set()):
                found.append(f"{module}: imports {sorted(names)}")
    return found


def _package_sources() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(_SRC.rglob("*.py")):
        rel = path.relative_to(_SRC).with_suffix("")
        out[".".join(rel.parts)] = path.read_text(encoding="utf-8")
    return out


def test_no_scoring_tier_truth_forget_or_consolidation_code_reads_the_counters() -> None:
    assert counter_readers(_package_sources()) == []


@pytest.mark.parametrize(
    ("module", "planted"),
    [
        ("memory_tiers", "rows = conn.execute('SELECT used_count FROM block_meta')\n"),
        ("_recall_core", "from .access_counters import read_counters\n"),
        ("truth_score", "import mind_mem.access_counters as c\n"),
        ("cognitive_forget", "from . import access_counters\n"),
        ("block_metadata", "from .access_counters import read_counters\n"),
        ("mcp.tools.consolidation", "m = importlib.import_module('mind_mem.access_counters')\n"),
    ],
)
def test_rail_turns_red_on_a_planted_reader(module: str, planted: str) -> None:
    sources = _package_sources()
    sources[module] = sources.get(module, "") + "\nimport importlib\n" + planted
    assert counter_readers(sources), f"rail missed a planted reader in {module}"


def test_counter_module_stays_small() -> None:
    assert len((_SRC / "access_counters.py").read_text(encoding="utf-8").splitlines()) <= 400
    assert os.path.getsize(_SRC / "access_counters.py") > 0
