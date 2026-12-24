# Copyright 2026 STARGA, Inc.
"""A text that was opened from a sealed file is never written to a place that is not sealed.

Such a place is sealed too, or it holds an id and a digest and no text: the log of queries, the undo journal of an apply
in each of its files, the signals that a capture takes from a sealed log, and the corpus file itself while a write of the
encrypted store runs. Each cell looks for one planted word in the bytes of every file of the workspace.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from test_failed_apply_keeps_later_writes import _post_check_fails_after

from mind_mem import apply_engine, capture, undo_journal
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager, has_magic
from mind_mem.governance_gate import config_path_for, get_gate
from mind_mem.init_workspace import init
from mind_mem.sealed_values import holds_value, open_value, reseal_values, seal_value, value_files
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.storage import get_block_store
from mind_mem.storage.refusal import StoreRefused

GOOD, NEXT = "sealed-places-passphrase-one", "sealed-places-passphrase-two"
WORD = "qvzleak"
DECISIONS = "decisions/DECISIONS.md"
FIRST = "D-20260101-001"


def _put(ws: str, block_id: str, text: str) -> None:
    block = {"_id": block_id, "Date": "2026-01-01", "Status": "active", "Statement": text, "Rationale": "seed", "Scope": "global"}
    with get_gate(ws).admit_proposal(proposal_id="SEED", content="[]", actor="pytest"):
        get_block_store(ws).write_block({**block, "Type": "decision", "Supersedes": "none", "Tags": "seed", "Sources": ["seed"]})


def _make(root: Path, *, sealed: bool = True) -> str:
    ws = str(root / "ws")
    os.makedirs(ws)
    init(ws, backend="encrypted")
    config = config_path_for(ws)
    data = json.loads(Path(config).read_text(encoding="utf-8"))
    Path(config).write_text(json.dumps({**data, "governance_mode": "propose"}), encoding="utf-8")
    SpecBindingManager(config).rebind(config)
    for n in (1, 2):
        _put(ws, f"D-20260101-00{n}", f"The plank{n} service of {WORD}{n} uses plan {n}.")
    if sealed:
        assert encrypt_workspace(ws)["failed"] == 0
        assert _holding(ws) == [], "the control: the word is in no file after the seal"
    return ws


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")


@pytest.fixture
def ws(tmp_path: Path) -> str:
    return _make(tmp_path)


def _holding(ws: str, word: str = WORD) -> list[str]:
    """Each file of *ws* whose bytes hold *word*."""
    return [p.relative_to(ws).as_posix() for p in sorted(Path(ws).rglob("*")) if p.is_file() and word.encode() in p.read_bytes().lower()]


def _sealed(ws: str) -> list[str]:
    return [
        str(p) for p in sorted(Path(ws).rglob("*")) if p.is_file() and ".mind-mem-keys" not in p.parts and has_magic(p.read_bytes()[:6])
    ]


def _supersede(ws: str, text: str) -> tuple[bool, str]:
    """Stage and apply a change of the first decision; give the outcome and the folder of its snapshot."""
    staged = apply_engine.stage_supersede_decision(ws, target=FIRST, statement=text, rationale=f"why {WORD} so", tags=["x"])
    ok, _message = apply_engine.apply_proposal(ws, staged["ProposalId"])
    snaps = sorted(Path(ws, "intelligence", "applied").iterdir())
    return ok, str(snaps[-1])


# -- the corpus file itself ----------------------------------------------------------------------


@pytest.mark.parametrize("point", ["after_journal", "after_stamp", "after_replace"])
def test_the_file_is_sealed_at_each_point_of_a_write(ws: str, point: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop at any point leaves a sealed file, and another process that reads or builds an index sees no text."""
    seen: list[tuple[bool, list[str]]] = []

    def look(name: str, *_args: Any) -> None:
        if name == point:
            seen.append((has_magic(Path(ws, DECISIONS).read_bytes()[:6]), _holding(ws) + _holding(ws, "plank50")))

    monkeypatch.setattr("mind_mem.apply_writes.fire", look)
    monkeypatch.setattr("mind_mem.block_store.fire", look)
    _put(ws, "D-20260101-050", f"The plank50 service of {WORD}50.")
    assert seen == [(True, [])]
    assert (get_block_store(ws).get_by_id("D-20260101-050") or {}).get("Statement") == f"The plank50 service of {WORD}50."


def test_a_delete_keeps_the_file_sealed_the_whole_time(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    monkeypatch.setattr("mind_mem.block_store.fire", lambda *_a: seen.append(has_magic(Path(ws, DECISIONS).read_bytes()[:6])))
    monkeypatch.setattr("mind_mem.apply_writes.fire", lambda *_a: seen.append(has_magic(Path(ws, DECISIONS).read_bytes()[:6])))
    with get_gate(ws).admit_delete(FIRST, rationale="the test removes it"):
        assert get_block_store(ws).delete_block(FIRST) is True
    assert seen and all(seen)


def test_a_new_file_of_a_sealed_workspace_is_born_sealed(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    os.remove(Path(ws, DECISIONS))
    seen: list[bool] = []
    monkeypatch.setattr("mind_mem.block_store.fire", lambda *_a: seen.append(has_magic(Path(ws, DECISIONS).read_bytes()[:6])))
    _put(ws, "D-20260101-050", f"The plank50 service of {WORD}50.")
    assert seen == [True] and _holding(ws) == []


def test_two_writers_on_one_sealed_file_lose_nothing_and_none_is_refused(ws: str) -> None:
    code = (
        "import sys; sys.path[:0] = sys.argv[3:]; import test_sealed_places as t\n"
        "for n in range(6): t._put(sys.argv[1], f'D-2026020{sys.argv[2]}-00{n + 1}', 'The next plank.')\n"
    )
    here = [os.path.dirname(__file__)]
    path = os.pathsep.join([p for p in sys.path if p])
    runs = [
        subprocess.Popen([sys.executable, "-c", code, ws, str(n), *here], env={**os.environ, "PYTHONPATH": path}, stderr=subprocess.PIPE)
        for n in (1, 2, 3)
    ]
    errors = [run.communicate(timeout=120)[1].decode("utf-8", "replace")[-600:] for run in runs]
    assert [run.returncode for run in runs] == [0, 0, 0], errors
    ids = {block["_id"] for block in get_block_store(ws).get_all()}
    assert {f"D-2026020{n}-00{k}" for n in (1, 2, 3) for k in range(1, 7)} <= ids and has_magic(Path(ws, DECISIONS).read_bytes()[:6])


# -- the undo journal of an apply ----------------------------------------------------------------


def test_an_apply_keeps_no_text_in_any_file_of_its_journal(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    during: list[str] = []
    real = undo_journal._append

    def append(path: str, line: dict[str, Any]) -> None:
        real(path, line)
        during.extend(name for name in _holding(ws) if name not in during)

    monkeypatch.setattr(undo_journal, "_append", append)
    ok, snap = _supersede(ws, f"The {WORD}88 service now uses plan 9.")
    assert ok and during == [] and _holding(ws) == []
    journal, why = undo_journal.load_sealed(snap)
    assert journal is not None and why == ""
    held = [rec for rec in journal.records.values() if rec.before is not None]
    assert held and all(set(rec.before) == {"sealed"} for rec in held), "the control: the journal does hold a before-image"
    opened = open_value(journal.records[(DECISIONS, FIRST)].before, EncryptionManager(ws, GOOD), ws)
    assert f"{WORD}1 uses plan 1" in opened


def test_the_journal_of_a_plain_workspace_is_as_before(tmp_path: Path) -> None:
    ws = _make(tmp_path, sealed=False)
    ok, snap = _supersede(ws, "The first service now uses plan 9.")
    journal, _why = undo_journal.load_sealed(snap)
    assert ok and journal is not None and f"{WORD}1 uses plan 1" in journal.records[(DECISIONS, FIRST)].before


@pytest.mark.parametrize("rotate", [False, True], ids=["same-key", "after-a-rotation"])
def test_a_rollback_puts_the_sealed_record_back(ws: str, rotate: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    before = get_block_store(ws).get_by_id(FIRST)
    ok, snap = _supersede(ws, f"The {WORD}88 service now uses plan 9.")
    assert ok
    if rotate:
        EncryptionManager(ws, GOOD).rotate_key(NEXT, _sealed(ws))
        monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", NEXT)
    assert apply_engine.rollback(ws, os.path.basename(snap), reason="the plan was wrong and late")
    after = get_block_store(ws).get_by_id(FIRST)
    assert after is not None and before is not None and after["Statement"] == before["Statement"] and after["Status"] == before["Status"]
    assert any(name.startswith("ROLLBACK_JOURNAL-") for name in os.listdir(snap)) and _holding(ws) == []


def test_an_apply_from_before_the_seal_is_rolled_back_after_it(tmp_path: Path) -> None:
    """The seal takes the receipt of the apply too. The rollback opened it as text and stopped with a decoding error."""
    ws = _make(tmp_path, sealed=False)
    before = get_block_store(ws).get_by_id(FIRST)
    ok, snap = _supersede(ws, f"The {WORD}88 service now uses plan 9.")
    assert ok and encrypt_workspace(ws)["failed"] == 0
    assert has_magic(Path(snap, "APPLY_RECEIPT.md").read_bytes()[:6])
    assert apply_engine.rollback(ws, os.path.basename(snap), reason="the plan was wrong and late")
    after = get_block_store(ws).get_by_id(FIRST)
    assert after is not None and before is not None and after["Statement"] == before["Statement"] and after["Status"] == before["Status"]
    assert has_magic(Path(ws, DECISIONS).read_bytes()[:6]) and has_magic(Path(snap, "APPLY_RECEIPT.md").read_bytes()[:6])


def test_a_rollback_with_no_key_refuses_and_changes_nothing(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ok, snap = _supersede(ws, f"The {WORD}88 service now uses plan 9.")
    before = {name: Path(name).read_bytes() for name in _sealed(ws)}
    monkeypatch.delenv("MIND_MEM_ENCRYPTION_PASSPHRASE")
    assert ok
    with pytest.raises(StoreRefused):
        apply_engine.rollback(ws, os.path.basename(snap), reason="the plan was wrong and late")
    assert {name: Path(name).read_bytes() for name in _sealed(ws)} == before


def test_a_failed_apply_is_undone_from_its_sealed_journal(ws: str) -> None:
    before = get_block_store(ws).get_by_id(FIRST)
    seen: list[list[str]] = []
    with pytest.MonkeyPatch.context() as patch:
        _post_check_fails_after(patch, lambda: seen.append(_holding(ws)))
        ok, _snap = _supersede(ws, f"The {WORD}88 service now uses plan 9.")
    assert not ok and seen == [[]]
    after = get_block_store(ws).get_by_id(FIRST)
    assert after is not None and before is not None and after["Statement"] == before["Statement"]
    assert undo_journal.pending(ws) == [] and _holding(ws) == []


def test_a_rotation_refuses_a_sealed_value_in_a_file_that_is_no_journal(ws: str) -> None:
    value = seal_value("a text", EncryptionManager(ws, GOOD))
    Path(ws, "memory", "elsewhere.json").write_text(json.dumps({"kept": value}), encoding="utf-8")
    before = {name: Path(name).read_bytes() for name in _sealed(ws)}
    with pytest.raises(RuntimeError, match="memory/elsewhere.json"):
        EncryptionManager(ws, GOOD).rotate_key(NEXT, _sealed(ws))
    assert {name: Path(name).read_bytes() for name in _sealed(ws)} == before


def test_a_rotation_stops_at_a_value_that_opens_under_no_key(ws: str, tmp_path: Path) -> None:
    ok, snap = _supersede(ws, f"The {WORD}88 service now uses plan 9.")
    path = Path(snap, "UNDO_JOURNAL.jsonl")
    assert ok and str(path) in value_files(ws)
    (tmp_path / "other").mkdir()
    foreign = seal_value("a text", EncryptionManager(str(tmp_path / "other"), GOOD))
    path.write_text(path.read_text(encoding="utf-8") + json.dumps({"k": "cap", "before": foreign}) + "\n", encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="UNDO_JOURNAL.jsonl opens under neither"):
        EncryptionManager(ws, GOOD).rotate_key(NEXT, _sealed(ws))
    assert path.read_bytes() == before


def test_a_plain_text_is_never_taken_for_a_sealed_value() -> None:
    text = '{"sealed": "TU1FTkMxAAAA"}'
    line = json.dumps({"before": text}).encode()
    assert holds_value(line) is False
    assert reseal_values(line, "x", lambda _s: b"", lambda _s: None, lambda p: p) == (line, 0)
    assert open_value(text, None, "ws") == text


# -- the log of queries ----------------------------------------------------------------------------


def _logged(ws: str) -> list[str]:
    with closing(sqlite3.connect(os.path.join(ws, ".mind-mem-index", "recall.db"))) as conn:
        return [str(row[0]) for row in conn.execute("SELECT query_text FROM retrieval_log")]


def test_the_log_of_queries_holds_a_digest_and_no_text(ws: str) -> None:
    from mind_mem.recall_digests import query_hash
    from mind_mem.retrieval_graph import log_retrieval

    log_retrieval(ws, f"plank {WORD}9", [{"_id": FIRST, "score": 1.0}])
    assert _logged(ws) == ["digest:" + query_hash(f"plank {WORD}9")] and _holding(ws) == []


def test_the_log_of_a_plain_workspace_keeps_the_words_and_the_seal_run_takes_them_out(tmp_path: Path) -> None:
    from mind_mem.accountability_views import _observed_from_retrieval_log
    from mind_mem.calibration import CalibrationManager
    from mind_mem.recall_digests import query_hash
    from mind_mem.retrieval_graph import log_retrieval

    ws = _make(tmp_path, sealed=False)
    words = f"plank {WORD}9"
    log_retrieval(ws, words, [{"_id": FIRST, "score": 1.0}])
    CalibrationManager(ws).record_feedback("q-1", [FIRST], [], "accepted", query_text=words)
    assert _logged(ws) == [words]

    def runs() -> set[str]:
        with closing(sqlite3.connect(os.path.join(ws, ".mind-mem-index", "recall.db"))) as conn:
            conn.row_factory = sqlite3.Row
            return {run.query_hash for run in _observed_from_retrieval_log(conn)}

    assert runs() == {query_hash(words)}
    assert encrypt_workspace(ws)["failed"] == 0
    assert _logged(ws) == ["digest:" + query_hash(words)] and _holding(ws) == []
    assert runs() == {query_hash(words)}, "the report no longer joins the run by its digest"
    CalibrationManager(ws).record_feedback("q-2", [FIRST], [], "accepted", query_text=words)
    assert _holding(ws) == []


# -- a capture from a sealed log -------------------------------------------------------------------


def _log_only_sealed(tmp_path: Path) -> tuple[str, str]:
    """A plain corpus and one daily log that is sealed."""
    ws = _make(tmp_path, sealed=False)
    log = os.path.join(ws, "memory", "2026-01-05.md")
    Path(log).write_text(f"# log\n\nWe decided to use {WORD}log for the index going forward.\n", encoding="utf-8")
    EncryptionManager(ws, GOOD).encrypt_file(log)
    assert not has_magic(Path(ws, "intelligence", "SIGNALS.md").read_bytes()[:6]) and _holding(ws, WORD + "log") == []
    return ws, log


def _capture(ws: str, log: str) -> int:
    return int(capture.append_signals(ws, capture.scan_log(log), "2026-01-05", sources=[log]))


def _capture_all(ws: str, _log: str) -> int:
    import io

    from mind_mem.bootstrap_corpus import _phase_logs

    return int(_phase_logs(ws, dry_run=False, entity_text=[], out=io.StringIO())[2])


@pytest.mark.parametrize("door", [_capture, _capture_all])
def test_a_capture_from_a_sealed_log_seals_the_signals_first(tmp_path: Path, door: Callable[[str, str], int]) -> None:
    ws, log = _log_only_sealed(tmp_path)
    assert door(ws, log) == 1
    assert has_magic(Path(ws, "intelligence", "SIGNALS.md").read_bytes()[:6]) and _holding(ws, WORD + "log") == []
    assert any(WORD + "log" in str(block) for block in get_block_store(ws).get_all()), "the signal did not land"


def test_a_capture_from_a_plain_log_leaves_the_signals_plain(tmp_path: Path) -> None:
    ws = _make(tmp_path, sealed=False)
    log = os.path.join(ws, "memory", "2026-01-05.md")
    Path(log).write_text(f"# log\n\nWe decided to use {WORD}log for the index going forward.\n", encoding="utf-8")
    assert _capture(ws, log) == 1 and "intelligence/SIGNALS.md" in _holding(ws, WORD + "log")


def test_with_no_key_nothing_of_the_sealed_log_is_written(tmp_path: Path) -> None:
    from mind_mem.sealed_place import seal_target
    from mind_mem.storage.corpus_files import starts_once

    ws, log = _log_only_sealed(tmp_path)
    signals = os.path.join(ws, "intelligence", "SIGNALS.md")
    before = Path(signals).read_bytes()

    class PlainStore:
        """A store with no key."""

    with starts_once(), pytest.raises(StoreRefused):
        seal_target(ws, [log], signals, PlainStore())
    assert Path(signals).read_bytes() == before
