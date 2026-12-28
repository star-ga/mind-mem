# Copyright 2026 STARGA, Inc.
"""A process that ends between two writes of one step loses nothing: the mark that says "done" is the last write.

Each test stops one step in the middle, by an error at the write that follows, and then runs the step again.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from collections.abc import Callable

import pytest

from mind_mem import (
    apply_engine,
    block_store,
    maintenance_migrate,
    private_files,
    schema_version,
    session_summarizer,
    sqlite_index,
    transcript_capture,
    wal_resolve,
)
from mind_mem.governance_gate import get_gate
from mind_mem.ingestion_pipeline import WriteAheadLog
from mind_mem.init_workspace import init
from mind_mem.interaction_signals import SignalStore, SignalType
from mind_mem.ledger_anchor import AnchorHistory
from mind_mem.mcp.tools import encryption
from mind_mem.undo_journal import set_status

FULL = OSError(28, "No space left on device")


@pytest.fixture
def ws(tmp_path) -> str:
    path = str(tmp_path / "ws")
    os.makedirs(path)
    init(path)
    return path


def _refuse(*_args: object, **_kwargs: object) -> None:
    raise FULL


# --- a line that a full disk cut -------------------------------------------------------------------------------------


def _anchor(path: str) -> None:
    AnchorHistory(path).record(merkle_root="a" * 64, block_height=7)


def _signal(path: str) -> None:
    given = {"session_id": "s", "previous_query": "one", "new_query": "two"}
    assert SignalStore(path).observe(**given, signal_type=next(iter(SignalType)), similarity=0.5)


LOGS: dict[str, tuple[str, Callable[[str], None]]] = {
    "ingest log": ("memory/ingest-wal.jsonl", lambda path: WriteAheadLog(path).append({"id": "e1"})),
    "signal store": ("memory/interaction_signals.jsonl", _signal),
    "anchor history": ("memory/anchors.jsonl", _anchor),
    "undo journal": ("memory/some-journal.jsonl", lambda path: set_status(path, "committed")),
    "deletion journal": (
        "memory/deleted_blocks.jsonl",
        lambda path: block_store._record_deletion(os.path.dirname(os.path.dirname(path)), "D-20260101-001", "text"),
    ),
    "decrypt trail": (
        "memory/decrypted_files.jsonl",
        lambda path: encryption._append_decrypt_audit(os.path.dirname(os.path.dirname(path)), "decisions/DECISIONS.md", mode="read"),
    ),
}


@pytest.mark.parametrize("log", LOGS)
@pytest.mark.parametrize("cut", ['{"half": "a li', '{"whole": 1}'], ids=["half a line", "no line end"])
def test_the_next_line_of_a_log_does_not_run_into_a_cut_one(log: str, cut: str, ws: str) -> None:
    name, write = LOGS[log]
    path = os.path.join(ws, *name.split("/"))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('{"first": 1}\n' + cut)
    write(path)
    write_again = open(path, encoding="utf-8").read().split("\n")
    assert write_again[:2] == ['{"first": 1}', cut] and json.loads(write_again[2]) and write_again[3:] == [""]


def test_a_log_that_is_new_empty_or_whole_gets_no_empty_line(tmp_path) -> None:
    path = tmp_path / "log"
    assert private_files.line_break(path) == ""
    path.write_bytes(b"")
    assert private_files.line_break(path) == ""
    path.write_bytes(b"one\n")
    assert private_files.line_break(path) == ""


# --- the search index ------------------------------------------------------------------------------------------------

CORPUS = "decisions/DECISIONS.md"


def _block(n: int, word: str) -> str:
    return f"\n[D-20260101-00{n}]\nDate: 2026-01-01\nStatus: active\nStatement: The {word} is chosen.\n\n---\n"


def _add(ws: str, text: str, where: str = CORPUS) -> None:
    path = os.path.join(ws, *where.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)


def _found(ws: str, word: str) -> list[str]:
    return [str(hit.get("_id")) for hit in sqlite_index.query_index(ws, word, limit=5)]


def test_a_file_of_a_shared_folder_is_indexed_with_its_state(ws: str) -> None:
    _add(ws, _block(1, "quokka"), "shared/decisions/DECISIONS.md")
    sqlite_index.build_index(ws)
    assert not sqlite_index.is_stale(ws)
    _add(ws, _block(2, "wombat"), "shared/decisions/DECISIONS.md")
    assert sqlite_index.is_stale(ws)


def test_a_block_that_lands_while_its_file_is_indexed_is_found_after_the_next_build(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _add(ws, _block(1, "quokka"))
    real = sqlite_index._insert_block

    def insert(*args: object, **kwargs: object) -> object:
        if not _late:
            _late.append(1)
            _add(ws, _block(2, "wombat"))
        return real(*args, **kwargs)

    _late: list[int] = []
    with monkeypatch.context() as patch:
        patch.setattr(sqlite_index, "_insert_block", insert)
        sqlite_index.build_index(ws)
    assert _late and _found(ws, "quokka") == ["D-20260101-001"], "positive control: the first block is indexed"
    assert sqlite_index.is_stale(ws)
    sqlite_index.build_index(ws)
    assert _found(ws, "wombat") == ["D-20260101-002"]


def test_a_file_that_could_not_be_read_once_is_read_by_the_next_build(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _add(ws, _block(1, "quokka"))
    real = sqlite_index.start_reader

    def start(root: str) -> Callable[[str], list[dict]]:
        read = real(root)

        def once(path: str) -> list[dict]:
            if path.endswith("DECISIONS.md"):
                raise OSError(5, "Input/output error")
            return read(path)

        return once

    with monkeypatch.context() as patch:
        patch.setattr(sqlite_index, "start_reader", start)
        sqlite_index.build_index(ws)
    assert _found(ws, "quokka") == [], "positive control: the read failed"
    sqlite_index.build_index(ws)
    assert _found(ws, "quokka") == ["D-20260101-001"]


def test_an_unchanged_workspace_is_not_stale_after_a_build(ws: str) -> None:
    _add(ws, _block(1, "quokka"))
    sqlite_index.build_index(ws)
    assert not sqlite_index.is_stale(ws)
    assert sqlite_index.build_index(ws)["files_indexed"] == 0


# --- one step each ---------------------------------------------------------------------------------------------------


def test_a_drift_whose_row_failed_is_written_by_the_next_governed_write(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    gate, rows = get_gate(ws), []
    monkeypatch.setattr(gate, "_write_records", _refuse)
    with pytest.raises(OSError):
        gate._record_drift("the config changed", "detect_only")
    monkeypatch.setattr(gate, "_write_records", lambda *args: rows.append(args))
    gate._record_drift("the config changed", "detect_only")
    gate._record_drift("the config changed", "detect_only")
    assert len(rows) == 1


def test_a_refused_entry_that_is_still_open_keeps_its_copy(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = {"id": "e1", "backup": "e1.bak"}
    path = tmp_path / "e1.json"
    path.write_text(json.dumps(entry), encoding="utf-8")
    (tmp_path / "e1.bak").write_text("the copy", encoding="utf-8")
    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(os, "remove", _refuse)
        wal_resolve._resolved(str(path), entry)
    assert path.exists() and (tmp_path / "e1.bak").read_text(encoding="utf-8") == "the copy"
    wal_resolve._resolved(str(path), entry)
    assert not path.exists() and (tmp_path / "resolved" / "e1" / "e1.bak").read_text(encoding="utf-8") == "the copy"


def test_a_layout_move_that_ended_early_is_taken_up_again(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    base = os.path.join(ws, "maintenance")
    names = ["a-state.json", "b-state.json", "c-state.json"]
    for name in names:
        with open(os.path.join(base, name), "w", encoding="utf-8") as handle:
            handle.write("{}")
    real, moved = shutil.move, []

    def move(src: str, dst: str) -> object:
        if moved:
            raise FULL
        moved.append(src)
        return real(src, dst)

    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(maintenance_migrate.shutil, "move", move)
        maintenance_migrate.migrate_maintenance(ws, verbose=False)
    assert maintenance_migrate.already_migrated(ws), "positive control: the first run made the folders"
    maintenance_migrate.migrate_maintenance(ws, verbose=False)
    assert not [name for name in names if os.path.exists(os.path.join(base, name))]
    assert not [name for name in os.listdir(base) if name.startswith(".")]
    assert sum(maintenance_migrate.migrate_maintenance(ws, verbose=False).values()) == 0


def test_a_config_that_does_not_parse_is_never_written_over(tmp_path) -> None:
    config = tmp_path / "mind-mem.json"
    config.write_text('{"governance_mode": "enforce", "back', encoding="utf-8")
    with pytest.raises(schema_version.MigrationError):
        schema_version._migrate_v1_to_v2(str(tmp_path))
    assert config.read_text(encoding="utf-8") == '{"governance_mode": "enforce", "back'


def test_an_ingest_log_that_was_not_emptied_keeps_no_offset_past_its_end(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = WriteAheadLog(str(tmp_path / "wal.jsonl"))
    log.append({"id": "old"})
    log._set_applied(1)
    with monkeypatch.context() as patch, pytest.raises(OSError):
        real = os.unlink
        # Only the offset can not be removed; the lock files of the log go as always.
        patch.setattr(os, "unlink", lambda path, *a, **k: _refuse(path) if str(path).endswith(".applied") else real(path, *a, **k))
        log.truncate()
    log.append({"id": "new"})
    assert {"id": "new"} in log.pending()


@pytest.mark.parametrize("left", [".rollback_old", ".rollback_tmp"])
def test_a_folder_swap_that_a_kill_ended_is_taken_back(left: str, tmp_path) -> None:
    dst = str(tmp_path / "memory")
    os.makedirs(dst + left)
    with open(os.path.join(dst + left, "evidence_chain.jsonl"), "w", encoding="utf-8") as handle:
        handle.write("the only copy")
    new = block_store._beside_for_swap(dst)
    assert open(os.path.join(dst, "evidence_chain.jsonl"), encoding="utf-8").read() == "the only copy"
    os.makedirs(new)
    block_store._swap_folder(new, dst)
    assert os.listdir(tmp_path) == ["memory"] and os.listdir(dst) == []


@pytest.mark.parametrize("manifest", [True, False], ids=["manifest", "no manifest"])
def test_a_rewind_never_writes_the_settings_of_the_snapshot(manifest: bool, ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    config = os.path.join(ws, "mind-mem.json")
    snap = apply_engine.create_snapshot(ws, "20260101-000000")
    if not manifest:
        os.remove(os.path.join(snap, "MANIFEST.json"))
    with open(config, encoding="utf-8") as handle:
        changed = {**json.load(handle), "changed_later": True}
    with open(config, "w", encoding="utf-8") as handle:
        json.dump(changed, handle)
    real, seen = shutil.copy2, []

    def copy(src: str, dst: str, **more: object) -> object:
        seen.append(os.path.basename(str(dst)))
        return real(src, dst, **more)

    monkeypatch.setattr(block_store.shutil, "copy2", copy)
    with apply_engine.contextlib.ExitStack() as held, monkeypatch.context() as patch:
        patch.setattr(apply_engine, "_live_config_kept", lambda _ws: held)  # the restore alone, without the step that puts it back
        patch.setattr(apply_engine, "refuse_unproven", lambda _snap: None)
        apply_engine.rewind_snapshot(ws, snap)
    assert seen and "mind-mem.json" not in seen
    with open(config, encoding="utf-8") as handle:
        assert json.load(handle) == changed


def test_the_scan_of_transcripts_reads_named_projects_only_and_says_so(ws: str, tmp_path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for module in (transcript_capture, session_summarizer):
        monkeypatch.setattr("sys.argv", ["scan", ws, "--scan-recent"])
        module.main()
        assert "No project is named" in capsys.readouterr().out.splitlines()[0]


def test_a_summary_that_a_full_disk_cut_is_written_again(ws: str, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    messages = [{"role": "user", "content": f"We decided to ship part {n} on friday."} for n in range(4)]
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("one transcript", encoding="utf-8")
    real = session_summarizer.append_text

    def cut(path: str, text: str, **more: object) -> None:
        real(path, text[: text.rindex("TranscriptHash: ") + 20], **more)
        raise FULL

    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(session_summarizer, "append_text", cut)
        session_summarizer.write_summary(ws, str(transcript), messages)
    assert session_summarizer.write_summary(ws, str(transcript), messages) is not None
    assert session_summarizer.write_summary(ws, str(transcript), messages) is None


def test_the_index_state_is_one_row_for_each_file(ws: str) -> None:
    _add(ws, _block(1, "quokka"))
    sqlite_index.build_index(ws)
    with sqlite3.connect(sqlite_index._db_path(ws)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM file_state WHERE path = ?", (CORPUS,)).fetchone()[0] == 1
