# Copyright 2026 STARGA, Inc.
"""P7390: the replay files are private, bounded, and carried by no export, backup, snapshot or federation surface;
the replay result is a ``replay`` key of the retrieval diagnostics and never touches a ranked list.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import tarfile
from datetime import date
from pathlib import Path

import pytest

from mind_mem import recall_replay as rr
from mind_mem import recall_replay_store as store
from tests.test_recall_replay_doors import FLAG_ON, _quartz_workspace

TOKEN = "ZQREPLAYTOKEN"


def _record(ws: str, query: str = TOKEN) -> None:
    rr.record_sample(ws, query, 10, ["D-20260101-001"])


def _mode(path: str) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_sample_and_report_files_are_created_private_even_under_a_open_umask(tmp_path) -> None:
    ws = _quartz_workspace(tmp_path, FLAG_ON)
    old = os.umask(0)
    try:
        _record(ws)
        store.write_report(ws, {"status": "unverified"})
    finally:
        os.umask(old)
    assert _mode(rr.sample_path(ws)) == 0o600
    assert _mode(store.report_path(ws)) == 0o600


def test_an_existing_wide_sample_file_is_narrowed_on_the_next_append(tmp_path) -> None:
    ws = _quartz_workspace(tmp_path, FLAG_ON)
    _record(ws)
    os.chmod(rr.sample_path(ws), 0o644)
    _record(ws)
    assert _mode(rr.sample_path(ws)) == 0o600


def test_the_row_cap_stops_the_log_and_the_report_says_so(tmp_path, monkeypatch) -> None:
    ws = _quartz_workspace(tmp_path, FLAG_ON)
    monkeypatch.setattr(store, "MAX_SAMPLE_ROWS", 3)
    results = [store.append_row(ws, {"query": f"q{n}", "served": []}) for n in range(5)]
    assert results == [True, True, True, False, False]
    rows, capped = store.read_rows(ws)
    assert [r["query"] for r in rows] == ["q0", "q1", "q2"] and capped is True
    assert rr.replay_samples(ws)["sample_capped"] is True


def test_the_byte_cap_bounds_both_writing_and_reading(tmp_path, monkeypatch) -> None:
    ws = _quartz_workspace(tmp_path, FLAG_ON)
    monkeypatch.setattr(store, "MAX_SAMPLE_BYTES", 300)
    written = sum(store.append_row(ws, {"query": "x" * 100, "served": []}) for _ in range(10))
    assert 1 <= written < 10
    assert os.path.getsize(rr.sample_path(ws)) <= 300 + 200  # at most one row past the cap, never an unbounded log
    # a log that grew beyond the cap by other means is read only up to the cap
    with open(rr.sample_path(ws), "ab") as handle:
        handle.write((json.dumps({"query": "y" * 100, "served": []}) + "\n").encode() * 20)
    rows, capped = store.read_rows(ws)
    assert capped is True and len(rows) < 25


def test_a_symlinked_sample_file_is_neither_read_nor_written(tmp_path) -> None:
    ws = _quartz_workspace(tmp_path, FLAG_ON)
    outside = tmp_path / "outside.jsonl"
    outside.write_text(json.dumps({"query": "SECRETOUTSIDE", "served": []}) + "\n", encoding="utf-8")
    os.makedirs(os.path.dirname(rr.sample_path(ws)), exist_ok=True)
    os.symlink(outside, rr.sample_path(ws))
    assert store.read_rows(ws) == ([], False)
    with pytest.raises(OSError):
        store.append_row(ws, {"query": "x", "served": []})
    assert "SECRETOUTSIDE" in outside.read_text(encoding="utf-8") and outside.read_text(encoding="utf-8").count("\n") == 1
    # the serving path swallows the failure: a recall is never failed by its observer
    from mind_mem.recall import recall

    assert recall(ws, "quartz widget", scoring_instant=date(2026, 1, 1))


def test_a_directory_in_place_of_the_sample_file_reads_nothing(tmp_path) -> None:
    ws = _quartz_workspace(tmp_path, FLAG_ON)
    os.makedirs(rr.sample_path(ws))
    assert store.read_rows(ws) == ([], False)


# --- carried by no other surface -----------------------------------------------------------------


def test_backup_archive_does_not_hold_the_sample(tmp_path) -> None:
    from mind_mem.backup_restore import backup_workspace

    ws = _quartz_workspace(tmp_path / "w", FLAG_ON) if (tmp_path / "w").mkdir() is None else ""
    _record(ws)
    out = backup_workspace(ws, str(tmp_path / "b.tar.gz"))
    with tarfile.open(out) as tar:
        names = tar.getnames()
        blob = b"".join(f.read() for m in tar.getmembers() if (f := tar.extractfile(m)) is not None)
    assert any(n.endswith("DECISIONS.md") for n in names)  # control: the archive holds the corpus
    assert not any("recall_replay" in n or n.startswith(".mind-mem") for n in names)
    assert TOKEN.encode() not in blob


def test_export_memory_and_jsonl_export_do_not_carry_the_sample(tmp_path, monkeypatch) -> None:
    from mind_mem.backup_restore import export_jsonl
    from mind_mem.mcp.tools.memory_ops import export_memory

    ws = _quartz_workspace(tmp_path, FLAG_ON)
    _record(ws)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    exported = export_memory()
    assert "quartz widget item 1" in exported  # control: blocks are exported
    assert TOKEN not in exported
    out = tmp_path / "e.jsonl"
    assert export_jsonl(ws, str(out)) > 0 and TOKEN not in out.read_text(encoding="utf-8")


def test_block_store_snapshot_does_not_hold_the_sample(tmp_path) -> None:
    from mind_mem.block_store import MarkdownBlockStore

    ws = _quartz_workspace(tmp_path, FLAG_ON)
    _record(ws)
    snap = tmp_path / "snap"
    manifest = MarkdownBlockStore(ws).snapshot(str(snap))
    walked = [os.path.join(r, f) for r, _d, fs in os.walk(snap) for f in fs]
    assert any(p.endswith("DECISIONS.md") for p in walked) and manifest
    assert not any("recall_replay" in p for p in walked)
    assert TOKEN not in json.dumps(manifest, default=str)


def test_no_replicated_directory_list_names_the_replay_folder() -> None:
    from mind_mem import corpus_registry as cr

    for lists in (cr.BACKUP_DIRS, cr.SNAPSHOT_DIRS, cr.CORPUS_DIRS):
        assert ".mind-mem" not in lists


def test_federation_state_does_not_hold_the_sample(tmp_path, monkeypatch) -> None:
    from mind_mem.memory_mesh import MemoryMesh
    from mind_mem.v4.federation import ensure_federation_schema, list_conflicts

    ws = _quartz_workspace(tmp_path, {**FLAG_ON, "v4": {"federation": {"enabled": True}}})
    _record(ws)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)  # an explicit config path wins over the workspace file
    ensure_federation_schema(ws)
    surfaces = json.dumps([[c.__dict__ for c in list_conflicts(ws)], MemoryMesh().status()], default=str)
    assert TOKEN not in surfaces


# --- diagnostics ----------------------------------------------------------------------------------


def _registered(name: str):
    from mind_mem.mcp.server import mcp

    return {tool.name: tool.fn for tool in asyncio.run(mcp.list_tools())}[name]


def test_replay_is_a_key_of_the_diagnostics_only_when_a_report_exists(tmp_path, monkeypatch, capsys) -> None:
    from mind_mem import mm_cli
    from mind_mem.retrieval_graph import retrieval_diagnostics

    ws = _quartz_workspace(tmp_path, FLAG_ON)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    tool = _registered("retrieval_diagnostics")
    before = json.loads(tool())
    assert "replay" not in before
    assert store.diagnostics_with_replay(ws, last_n=20) == retrieval_diagnostics(ws, last_n=20)  # bytes of base
    assert mm_cli.main(["recall", "quartz widget"]) == 0 and mm_cli.main(["recall-replay"]) == 0
    capsys.readouterr()
    after = json.loads(tool())
    stored = json.loads(Path(store.report_path(ws)).read_text(encoding="utf-8"))
    assert after["replay"] == stored and stored["overlap_at_k"] == 1.0
    assert {k: v for k, v in after.items() if k != "replay"}.keys() == before.keys()
    assert mm_cli.main(["explain", "quartz widget", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["diagnostics"]["replay"] == stored


def test_a_stored_report_never_changes_a_ranked_list(tmp_path) -> None:
    from mind_mem.recall import recall

    ws = _quartz_workspace(tmp_path, {})
    served = json.dumps(recall(ws, "quartz widget", scoring_instant=date(2026, 1, 1)), sort_keys=True, default=str)
    store.write_report(ws, {"status": "ok", "overlap_at_k": 0.0})
    assert json.dumps(recall(ws, "quartz widget", scoring_instant=date(2026, 1, 1)), sort_keys=True, default=str) == served


def test_an_oversized_or_corrupt_report_adds_no_key(tmp_path, monkeypatch) -> None:
    ws = _quartz_workspace(tmp_path, {})
    os.makedirs(os.path.dirname(store.report_path(ws)), exist_ok=True)
    Path(store.report_path(ws)).write_text("{not json", encoding="utf-8")
    assert store.with_replay_report(ws, {"a": 1}) == {"a": 1}
    text = json.dumps({"x": "y" * 50})
    Path(store.report_path(ws)).write_text(text, encoding="utf-8")
    assert store.with_replay_report(ws, {"a": 1}) == {"a": 1, "replay": {"x": "y" * 50}}  # control: it is a valid report
    monkeypatch.setattr(store, "MAX_REPORT_BYTES", len(text) - 1)  # one byte over the bound, still valid JSON
    assert store.with_replay_report(ws, {"a": 1}) == {"a": 1}
