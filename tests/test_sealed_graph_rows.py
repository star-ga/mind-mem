"""`encrypt_workspace` moves the knowledge-graph rows of a file into a sealed
record before it seals the file: the graph keeps no text of a sealed file, and
the record gives each moved row back with the passphrase only."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from _sealed_graph_helpers import GRAPH_TOKEN, OUTSIDE_SOURCE, SHARED, graph_files_holding, graph_tables, graph_workspace, rows_naming, tree
from _sealed_purge_helpers import SEALED_REL
from _sealed_workspace import PASSPHRASE, SEALED_ID, seal

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import has_magic

SRC = Path(__file__).resolve().parent.parent / "src" / "mind_mem"
RECORD = Path("memory") / "graph_sealed_rows.jsonl"


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _sealed(path: Path) -> bool:
    return has_magic(path.read_bytes()[:16])


def _moved(before: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """The rows of *before* that the move takes: those of the sealed block and the entity that only they name."""
    out: dict[str, list[dict]] = {}
    for table in ("edges", "edge_proposals"):
        rows = [r for r in before.get(table, []) if str(r["source_block_id"]).split("::", 1)[0] == SEALED_ID]
        if rows:
            out[table] = rows
    out["entities"] = [r for r in before["entities"] if r["id"] == GRAPH_TOKEN]
    out["aliases"] = [r for r in before["aliases"] if r["entity_id"] == GRAPH_TOKEN]
    return out


@pytest.mark.parametrize("sealed", [False, True], ids=["plain-twin-control", "sealed"])
def test_no_text_of_a_sealed_file_stays_in_the_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sealed: bool) -> None:
    import sqlite3

    ws = graph_workspace(tmp_path, monkeypatch)
    reader = sqlite3.connect(str(ws / "memory" / "knowledge_graph.db"))
    reader.execute("SELECT count(*) FROM edges").fetchone()
    try:
        if sealed:
            assert encrypt_workspace(str(ws)) == {"encrypted": 2, "skipped": 0, "failed": 0}
        with_open = graph_files_holding(ws, GRAPH_TOKEN)
    finally:
        reader.close()
    after_close = graph_files_holding(ws, GRAPH_TOKEN)
    if sealed:
        assert with_open == after_close == []
        assert rows_naming(ws) == {}
        kept = graph_tables(ws)
        assert [(e["subject"], e["source_block_id"]) for e in kept["edges"]] == [(SHARED, OUTSIDE_SOURCE)]
        assert {e["id"] for e in kept["entities"]} == {SHARED, "keelstone"}
    else:
        # The control: the search and the count see what they look for in the same files.
        assert "memory/knowledge_graph.db" in with_open + after_close
        assert rows_naming(ws) == {"edge_proposals": 2, "edges": 1}


def test_the_record_gives_each_moved_row_back_byte_equal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sealed_graph_rows import read_records

    ws = graph_workspace(tmp_path, monkeypatch)
    before = graph_tables(ws)
    encrypt_workspace(str(ws))
    records = read_records(str(ws), PASSPHRASE)
    assert len(records) == 1
    assert records[0]["file"] == SEALED_REL
    assert records[0]["rows"] == _moved(before)
    assert records[0]["counts"] == {t: len(r) for t, r in sorted(_moved(before).items())}
    raw = (ws / RECORD).read_bytes().lower()
    assert GRAPH_TOKEN.encode() not in raw and SEALED_ID.lower().encode() not in raw


@pytest.mark.parametrize("passphrase", [None, "a-wrong-passphrase-here"], ids=["absent", "wrong"])
def test_the_record_refuses_without_the_passphrase_and_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passphrase) -> None:
    from mind_mem.sealed_graph_rows import SealedRecordError, read_records

    ws = graph_workspace(tmp_path, monkeypatch)
    encrypt_workspace(str(ws))
    before = tree(ws)
    with pytest.raises(SealedRecordError, match="passphrase"):
        read_records(str(ws), passphrase)
    assert tree(ws) == before


def test_a_workspace_with_no_graph_opens_none_and_makes_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import sealed_graph_rows

    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    opened: list[str] = []
    real = sealed_graph_rows.sqlite3.connect
    monkeypatch.setattr(sealed_graph_rows.sqlite3, "connect", lambda p, *a, **k: opened.append(str(p)) or real(p, *a, **k))
    assert encrypt_workspace(str(ws)) == {"encrypted": 2, "skipped": 0, "failed": 0}
    assert not any("knowledge_graph" in p for p in opened)
    assert not (ws / "memory" / "knowledge_graph.db").exists() and not (ws / RECORD).exists()


def test_a_failed_append_leaves_the_file_plain_and_the_rows_in_the_graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import sealed_graph_rows

    ws = graph_workspace(tmp_path, monkeypatch)
    before = graph_tables(ws)

    def fail(*_a: object, **_k: object) -> None:
        raise OSError("forced append failure")

    monkeypatch.setattr(sealed_graph_rows, "_append", fail)
    assert encrypt_workspace(str(ws)) == {"encrypted": 1, "skipped": 0, "failed": 1}
    assert not _sealed(ws / SEALED_REL)
    assert graph_tables(ws) == before and not (ws / RECORD).exists()


def test_one_log_line_names_the_file_and_the_counts_and_no_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import sealed_graph_rows

    ws = graph_workspace(tmp_path, monkeypatch)
    lines: list[tuple[str, dict]] = []
    monkeypatch.setattr(sealed_graph_rows._log, "info", lambda event, **kw: lines.append((event, kw)))
    encrypt_workspace(str(ws))
    assert lines == [("graph_rows_sealed", {"path": SEALED_REL, "counts": {"aliases": 1, "edge_proposals": 2, "edges": 1, "entities": 1}})]


def test_a_file_an_earlier_release_sealed_loses_its_graph_rows_on_the_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.sealed_graph_rows import read_records

    ws = graph_workspace(tmp_path, monkeypatch)
    before = graph_tables(ws)
    seal(ws)  # sealed the way an earlier release did: in place, graph rows left behind
    assert rows_naming(ws)
    assert encrypt_workspace(str(ws)) == {"encrypted": 1, "skipped": 1, "failed": 0}
    assert rows_naming(ws) == {} and graph_files_holding(ws, GRAPH_TOKEN) == []
    assert [r["rows"] for r in read_records(str(ws), PASSPHRASE)] == [_moved(before)]


_CRASH = textwrap.dedent(
    """
    import os, sys
    point, ws = sys.argv[1], sys.argv[2]
    from mind_mem import sealed_graph_rows
    from mind_mem.encryption import EncryptionManager
    def die(*a, **k):
        os._exit(9)
    if point == "after-append":
        sealed_graph_rows._delete_rows = die
    elif point == "after-delete":
        sealed_graph_rows._drop_freed = die
    elif point == "before-seal":
        real = EncryptionManager.encrypt_file
        def seal_or_die(self, path):
            if path.endswith("TASKS.md"):
                os._exit(9)
            real(self, path)
        EncryptionManager.encrypt_file = seal_or_die
    from mind_mem.block_store_encrypted import encrypt_workspace
    encrypt_workspace(ws)
    """
)


@pytest.mark.parametrize("point", ["after-append", "after-delete", "before-seal"])
def test_a_crash_at_any_step_loses_no_row_and_seals_no_file_with_a_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str) -> None:
    from mind_mem.sealed_graph_rows import read_records

    ws = graph_workspace(tmp_path, monkeypatch)
    moved = _moved(graph_tables(ws))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.run([sys.executable, "-c", _CRASH, point, str(ws)], env=env, capture_output=True, timeout=180)
    assert proc.returncode == 9, proc.stderr.decode()[-2000:]
    assert not _sealed(ws / SEALED_REL)
    in_record = [r["rows"] for r in read_records(str(ws), PASSPHRASE)]
    if point == "after-append":
        assert in_record == [moved] and rows_naming(ws)  # the rows are in both places: nothing is lost
    else:
        assert in_record == [moved] and rows_naming(ws) == {}
    encrypt_workspace(str(ws))
    assert _sealed(ws / SEALED_REL) and rows_naming(ws) == {} and graph_files_holding(ws, GRAPH_TOKEN) == []
    lines = [r["rows"] for r in read_records(str(ws), PASSPHRASE)]
    assert lines == ([moved, moved] if point == "after-append" else [moved])


# --- the one graph delete outside a merge reversal ---------------------------

_GRAPH_TABLES = ("edges", "edge_proposals", "entities", "aliases")
#: Each function in ``src`` allowed to delete rows of a graph table, by file.
_ALLOWED = {("knowledge_graph.py", "reverse_entity_merge"), ("sealed_graph_rows.py", "_delete_rows")}


def _graph_deletes(path: Path, source: str) -> set[tuple[str, str]]:
    """``(file name, enclosing function)`` of each string in *source* that deletes from a graph table."""
    found = set()
    tree_ = ast.parse(source)
    for fn in ast.walk(tree_):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            parts = [node.value] if isinstance(node, ast.Constant) and isinstance(node.value, str) else []
            if isinstance(node, ast.JoinedStr):
                parts = ["".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))]
            for text in parts:
                low = " ".join(text.lower().replace('"', " ").split())
                if any(f"delete from {t} " in low + " " for t in _GRAPH_TABLES):
                    found.add((path.name, fn.name))
    return found


def test_only_the_merge_reversal_and_the_move_delete_graph_rows() -> None:
    found: set[tuple[str, str]] = set()
    for path in sorted(SRC.rglob("*.py")):
        found |= _graph_deletes(path, path.read_text(encoding="utf-8"))
    assert found == _ALLOWED


def test_the_pin_sees_a_planted_third_delete() -> None:
    planted = 'def sneak(conn):\n    conn.execute("DELETE FROM aliases WHERE alias = ?", ("x",))\n'
    assert _graph_deletes(Path("planted.py"), planted) == {("planted.py", "sneak")}


@pytest.mark.xfail(strict=True, reason="a passphrase rotation leaves the sealed graph record under the old key")
def test_a_passphrase_rotation_keeps_the_record_readable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.encryption import EncryptionManager
    from mind_mem.sealed_graph_rows import read_records

    ws = graph_workspace(tmp_path, monkeypatch)
    encrypt_workspace(str(ws))
    corpus = [str(ws / SEALED_REL), str(ws / "decisions" / "DECISIONS.md")]
    new = "a-new-passphrase-after-rotation"
    assert EncryptionManager(str(ws), PASSPHRASE).rotate_key(new, corpus) == 2
    assert len(read_records(str(ws), new)) == 1
