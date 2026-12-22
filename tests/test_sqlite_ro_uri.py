"""A read-only SQLite open names the database at its own path, whatever the path holds.

SQLite reads a ``file:`` URI by its own rules, so a ``?``, ``#`` or ``%`` in
a workspace path pasted into ``file:{path}?mode=ro`` opened another file,
named by the part before it, to write, and created it. Every read-only
open now takes its URI from ``mind_mem.sqlite_uri.read_only_uri``, which
percent-encodes the path, and a closed scan finds a ``file:`` URI built
anywhere else.
"""

from __future__ import annotations

import ast
import os
import sqlite3
from pathlib import Path
from urllib.parse import unquote

import pytest

from mind_mem.hash_chain_v2 import HashChainV2
from mind_mem.init_workspace import init as init_workspace
from mind_mem.sqlite_index import build_index, index_status
from mind_mem.sqlite_uri import read_only_uri

SRC = Path(__file__).resolve().parent.parent / "src"
HELPER = SRC / "mind_mem" / "sqlite_uri.py"
NAMES = ["a?b", "a#b", "a%41b"]


def _uri_sites(root: Path) -> list[str]:
    """Every string or f-string in *root* whose text starts with ``file:`` and goes on with no space, outside the helper."""
    found = []
    for path in sorted(root.rglob("*.py")):
        if path == HELPER:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            head = None
            if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
                head = str(node.values[0].value)
                if head == "file:" and len(node.values) > 1:
                    head += "x"
            elif isinstance(node, ast.BinOp) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                head = node.left.value + "x"  # "file:" + path
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                head = node.value
            if head and head.startswith("file:") and len(head) > 5 and not head[5].isspace():
                found.append(f"{path.relative_to(root)}:{node.lineno}")
    return sorted(found)


def test_no_file_uri_is_built_outside_the_helper() -> None:
    assert _uri_sites(SRC) == []


def test_the_scan_finds_a_file_uri_built_from_a_raw_path(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text(
        'import sqlite3\nP = "x"\nsqlite3.connect(f"file:{P}?mode=ro", uri=True)\n'
        'U = "file:/tmp/x.db?mode=ro"\nLOG = "file: x"\nV = "file:" + P + "?mode=ro"\n',
        encoding="utf-8",
    )
    assert _uri_sites(tmp_path) == ["planted.py:3", "planted.py:4", "planted.py:6"]


@pytest.mark.parametrize("name", NAMES + ["plain"])
def test_the_uri_decodes_back_to_the_path_and_keeps_read_only(name: str) -> None:
    path = f"/srv/{name}/recall.db"
    uri = read_only_uri(path)
    body, _, query = uri[len("file:") :].partition("?")
    assert query == "mode=ro"
    assert "#" not in body and "?" not in body
    assert unquote(body) == path


def test_a_windows_drive_path_keeps_its_drive_and_backslashes() -> None:
    path = "C:\\Users\\a b\\x?y#z%\\recall.db"
    uri = read_only_uri(path)
    body, _, query = uri[len("file:") :].partition("?")
    assert query == "mode=ro" and "#" not in body and "?" not in body and "\\" not in body
    assert unquote(body) == path


def test_a_path_like_is_taken() -> None:
    assert read_only_uri(Path("/srv/a?b/recall.db")) == read_only_uri("/srv/a?b/recall.db")


@pytest.mark.parametrize("name", NAMES)
def test_the_uri_opens_the_file_read_only(tmp_path: Path, name: str) -> None:
    folder = tmp_path / name
    folder.mkdir()
    db = folder / "x.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (v)")
        conn.execute("INSERT INTO t VALUES (7)")
    conn = sqlite3.connect(read_only_uri(str(db)), uri=True)
    try:
        assert conn.execute("SELECT v FROM t").fetchall() == [(7,)]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO t VALUES (8)")
    finally:
        conn.close()
    assert sorted(os.listdir(tmp_path)) == [name]


@pytest.mark.parametrize("name", NAMES)
def test_the_index_status_door_reads_the_index_in_the_folder(tmp_path: Path, name: str) -> None:
    ws = tmp_path / name
    ws.mkdir()
    init_workspace(str(ws))
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as handle:
        handle.write("\n[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: one decision\n")
    build_index(str(ws), incremental=False)
    status = index_status(str(ws))
    assert status["exists"] is True and status["blocks"] >= 1
    assert sorted(os.listdir(tmp_path)) == [name]


@pytest.mark.parametrize("name", NAMES)
def test_the_read_only_chain_door_reads_the_chain_in_the_folder(tmp_path: Path, name: str) -> None:
    folder = tmp_path / name
    folder.mkdir()
    db = str(folder / "chain.db")
    HashChainV2(db).append("D-20260101-001", "create", "one")
    chain = HashChainV2.open_readonly(db)
    assert chain.length == 1
    assert chain.verify_chain()[0] is True
    assert sorted(os.listdir(tmp_path)) == [name]


@pytest.mark.skipif(os.name != "posix", reason="a folder name that is not valid UTF-8 exists on POSIX only")
def test_the_read_only_chain_door_reads_a_chain_in_a_folder_whose_name_is_not_utf8(tmp_path: Path) -> None:
    made = tmp_path / "made"
    made.mkdir()
    HashChainV2(str(made / "chain.db")).append("D-20260101-001", "create", "one")
    folder = os.fsencode(tmp_path) + b"/a\xffb"
    os.rename(os.fsencode(made), folder)
    chain = HashChainV2.open_readonly(os.fsdecode(folder + b"/chain.db"))
    assert chain.length == 1
    assert os.listdir(os.fsencode(tmp_path)) == [b"a\xffb"]
