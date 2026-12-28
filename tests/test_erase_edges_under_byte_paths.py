# Copyright 2026 STARGA, Inc.
"""An erase reads the lineage edges of a workspace whatever bytes its path holds.

The edge database is opened by a URI. A path that is not valid UTF-8 has no text form to escape, so each delete in
such a workspace raised ``UnicodeEncodeError``. A path that holds a URI character opened another file, or none.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

from mind_mem.block_lineage import add_block_edge
from mind_mem.block_store import MarkdownBlockStore
from mind_mem.init_workspace import init
from mind_mem.sqlite_uri import read_only_uri

SRC, DER = "D-20260101-001", "D-20260101-002"
#: A name that is not valid UTF-8. Windows names are Unicode, so there is no such name there (its rows are skipped).
BYTES = "ws-n" if os.name == "nt" else os.fsdecode(b"ws\xffn")
PORTABLE = ["plain", "ws#n", "ws%23n", "ws%n", "ws n", "ws&a=b", "ws;n", "ws'n", "\u8a18\u61b6#1", "cafe\u0301"]
POSIX_ONLY = ["ws?n", 'ws"n', "ws\\n", "ws\nn", "ws:n", "a?mode=rwc"]


def _made(parent: Path, name: str) -> Path:
    path = Path(str(parent), name, "ws")
    try:
        path.mkdir(parents=True)
    except (OSError, ValueError, UnicodeError):  # APFS and NTFS refuse a name that is not Unicode
        pytest.skip("this file system cannot hold the name")
    return path


@pytest.mark.parametrize(
    "name",
    [*PORTABLE, *(pytest.param(n, marks=pytest.mark.skipif(os.name == "nt", reason="not a Windows name")) for n in (*POSIX_ONLY, BYTES))],
    ids=ascii,
)
def test_an_erase_reaches_a_block_joined_by_an_edge_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    root = str(_made(tmp_path, name))
    init(root)
    blocks = "".join(f"[{bid}]\nDate: 2026-01-01\nStatus: active\nStatement: s\n\n" for bid in (SRC, DER))
    Path(root, "decisions", "DECISIONS.md").write_text(blocks, encoding="utf-8")
    add_block_edge(root, DER, SRC, "derived_from")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    before = sorted(os.listdir(tmp_path))
    reply = json.loads(delete_memory_item(SRC, "test"))
    store = MarkdownBlockStore(root)
    assert reply.get("status") == "deleted", reply
    assert store.get_by_id(SRC) is None and (store.get_by_id(DER) or {})["Status"] == "tombstoned"
    assert sorted(os.listdir(tmp_path)) == before, "the erase opened another file"


@pytest.mark.skipif(sys.platform != "linux", reason="a name that is not UTF-8 needs a file system that takes raw bytes")
def test_the_uri_opens_the_named_file_and_no_other(tmp_path: Path) -> None:
    for number, name in enumerate([BYTES, "a#b", "a?b", "a%41b", "aAb"]):
        path = os.path.join(str(tmp_path), name)
        conn = sqlite3.connect(path)
        conn.execute(f"CREATE TABLE t{number} (x)")
        conn.commit()
        conn.close()
        opened = sqlite3.connect(read_only_uri(path), uri=True)
        assert opened.execute("SELECT name FROM sqlite_master").fetchall() == [(f"t{number}",)]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            opened.execute("CREATE TABLE other (x)")
        opened.close()


def test_the_uri_of_a_plain_path_keeps_its_slashes() -> None:
    assert read_only_uri("/a/b c.db") == "file:/a/b%20c.db?mode=ro"
