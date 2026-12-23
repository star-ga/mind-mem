# Copyright 2026 STARGA, Inc.
"""An append to the sealed graph record after one that stopped part way: the new line is whole and read back.

A file that ends in the middle of a line gets a line break first. The append reads its line back and opens it
before it returns, so the caller deletes the graph rows only when they are on disk. The reader takes each whole
line and names a broken one by number. The rotation refuses a whole line that holds no sealed field.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _rotation_helpers import NEW_PASSPHRASE, data_tree, rotate
from _sealed_graph_helpers import graph_tables, graph_workspace
from _sealed_purge_helpers import SEALED_REL
from _sealed_workspace import PASSPHRASE, SEALED_ID

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager
from mind_mem.sealed_graph_rows import RECORD_REL, SealedRecordError, _append, move_graph_rows, read_records

MOVED = {"edges": [(1, {"subject": "lanternquay", "predicate": "supports", "object": "keelstone"})]}
TORN = b'{"counts": {"edges": 1}, "file": "x.md", "rows": "TU1F'


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    made = graph_workspace(tmp_path, monkeypatch)
    encrypt_workspace(str(made))
    return made


def test_an_append_after_a_torn_line_starts_a_new_line_and_the_reader_names_the_broken_one(ws: Path) -> None:
    path = ws / RECORD_REL
    path.write_bytes(path.read_bytes() + TORN)
    _append(str(ws), RECORD_REL, "tasks/TASKS.md", MOVED, EncryptionManager(str(ws), PASSPHRASE))
    assert path.read_bytes().endswith(b"\n") and TORN + b"\n" in path.read_bytes()
    broken: list[int] = []
    records = read_records(str(ws), PASSPHRASE, broken=broken)
    assert len(records) == 2 and broken == [2]
    assert records[-1]["rows"] == {"edges": [MOVED["edges"][0][1]]}


def test_an_append_that_does_not_read_back_raises_and_the_rows_stay_in_the_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    made = graph_workspace(tmp_path, monkeypatch)
    em = EncryptionManager(str(made), PASSPHRASE)
    before = graph_tables(made)
    monkeypatch.setattr(em, "decrypt", lambda data: b"not the rows")
    with pytest.raises(SealedRecordError, match="did not read back"):
        move_graph_rows(str(made), SEALED_REL, [SEALED_ID], em)
    assert graph_tables(made) == before


def test_a_rotation_refuses_a_whole_line_that_holds_no_sealed_field(ws: Path) -> None:
    path = ws / RECORD_REL
    path.write_bytes(TORN + b"\n" + path.read_bytes())
    corpus = sorted(str((ws / rel).resolve()) for rel in (SEALED_REL, "decisions/DECISIONS.md"))
    before = data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus)
    assert proc.returncode == 3 and "line 1" in proc.stdout and "damaged" in proc.stdout, proc.stdout + proc.stderr
    assert data_tree(ws) == before
