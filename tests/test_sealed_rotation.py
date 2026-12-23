"""A passphrase rotation that stops at any point loses nothing, and a second
run with the same new passphrase finishes it; another passphrase is refused.

The children of this module keep each derived key (the pair of a passphrase and
a salt is derived one time), so a cell does not wait for the same 600,000 rounds
again in each child. One cell, the whole rotation, runs without that and makes
its two real derivations. The product's rounds are not changed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path

import pytest
from _rotation_helpers import (
    KDF_CACHE_ENV,
    KILL_POINTS,
    NEW_PASSPHRASE,
    THIRD_PASSPHRASE,
    data_tree,
    files_holding,
    leftovers,
    open_all,
    open_record,
    rotate,
)
from _sealed_graph_helpers import GRAPH_TOKEN, forms, graph_workspace
from _sealed_purge_helpers import SEALED_REL
from _sealed_workspace import PASSPHRASE

from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.sealed_graph_rows import RECORD_REL, SealedRecordError, read_records
from mind_mem.sealed_index import index_sealed_count


@pytest.fixture(scope="module")
def _keys(tmp_path_factory: pytest.TempPathFactory) -> str:
    return str(tmp_path_factory.mktemp("derived-keys"))


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch, _keys: str) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    monkeypatch.setenv(KDF_CACHE_ENV, _keys)


def _sealed_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, indexed: bool = True) -> tuple[Path, list[str]]:
    ws = graph_workspace(tmp_path, monkeypatch)  # an indexed workspace: sealing removes its rows and stores the sealed count
    if not indexed:  # no recall index at all: sealing has no row to remove and stores no count
        for name in os.listdir(ws / ".mind-mem-index"):
            os.remove(ws / ".mind-mem-index" / name)
    encrypt_workspace(str(ws))
    return ws, sorted(str((ws / rel).resolve()) for rel in (SEALED_REL, "decisions/DECISIONS.md"))


def _lines(ws: Path) -> list[dict]:
    return [json.loads(raw) for raw in (ws / RECORD_REL).read_bytes().splitlines()]


def _assert_end_state(ws: Path, corpus: list[str], plain: dict, rows: list, before: list[dict]) -> None:
    assert open_all(ws, NEW_PASSPHRASE, corpus) == plain
    assert open_record(ws, NEW_PASSPHRASE, RECORD_REL) == rows
    snapshot = data_tree(ws)
    assert set(open_all(ws, PASSPHRASE, corpus).values()) == {None}
    assert set(open_record(ws, PASSPHRASE, RECORD_REL)) == {None}
    with pytest.raises(SealedRecordError):
        read_records(str(ws), PASSPHRASE)
    assert data_tree(ws) == snapshot
    after = _lines(ws)
    assert len(after) == len(before)
    for line, old in zip(after, before):
        assert {k: v for k, v in line.items() if k not in ("rows", "sha256")} == {
            k: v for k, v in old.items() if k not in ("rows", "sha256")
        }
        assert line["sha256"] == hashlib.sha256(base64.b64decode(line["rows"])).hexdigest()
        assert line["rows"] != old["rows"]
    assert leftovers(ws) == []


def test_a_stop_after_the_first_swap_leaves_each_file_open_under_one_passphrase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    plain = open_all(ws, PASSPHRASE, corpus)
    assert all(plain.values())
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="swap", after=1)
    assert proc.returncode == 17, proc.stdout + proc.stderr
    old, new = open_all(ws, PASSPHRASE, corpus), open_all(ws, NEW_PASSPHRASE, corpus)
    for path in corpus:
        assert plain[path] in (old[path], new[path]), f"{Path(path).name} opens under neither passphrase"


@pytest.mark.parametrize("indexed", [False, True], ids=["no-index", "sealed-index-entry"])
@pytest.mark.parametrize(("name", "point", "after"), KILL_POINTS, ids=[k[0] for k in KILL_POINTS])
def test_a_stop_at_any_point_loses_nothing_and_a_second_run_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, point: str, after: int, indexed: bool
) -> None:
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch, indexed=indexed)
    sealed_count = index_sealed_count(str(ws))
    assert sealed_count == (len(corpus) if indexed else 0)  # the sealed index entry of each corpus file
    plain, rows, before = open_all(ws, PASSPHRASE, corpus), open_record(ws, PASSPHRASE, RECORD_REL), _lines(ws)
    assert all(plain.values()) and all(rows)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point=point, after=after)
    assert proc.returncode == 17, proc.stdout + proc.stderr
    old, new = open_all(ws, PASSPHRASE, corpus), open_all(ws, NEW_PASSPHRASE, corpus)
    for path in corpus:
        assert plain[path] in (old[path], new[path]), f"{Path(path).name} opens under neither passphrase"
    rec_old, rec_new = open_record(ws, PASSPHRASE, RECORD_REL), open_record(ws, NEW_PASSPHRASE, RECORD_REL)
    for n, line in enumerate(rows):
        assert line in (rec_old[n], rec_new[n]), f"record line {n + 1} opens under neither passphrase"
    assert files_holding(ws, forms(GRAPH_TOKEN)) == []
    if name != "after the staging":  # before the pending salt no rotation is bound to a passphrase
        snapshot = data_tree(ws)
        third = rotate(ws, PASSPHRASE, THIRD_PASSPHRASE, corpus)
        assert third.returncode == 3, third.stdout + third.stderr
        assert data_tree(ws) == snapshot
    # Once ``salt`` names the incoming salt the keys are the new ones: the second run starts from them.
    outgoing = NEW_PASSPHRASE if name == "after the salt" else PASSPHRASE
    done = rotate(ws, outgoing, NEW_PASSPHRASE, corpus)
    assert done.returncode == 0, done.stdout + done.stderr
    _assert_end_state(ws, corpus, plain, rows, before)
    assert files_holding(ws, forms(GRAPH_TOKEN)) == []
    assert index_sealed_count(str(ws)) == sealed_count  # the index entry outlives the stop and the second run


def test_a_whole_rotation_reaches_the_end_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no kept key: the rotation makes its two real derivations."""
    monkeypatch.delenv(KDF_CACHE_ENV)
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    plain, rows, before = open_all(ws, PASSPHRASE, corpus), open_record(ws, PASSPHRASE, RECORD_REL), _lines(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus)
    assert proc.returncode == 0 and json.loads(proc.stdout) == {"count": 2}, proc.stdout + proc.stderr
    _assert_end_state(ws, corpus, plain, rows, before)


def test_two_equal_lines_both_stay_and_both_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    record = ws / RECORD_REL
    record.write_bytes(record.read_bytes() * 2)
    rows, before = open_record(ws, PASSPHRASE, RECORD_REL), _lines(ws)
    assert len(rows) == 2 and rows[0] == rows[1]
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    _assert_end_state(ws, corpus, open_all(ws, NEW_PASSPHRASE, corpus), rows, before)


def test_a_torn_last_line_is_kept_byte_equal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    record = ws / RECORD_REL
    torn = record.read_bytes().splitlines()[0][:40]
    record.write_bytes(record.read_bytes() + torn)
    assert len(read_records(str(ws), PASSPHRASE)) == 1
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0
    assert record.read_bytes().endswith(b"\n" + torn)
    assert len(read_records(str(ws), NEW_PASSPHRASE)) == 1


def test_the_plain_twin_holds_the_token_so_the_search_can_see_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = graph_workspace(tmp_path, monkeypatch)
    assert files_holding(ws, forms(GRAPH_TOKEN))
