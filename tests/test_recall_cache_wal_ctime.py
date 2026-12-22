"""The recall cache holds across a read when SQLite touches a WAL file without writing it.

SQLite, run as root, gives every journal and WAL file it opens the owner of
its database (``fchown``), even when the owner is already right. That moves
the file's ctime on each open and changes nothing else, so a stamp that held
the WAL's ctime moved on every recall, and a store run as root never served
from the cache. Each cell repeats that touch with a same-owner ``chown``,
which any user may make, so it checks the same property on every host.
"""

from __future__ import annotations

import os
import time

import pytest
from test_recall_cache_corpus_stamp import Q, _counting_engine, _ids, _seed

from mind_mem.recall_cache import corpus_stamp

pytestmark = pytest.mark.skipif(not hasattr(os, "chown"), reason="the touch is a POSIX chown")


def _touch_owner(path: str) -> None:
    """What SQLite does to a WAL it opens as root: give the file the owner it already has."""
    st = os.stat(path)
    before = st.st_ctime_ns
    time.sleep(0.01)
    os.chown(path, st.st_uid, st.st_gid)
    assert os.stat(path).st_ctime_ns != before, "the touch did not move the ctime on this file system"


def test_a_recall_hits_the_cache_when_sqlite_touches_the_wal_between_two_recalls(tmp_path, monkeypatch) -> None:
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import _recall_impl

    ws = _seed(tmp_path, index=True)
    wal = os.path.join(ws, ".mind-mem-index", "recall.db-wal")
    assert os.path.isfile(wal)
    calls = _counting_engine(monkeypatch)
    with use_workspace(ws):
        first = _recall_impl(Q, limit=1, backend="bm25")
        _touch_owner(wal)
        second = _recall_impl(Q, limit=1, backend="bm25")
    assert _ids(second) == _ids(first) == [("D-20261006-001", "active")]
    assert len(calls) == 1, "the second recall did not come from the cache"


def test_the_stamp_holds_when_a_wal_is_touched(tmp_path) -> None:
    ws = _seed(tmp_path, index=True)
    before = corpus_stamp(ws)
    assert before is not None
    _touch_owner(os.path.join(ws, ".mind-mem-index", "recall.db-wal"))
    assert corpus_stamp(ws) == before


@pytest.mark.parametrize("rel", [".mind-mem-index/recall.db", "decisions/DECISIONS.md"])
def test_the_stamp_still_moves_when_any_other_input_is_touched(tmp_path, rel: str) -> None:
    """The ctime still counts for every file but a WAL: an out-of-band edit that restores the mtime is still seen."""
    ws = _seed(tmp_path, index=True)
    before = corpus_stamp(ws)
    _touch_owner(os.path.join(ws, *rel.split("/")))
    after = corpus_stamp(ws)
    assert after is not None and after != before


def test_a_write_to_the_wal_still_moves_the_stamp(tmp_path) -> None:
    ws = _seed(tmp_path, index=True)
    wal = os.path.join(ws, ".mind-mem-index", "recall.db-wal")
    before = corpus_stamp(ws)
    stat = os.stat(wal)
    with open(wal, "ab") as fh:
        fh.write(b"\0" * 8)
    os.utime(wal, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # the old mtime: only the size tells the write
    after = corpus_stamp(ws)
    assert after is not None and after != before
