# Copyright 2026 STARGA, Inc.
"""A released withheld row is bound by the date range and the caller's root files ahead of the window.

The index pulls released withheld rows back with one statement that ends in ``LIMIT``.
The date bound (``since`` / ``until``) and the caller's readable root files narrow that
statement itself. A bound applied after the ``LIMIT``, or not at all, lets released rows
out of range or out of the caller's view take the window, or reach the caller.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

TERM = "zqdatewindow"
IDS = [f"INBOX-20260101-{n:03d}" for n in range(1, 31)]  # weaker with each id: fewer terms, more filler
READABLE = "D-20260102-002"


def _released_workspace(root: Path, *, in_range: int) -> None:
    """30 released inbox rows, dated 2025 except the last *in_range*; one readable decision holds the term too."""
    from mind_mem import sqlite_index
    from mind_mem.block_store import _render_block
    from mind_mem.init_workspace import init

    root.mkdir()
    init(str(root))
    blocks = [
        {"_id": bid, "Statement": " ".join([TERM] * (30 - i) + [f"filler{j}" for j in range(i * 3)]),
         "Date": "2025-01-01" if i < 30 - in_range else "2026-06-01", "Type": "inbox", "Status": "pending"}
        for i, bid in enumerate(IDS)
    ]  # fmt: skip
    (root / "memory" / "INBOX.md").write_text("\n".join(_render_block(b) for b in blocks), encoding="utf-8")
    readable = {"_id": READABLE, "Statement": f"{TERM} readable", "Date": "2026-06-01", "Status": "active", "Type": "decision"}
    (root / "decisions" / "DECISIONS.md").write_text(_render_block(readable), encoding="utf-8")
    sqlite_index.build_index(str(root), incremental=False)
    release = {"_id": "D-20260102-001", "Statement": "Release approved.", "Date": "2026-01-02", "Status": "active", "Type": "decision"}
    (root / "decisions" / "DECISIONS.md").write_text(
        _render_block(readable) + "\n" + _render_block({**release, "Releases": IDS}), encoding="utf-8"
    )
    with sqlite3.connect(sqlite_index._db_path(str(root))) as conn:
        parked = conn.execute("SELECT COUNT(*) FROM blocks_fts_withheld").fetchone()[0]
    assert parked >= 30, f"positive control: every released row waits in the withheld table ({parked})"


def _ids(root: Path, limit: int, **kw: object) -> list[str]:
    from mind_mem import sqlite_index

    return [hit["_id"] for hit in sqlite_index.query_index(str(root), TERM, limit=limit, rerank=False, retrieve_wide_k=limit, **kw)]


def test_the_date_bound_narrows_the_released_rows_ahead_of_the_window(tmp_path: Path) -> None:
    root = tmp_path / "dw"
    _released_workspace(root, in_range=1)
    released = [bid for bid in _ids(root, 40, since="2026-01-01") if bid.startswith("INBOX-")]
    assert released == [IDS[29]], f"a wide window finds only the one released row in range ({released})"
    narrow = [bid for bid in _ids(root, 3, since="2026-01-01") if bid.startswith("INBOX-")]
    assert narrow == [IDS[29]], f"out-of-range released rows took the window ({narrow})"
    before = [bid for bid in _ids(root, 40, until="2025-12-31") if bid.startswith("INBOX-")]
    assert sorted(before) == IDS[:29], f"the upper bound keeps the released rows in range only ({before})"


def test_the_released_rows_stay_inside_the_callers_root_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "rs"
    _released_workspace(root, in_range=30)
    acl = {"default_policy": "deny", "agents": {"dec": {"namespaces": [], "read": ["decisions"], "write": []}}}
    (root / "mind-mem-acl.json").write_text(json.dumps(acl), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_SCOPE", "user")
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)
    unbound = _ids(root, 40)
    assert READABLE in unbound and set(IDS) <= set(unbound), f"positive control: an unbound caller gets every released row ({unbound})"
    bound = _ids(root, 40, agent_id="dec")
    assert bound == [READABLE], f"a released row outside the caller's root files reached it ({bound})"
