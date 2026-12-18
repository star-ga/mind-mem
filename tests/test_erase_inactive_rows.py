# Copyright 2026 STARGA, Inc.
# ruff: noqa: F811  (the imported "ws" fixture is the argument of each test)
"""The erase closure reads every row of a corpus, also the rows that are not active.

A pending, quarantined or tombstoned block can sit in the middle of a derivation
chain. A row store sets ``active`` from the status, so a read with
``active_only=True`` drops that middle block, and the active block derived from it
is then never reached: it keeps serving the erased text.

Each stand-in store below obeys ``active_only`` like a real row store. The
replicated one answers ``get_all`` from an empty replica and ``get_all_primary``
from the primary. The Markdown corpus is the third store.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_read_surface_acl_tools import _blk, _w, ws  # noqa: F401

S = "D-20260101-501"
#: middle id -> (its status, the active id derived from it)
_CHAINS = {
    "IMP-D6IN-P": ("pending", "IMP-D6IN-P2"),
    "IMP-D6IN-Q": ("quarantined", "IMP-D6IN-Q2"),
    "IMP-D6IN-T": ("tombstoned", "IMP-D6IN-T2"),
}
ROWS = [
    row
    for middle, (status, child) in _CHAINS.items()
    for row in ({"_id": middle, "Status": status, "DerivedFrom": S}, {"_id": child, "Status": "active", "DerivedFrom": middle})
]
EXPECTED = frozenset(_CHAINS) | {child for _, child in _CHAINS.values()}


def _obey(active_only: bool) -> list[dict[str, Any]]:
    return [dict(row) for row in ROWS if not active_only or row["Status"] == "active"]


class _Replicated:
    """A replicated row store: an empty replica, and a primary that holds every row."""

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return []

    def get_all_primary(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return _obey(active_only)


class _Single:
    """A row store with one copy and no primary of its own."""

    def get_all(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        return _obey(active_only)


@pytest.fixture(params=[_Replicated, _Single], ids=["replicated", "single"])
def row_store(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    from mind_mem import storage

    store = request.param()
    monkeypatch.setattr(storage, "_backend_name", lambda *_args, **_kw: "postgres")
    monkeypatch.setattr(storage, "get_block_store", lambda *_args, **_kw: store)
    return store


def test_the_stand_in_drops_inactive_rows_when_asked(row_store: Any) -> None:
    from mind_mem.read_own_write import get_all_current

    active = {row["_id"] for row in get_all_current(row_store, active_only=True)}
    assert active == {child for _, child in _CHAINS.values()}, "positive control: the stand-in obeys active_only"


def test_the_plan_reaches_through_inactive_middle_rows(row_store: Any, tmp_path: Path) -> None:
    from mind_mem.derivation_closure import plan_delete

    assert set(plan_delete(str(tmp_path), {S}).reached) == EXPECTED, "an inactive middle row dropped out of the closure"


def test_the_late_pass_reaches_through_inactive_middle_rows(row_store: Any, tmp_path: Path) -> None:
    from mind_mem.derivation_closure import ERASE, ErasePlan, late_derivations

    assert set(late_derivations(str(tmp_path), ErasePlan(frozenset({S}), ERASE)).reached) == EXPECTED


def test_a_markdown_corpus_reaches_through_inactive_middle_blocks(ws: Path) -> None:
    from mind_mem import sqlite_index
    from mind_mem.derivation_closure import plan_delete

    _w(ws, "decisions/DECISIONS.md", _blk(S, "zqINSRCcanary"))
    text = "".join(
        _blk(row["_id"], f"zqIN{row['_id'][-2:]}canary", extra=f"\nDerivedFrom: {row['DerivedFrom']}").replace(
            "Status: active", f"Status: {row['Status']}"
        )
        for row in ROWS
    )
    _w(ws, "memory/IMPORTED.md", text)
    sqlite_index.build_index(str(ws))
    assert set(plan_delete(str(ws), {S}).reached) == EXPECTED
