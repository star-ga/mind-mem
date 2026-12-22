# Copyright 2026 STARGA, Inc.
"""A block id that is a prefix of another id names only its own block.

``D-20260101-100`` is a prefix of ``D-20260101-1000``. The header match of
:func:`mind_mem.block_lookup._locate_block_in_text` compares the whole id:
a substring or prefix test there sends a delete, an update, the create-only
check, the undo splice and the undo withdraw to the other block.
"""

from __future__ import annotations

import json

import pytest

from mind_mem.block_lookup import _locate_block_in_text
from mind_mem.block_store import _render_block
from mind_mem.record_restore import _segment, _splice
from mind_mem.record_undo import _withdraw

SHORT, LONG = "D-20260101-100", "D-20260101-1000"


def _block(block_id: str, word: str) -> dict:
    return {"_id": block_id, "Statement": f"{word} statement", "Status": "pending"}


def _pair(first: str, second: str) -> str:
    return _render_block(_block(first, f"one-{first}")) + "\n" + _render_block(_block(second, f"two-{second}"))


@pytest.mark.parametrize("order", [(SHORT, LONG), (LONG, SHORT)], ids=["short-first", "long-first"])
def test_locate_finds_only_the_named_block(order: tuple[str, str]) -> None:
    text = _pair(*order)
    for block_id in (SHORT, LONG):
        start, _end, segment = _locate_block_in_text(text, block_id) or (0, 0, "")
        assert text.split("\n")[start] == f"[{block_id}]"
        assert f"[{block_id}]" in segment and f"{block_id} statement" in segment
    assert _locate_block_in_text(_render_block(_block(LONG, "x")), SHORT) is None
    assert _locate_block_in_text(_render_block(_block(SHORT, "x")), LONG) is None


@pytest.mark.parametrize("order", [(SHORT, LONG), (LONG, SHORT)], ids=["short-first", "long-first"])
def test_undo_splice_and_withdraw_touch_only_the_named_block(order: tuple[str, str]) -> None:
    text = _pair(*order)
    other = {SHORT: LONG, LONG: SHORT}
    for block_id in (SHORT, LONG):
        assert f"[{block_id}]" in (_segment(text, block_id) or "") and f"[{other[block_id]}]" not in (_segment(text, block_id) or "")
        spliced = _splice(text, block_id, _render_block(_block(block_id, "new")).rstrip("\n"))
        assert _segment(spliced, other[block_id]) == _segment(text, other[block_id])
        assert "new statement" in (_segment(spliced, block_id) or "")
        withdrawn = _withdraw(text, block_id)
        assert _locate_block_in_text(withdrawn, block_id) is None
        assert _segment(withdrawn, other[block_id]) == _segment(text, other[block_id])


@pytest.fixture
def store(tmp_path, monkeypatch: pytest.MonkeyPatch):
    from mind_mem.governance_gate import evict_gate
    from mind_mem.init_workspace import init
    from mind_mem.storage import get_block_store

    path = str(tmp_path / "ws")
    init(path)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", path)
    yield path, get_block_store(path)
    evict_gate(path)


def _write(ws: str, st, block: dict, *, create: bool = False) -> None:
    from mind_mem.enums import IngestTier
    from mind_mem.governance_gate import get_gate

    with get_gate(ws).admit_block("WRITE", block["_id"], json.dumps(block, sort_keys=True), tier=IngestTier.AUTO_CAPTURE, actor="t"):
        (st.create_block if create else st.write_block)(block)


def _statements(st) -> dict[str, str]:
    st.invalidate_cache()
    return {str(b["_id"]): str(b.get("Statement")) for b in st.get_all() if str(b["_id"]) in (SHORT, LONG)}


@pytest.mark.parametrize("order", [(SHORT, LONG), (LONG, SHORT)], ids=["short-first", "long-first"])
def test_door_update_and_delete_touch_only_the_named_block(store, order: tuple[str, str]) -> None:
    from mind_mem.governance_gate import get_gate

    ws, st = store
    for block_id in order:
        _write(ws, st, _block(block_id, f"old-{block_id}"), create=True)
    for block_id in order:
        _write(ws, st, _block(block_id, f"new-{block_id}"))
    assert _statements(st) == {SHORT: f"new-{SHORT} statement", LONG: f"new-{LONG} statement"}
    target, other = order[0], order[1]
    with get_gate(ws).admit_delete(target, rationale="operator removes one", actor="op"):
        assert st.delete_block(target) is True
    assert _statements(st) == {other: f"new-{other} statement"}


@pytest.mark.parametrize("present, created", [(LONG, SHORT), (SHORT, LONG)])
def test_door_create_only_sees_only_the_named_block(store, present: str, created: str) -> None:
    from mind_mem.block_create import BlockExistsError

    ws, st = store
    # The value names the other id, so the text holds ``[<created>]`` and the header scan runs.
    _write(ws, st, {**_block(present, "first"), "Rationale": f"see [{created}]"}, create=True)
    _write(ws, st, _block(created, "second"), create=True)  # the other id is no clash
    assert _statements(st) == {present: "first statement", created: "second statement"}
    with pytest.raises(BlockExistsError):
        _write(ws, st, _block(created, "third"), create=True)
