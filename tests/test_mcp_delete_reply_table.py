# Copyright 2026 STARGA, Inc.
"""The whole reply of ``delete_memory_item``, one row per kind, read through the MCP server.

A refusal of the gate and an error that no door expects have a fixed key and a ``message``, and beside them the facts
of the erase (``detail``, ``verified``, ``other_copies``). Every other kind has its own words. A row compares the whole
reply, so a key that is missing, new or changed fails here.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import ADVICE, CANARY, DER, FAILED, SRC, TSK, blk, files_of, make, planted, refuse_write, write
from test_governed_delete_mcp_tool import _GovernedStore

import mind_mem.mcp.server as server
from mind_mem import block_cas, governance_gate
from mind_mem.block_create import WriteVerificationError
from mind_mem.block_store import CorpusEncodingError, MarkdownBlockStore
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.mcp.tools import memory_ops
from mind_mem.storage.refusal import StoreRefused

ROOT, SHARED, TASKS = "decisions/DECISIONS.md", "shared/decisions/DECISIONS.md", "tasks/TASKS.md"
STORE_FAILED = FAILED.replace("markdown corpus", "postgres block store")
HELD = {"other_copies": {SRC: ["shared"]}}
Patch = pytest.MonkeyPatch


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: Patch) -> str:
    return make(tmp_path, monkeypatch)


def _raises(error: Exception) -> Callable[..., Any]:
    def fails(*_args: Any, **_kwargs: Any) -> Any:
        raise error

    return fails


def _alone(ws: str) -> None:
    """The source with no derived block."""
    write(ws, ROOT, blk(SRC))
    write(ws, TASKS, "")


def _delete_raises(ws: str, patch: Patch, error: Exception) -> None:
    patch.setattr(MarkdownBlockStore, "delete_block", _raises(error))


def _refused_plan(ws: str, patch: Patch) -> None:
    config = Path(ws, "mind-mem.json")
    config.write_text(
        json.dumps({**json.loads(config.read_text(encoding="utf-8")), "derivation_closure": {"max_closure": 1}}), encoding="utf-8"
    )
    write(ws, SHARED, blk(SRC))


def _unread_corpus(ws: str, patch: Patch) -> None:
    from mind_mem import derivation_corpora

    patch.setattr(derivation_corpora, "_files", _raises(planted(ws)))


def _refused_write(ws: str, patch: Patch) -> None:
    refuse_write(patch, ws, DER)
    write(ws, SHARED, blk(SRC))


def _no_store(ws: str, patch: Patch) -> None:
    patch.setattr(memory_ops, "get_block_store", _raises(planted(ws)))


def _no_gate(ws: str, patch: Patch) -> None:
    patch.setattr(governance_gate, "get_gate", _raises(RuntimeError(f"no gate in {ws} for {CANARY}")))


def _failed_removal(ws: str, patch: Patch) -> None:
    _alone(ws)
    write(ws, SHARED, blk(SRC))
    _delete_raises(ws, patch, planted(ws))


def _row_store(ws: str, patch: Patch) -> _GovernedStore:
    config = Path(ws, "mind-mem.json")
    section = {"block_store": {"backend": "postgres", "dsn": "postgresql:///unused"}}
    config.write_text(json.dumps({**json.loads(config.read_text(encoding="utf-8")), **section}), encoding="utf-8")
    store = _GovernedStore({SRC: "a row"})
    patch.setattr("mind_mem.storage.get_block_store", lambda *_a, **_k: store)
    patch.setattr(memory_ops, "get_block_store", lambda *_a, **_k: store)
    return store


def _failed_row(ws: str, patch: Patch) -> None:
    patch.setattr(_row_store(ws, patch), "delete_block", _raises(planted(ws)))


def _missing_row(ws: str, patch: Patch) -> None:
    _row_store(ws, patch).rows.clear()


def _partial(ws: str, patch: Patch) -> None:
    _delete_raises(ws, patch, planted(ws))


def _stale(ws: str, patch: Patch) -> None:
    _alone(ws)
    patch.setattr(block_cas, "door_read", lambda *_a: "0" * 32)


def _legacy_file(ws: str, patch: Patch) -> None:
    _alone(ws)
    _delete_raises(ws, patch, CorpusEncodingError(str(Path(ws, "decisions", "LEGACY.md")), "byte 0x97 at position 3"))


def _dropped(ws: str, patch: Patch) -> None:
    _alone(ws)
    _delete_raises(ws, patch, WriteVerificationError(f"still there {CANARY}"))


def _only_elsewhere(ws: str, patch: Patch) -> None:
    write(ws, ROOT, "")
    write(ws, SHARED, blk(SRC))


def _no_file(ws: str, patch: Patch) -> None:
    Path(ws, ROOT).unlink()
    write(ws, TASKS, "")


def _sealed(ws: str, patch: Patch) -> None:
    config = Path(ws, "mind-mem.json")
    config.write_text(
        json.dumps({**json.loads(config.read_text(encoding="utf-8")), "block_store": {"backend": "encrypted"}}), encoding="utf-8"
    )
    patch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "a-passphrase-of-the-table")
    assert encrypt_workspace(ws)["failed"] == 0


def _damaged_sealed_file(ws: str, patch: Patch) -> None:
    _sealed(ws, patch)
    path = Path(ws, ROOT)
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))


def _refused_start(ws: str, patch: Patch) -> None:
    patch.setattr(memory_ops, "get_block_store", _raises(StoreRefused(f"no store at {ws}", cause="salt_damaged", workspace=ws)))


NOT_REMOVED = "; the source was not removed"
UNSEALED = {"error": "encrypted store cannot start", "code": "encrypted_store_refused", "workspace": "ws"}
#: kind -> (what sets it up, the reply without its schema version and its block id).
KINDS: dict[str, tuple[Callable[[str, Patch], Any], dict[str, Any]]] = {
    "refused: the plan": (
        _refused_plan,
        {
            "error": "governance_refused",
            "message": ADVICE,
            "detail": "refusing the erase of 1 block(s): 2 derived blocks exceed the configured ceiling of 1 "
            "(derivation_closure.max_closure); nothing was removed",
            "verified": False,
        },
    ),
    "refused: a corpus that is not read": (
        _unread_corpus,
        {
            "error": "governance_refused",
            "message": ADVICE,
            "detail": "refusing the erase: the workspace root cannot be read (PermissionError, see the server log), "
            "so its closure is unknown",
            "verified": False,
        },
    ),
    "refused: a tombstone that is not written": (
        _refused_write,
        {
            "error": "governance_refused",
            "message": ADVICE,
            "detail": f"refusing the erase: derived block {DER} in the workspace root cannot be tombstoned "
            f"(PermissionError, see the server log){NOT_REMOVED}",
            **HELD,
        },
    ),
    "failed: no store": (_no_store, {"error": "delete_failed", "message": FAILED, "verified": False}),
    "failed: no gate": (_no_gate, {"error": "delete_failed", "message": FAILED, "verified": False}),
    "failed: the removal": (_failed_removal, {"error": "delete_failed", "message": FAILED, **HELD}),
    "failed: the removal of a row": (_failed_row, {"error": "delete_failed", "message": STORE_FAILED}),
    "partial": (
        _partial,
        {
            "error": "erase incomplete: the same call again finishes the erase (repair the cause that detail names first, if it stays)",
            "detail": "PermissionError, see the server log",
            "erase_incomplete": {"source_removed": False, "tombstoned": [DER, TSK], "still_live": [], "verified": True},
        },
    ),
    "stale": (_stale, {"error": "block changed after it was read; nothing was removed, read it again"}),
    "a file that is not UTF-8": (
        _legacy_file,
        {
            "error": "corpus file is not valid UTF-8",
            "code": "corpus_encoding",
            "detail": "byte 0x97 at position 3",
            "file": "decisions/LEGACY.md",
        },
    ),
    "a dropped delete": (
        _dropped,
        {"error": "the store reported a delete, and the block is still in the store: nothing was removed"},
    ),
    "not found: a namespace holds it": (_only_elsewhere, {"error": f"Block {SRC} not found in DECISIONS.md", **HELD}),
    "not found: no file": (_no_file, {"error": f"Source file not found: {ROOT}"}),
    "not found: no row": (_missing_row, {"error": f"Block {SRC} not found in the block store."}),
    "a sealed file that does not open": (_damaged_sealed_file, {**UNSEALED, "cause": "decrypt_failed", "verified": False}),
}


def _reply(ws: str) -> dict[str, Any]:
    text = asyncio.run(server.mcp.call_tool("delete_memory_item", {"block_id": SRC, "rationale": "a row of the table"})).content[0].text
    for hidden in (ws, str(Path(ws).resolve()), CANARY, "Errno", "Permission denied"):
        assert hidden not in text and json.dumps(hidden)[1:-1] not in text, f"the reply holds {hidden!r}: {text}"
    return dict(json.loads(text))


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_the_whole_reply_of_each_kind(ws: str, monkeypatch: Patch, kind: str) -> None:
    change, words = KINDS[kind]
    change(ws, monkeypatch)
    before = files_of(ws)
    assert _reply(ws) == {"_schema_version": "1.0", **words, "block_id": SRC}
    assert (files_of(ws) == before) is (kind != "partial"), "only a partial erase writes a block"


def test_a_store_that_refuses_to_start_answers_with_its_refusal_body_and_nothing_else(ws: str, monkeypatch: Patch) -> None:
    _refused_start(ws, monkeypatch)
    body = _reply(ws)
    assert {key: value for key, value in body.items() if key != "_schema_version"} == {
        **UNSEALED,
        "cause": "salt_damaged",
        "tool": "delete_memory_item",
    }


def test_a_delete_that_finishes_says_deleted(ws: str) -> None:
    write(ws, SHARED, blk(SRC))
    body = _reply(ws)
    assert body == {
        "_schema_version": "1.0",
        "status": "deleted",
        "block_id": SRC,
        "file": "DECISIONS.md",
        "lines_removed": body["lines_removed"],
        "admission": body["admission"],
        **HELD,
    }
    assert body["lines_removed"] > 3 and len(body["admission"]) > 8
