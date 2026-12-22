# Copyright 2026 STARGA, Inc.
"""Shared setup of the erase door tests: a small workspace, the two single-block delete doors, and planted errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mind_mem import http_transport
from mind_mem.block_store import MarkdownBlockStore
from mind_mem.init_workspace import init

SRC, DER, TSK = "D-20260101-001", "D-20260101-002", "T-20260101-003"
LATE = "D-20260101-004"
#: A text shaped like an API key, and the text of a planted error: neither may reach a reply.
CANARY = "sk-live-" + "4f9b7c21d0e84a6f93b5"
#: The ``error`` of an error that no door expects, at each door, and the ``message`` that the MCP door adds.
INTERNAL = {"rest": "internal block store error", "mcp": "delete_failed"}
#: The ``error`` of a refusal of the gate at each door.
REFUSED = {"rest": "delete refused by governance", "mcp": "governance_refused"}
FAILED = "Delete failed on the markdown corpus; read the block again before a retry. The server log holds the cause"
#: The ``message`` of the MCP door for a refusal of the gate.
ADVICE = (
    "Governance refused the delete. Usual cause: mind-mem.json or its binding changed. Review mind-mem.json, then run "
    "`mm bind` (`mm bind --rebind` after an intended change). The server log holds the cause"
)
CLEAR = {"confirm": "yes-i-really-want-to-clear", "rationale": "the operator clears this workspace"}


def blk(block_id: str, extra: str = "", status: str = "active") -> str:
    return f"[{block_id}]\nDate: 2026-01-01\nStatus: {status}\nStatement: s {block_id}\n{extra}\n"


def derived(block_id: str, source: str = SRC) -> str:
    return blk(block_id, f"DerivedFrom: {source}\n")


def write(root: str, rel: str, text: str) -> Path:
    path = Path(root, rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A source with a derived decision and a derived task."""
    root = str(tmp_path / "ws")
    init(root)
    write(root, "decisions/DECISIONS.md", blk(SRC) + derived(DER))
    write(root, "tasks/TASKS.md", derived(TSK))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return root


def status(root: str, block_id: str) -> Any:
    block = MarkdownBlockStore(root).get_by_id(block_id)
    return None if block is None else block.get("Status")


def statuses(root: str, *ids: str) -> list[Any]:
    return [status(root, block_id) for block_id in ids]


def corpus_bytes(root: str) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for d in ("decisions", "tasks", "intelligence") for p in Path(root, d).rglob("*.md")}


def files_of(root: str) -> dict[str, bytes]:
    """Every corpus file, those of the namespaces too, as bytes."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob("*.md") if p.is_file()}


def chain_rows(root: str) -> int:
    path = Path(root, "memory", "evidence_chain.jsonl")
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def mcp(root: str, block_id: str = SRC) -> tuple[int, dict[str, Any]]:
    """The MCP door. The number is 200 for a deletion and 0 for an error: MCP has no status code."""
    from mind_mem.mcp.tools.memory_ops import delete_memory_item

    body = json.loads(delete_memory_item(block_id, "test"))
    return (200 if body.get("status") == "deleted" else 0), body


def rest(root: str, block_id: str = SRC) -> tuple[int, dict[str, Any]]:
    return http_transport._handle_delete_memory(root, block_id, actor="alice")


DOORS = {"mcp": mcp, "rest": rest}


def internal(door: str) -> dict[str, Any]:
    """The words of *door* for an error that it does not expect."""
    return {"error": INTERNAL[door], **({"message": FAILED} if door == "mcp" else {})}


def refuse_write(monkeypatch: pytest.MonkeyPatch, root: str, *ids: str, times: int = 99) -> None:
    """Each tombstone write of *ids* raises an OS error whose text holds a server path and a secret, *times* times."""
    from mind_mem import block_cas

    real, left = block_cas.write_unchanged, [times]

    def write_unchanged(store: Any, block: dict[str, Any], seen: str) -> str:
        if block["_id"] in ids and left[0] > 0:
            left[0] -= 1
            raise planted(root)
        return real(store, block, seen)

    monkeypatch.setattr(block_cas, "write_unchanged", write_unchanged)


def planted(root: str) -> OSError:
    return PermissionError(13, f"Permission denied by policy {CANARY}", str(Path(root, "decisions", "DECISIONS.md")))


def logged(error: BaseException, root: str) -> str:
    """*error* as a log line of a delete door may hold it: no secret, and no folder of the server."""
    from mind_mem.path_redact import redacted_cause

    text = redacted_cause(error, root)
    assert type(error).__name__ in text and CANARY not in text and root not in text
    return text


def assert_no_leak(root: str, body: dict[str, Any]) -> None:
    text = json.dumps(body)
    for leaked in (root, str(Path(root).resolve()), CANARY, "Permission denied", "Errno"):
        assert leaked not in text and json.dumps(leaked)[1:-1] not in text, f"the reply holds {leaked!r}: {text}"
