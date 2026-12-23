# Copyright 2026 STARGA, Inc.
"""Retry-safe proposals: an optional ``operation_id`` on the proposal doors.

While ``v4.agent_ergonomics`` is on, ``propose_update``, ``propose_slot_update``
and ``propose_edge`` take an optional ``operation_id`` at the served door (the
hook in :mod:`mind_mem.ergonomics.hooks` adds it to their schemas and strips it
before the tool runs):

* the first call with an id runs the tool; an answer that staged a proposal is
  recorded in an append-only ledger under the id, with a digest of the payload;
* an exact replay (same id, same payload) returns the recorded answer and
  stages nothing;
* the same id with a different payload is refused with a conflict error;
* an id whose proposal has since been rejected or rolled back returns that
  outcome instead of the recorded answer.

An answer that staged nothing (a refusal) is not recorded, so a retry after a
fixed payload runs again. The ledger is ``memory/operation_ids.jsonl``, one
JSON object per line, written under an exclusive lock.

The lock never blocks the event loop. Within one process, calls on one ledger
wait their turn on an ``asyncio.Lock``; only the call holding it takes the
file lock that orders processes, and it waits for that lock in a worker
thread. So a call that holds the lock across its tool run (which FastMCP runs
in a worker thread) lets every other call wait without stalling the server.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from .corpus import canonical_bytes, sha256_hex

TOOLS = ("propose_update", "propose_slot_update", "propose_edge")
FIELD = "operation_id"
LEDGER = os.path.join("memory", "operation_ids.jsonl")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_ENDED = frozenset({"rejected", "rolled_back"})
SCHEMA = {"type": "string", "description": "Optional. A retry with the same id and payload returns the first answer and stages nothing."}


#: One in-process lock per (event loop, ledger path).
_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = weakref.WeakKeyDictionary()


class OperationIdError(ValueError):
    """A malformed operation id, or one already bound to another payload."""


def _ledger(workspace: str) -> str:
    return os.path.join(workspace, LEDGER)


def _entries(workspace: str) -> dict[str, dict[str, Any]]:
    path = _ledger(workspace)
    found: dict[str, dict[str, Any]] = {}
    if not os.path.isfile(path):
        return found
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                entry = json.loads(line)
                found.setdefault(str(entry["operation_id"]), entry)
    return found


def _staged_id(tool: str, answer: str) -> str:
    """The proposal id an answer staged, or ``""`` when it staged nothing."""
    try:
        body = json.loads(answer)
    except ValueError:
        return ""
    if not isinstance(body, dict) or body.get("error") or body.get("duplicate") is True:
        return ""
    if tool == "propose_update" and body.get("status") == "proposed":
        return str(body.get("block_id", ""))
    if tool == "propose_update" and body.get("status") == "staged":
        return str(body.get("proposal_id", ""))
    if tool == "propose_edge" and body.get("verified") is True:
        return str(body.get("proposal_id", ""))
    return str(body.get("proposal_id", "")) if tool == "propose_slot_update" else ""


def outcome(workspace: str, tool: str, proposal_id: str) -> str:
    """The proposal's current status, lower-case, or ``""`` when it cannot be found."""
    if tool == "propose_edge":
        from ..knowledge_graph import KnowledgeGraph

        path = os.path.join(workspace, "memory", "knowledge_graph.db")
        if not os.path.isfile(path):
            return ""
        with KnowledgeGraph(path) as graph:  # the reviewed listing reader, not a query of its own
            found = [p for p in graph.list_edge_proposals() if p.proposal_id == proposal_id]
        return str(found[0].status).lower() if found else ""
    from ..apply_engine import find_proposal
    from ..storage.corpus_files import start_reader

    proposal, _source = find_proposal(workspace, proposal_id)
    if proposal:
        return str(proposal.get("Status", "")).strip().lower()
    signals = os.path.join(workspace, "intelligence", "SIGNALS.md")
    if os.path.isfile(signals):
        for block in start_reader(workspace)(signals):  # through the seam: a failed encrypted start refuses
            if block.get("_id") == proposal_id:
                return str(block.get("Status", "")).strip().lower()
    return ""


@asynccontextmanager
async def _ledger_lock(workspace: str) -> AsyncIterator[None]:
    """Hold the ledger: the process-local turn first, then the cross-process file lock."""
    import fcntl

    path = _ledger(workspace) + ".lock"
    lock = _LOCKS.setdefault(asyncio.get_running_loop(), {}).setdefault(path, asyncio.Lock())
    async with lock:
        with open(path, "a", encoding="utf-8") as handle:
            await asyncio.to_thread(fcntl.flock, handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


async def call(
    workspace: str,
    tool: str,
    operation_id: str,
    payload: dict[str, Any],
    run: Callable[[], Awaitable[Any]],
    text_of: Callable[[Any], str],
    answer: Callable[[str], Any],
) -> Any:
    """Run *tool* once per (*operation_id*, *payload*); see the module docstring."""
    if not isinstance(operation_id, str) or not _ID.match(operation_id):
        raise OperationIdError(
            "operation_id must be 1-128 characters of letters, digits, '.', '_', ':' or '-', starting with a letter or digit"
        )
    digest = sha256_hex(canonical_bytes({"tool": tool, "payload": payload}))
    os.makedirs(os.path.dirname(_ledger(workspace)), exist_ok=True)
    async with _ledger_lock(workspace):
        known = _entries(workspace).get(operation_id)
        if known is not None:
            if known["digest"] != digest:
                raise OperationIdError(f"operation_id {operation_id!r} was already used with a different payload")
            status = outcome(workspace, tool, known["proposal_id"])
            if status in _ENDED:
                body = {
                    "_schema_version": "1.0",
                    "operation_id": operation_id,
                    "proposal_id": known["proposal_id"],
                    "status": status,
                    "replay": True,
                }
                return answer(json.dumps(body, indent=2))
            return answer(known["answer"])
        result = await run()
        text = text_of(result)
        staged = _staged_id(tool, text)
        if staged:
            entry = {"operation_id": operation_id, "tool": tool, "digest": digest, "proposal_id": staged, "answer": text}
            with open(_ledger(workspace), "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
        return result
