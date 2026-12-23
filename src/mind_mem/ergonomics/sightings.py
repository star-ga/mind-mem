# Copyright 2026 STARGA, Inc.
"""Sighting counts instead of duplicate proposals.

While ``v4.agent_ergonomics`` is on, a ``propose_update`` whose statement
normalizes (lower case, collapsed whitespace — :func:`mind_mem.capture.content_hash`)
to the same content hash as the statement of an existing **active, admitted**
block stages nothing. The re-observation is recorded instead:

* in ``memory/sightings.json`` beside the block — ``seen_count``,
  ``last_seen_at`` and the observing agents;
* in the evidence chain, as a ``VERIFY`` record whose metadata says
  ``verify_kind: sighting`` (an existing action, so a reader of an older
  release verifies the row without knowing the word).

A sighting never changes the block body. A proposal that names
``supersedes`` is a correction, not a re-observation, and is never treated as
a sighting. Feeding the counts into ranking is a separate, measured step.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from ..file_share import read_text, replace_file

SIDECAR = os.path.join("memory", "sightings.json")


def _path(workspace: str) -> str:
    return os.path.join(workspace, SIDECAR)


def load(workspace: str) -> dict[str, dict[str, Any]]:
    """Every recorded sighting, keyed by block id."""
    path = _path(workspace)
    if not os.path.isfile(path):
        return {}
    data = json.loads(read_text(path))  # waits out a replace by another process where the platform refuses the open
    return data if isinstance(data, dict) else {}


def match(workspace: str, statement: str) -> dict[str, Any] | None:
    """The active, admitted block whose statement has *statement*'s content hash, or ``None``."""
    from ..capture import content_hash
    from .corpus import admitted_blocks

    wanted = content_hash(statement)
    for block in admitted_blocks(workspace, surface="sightings"):
        text = block.get("Statement")
        if isinstance(text, str) and text.strip() and content_hash(text) == wanted:
            return block
    return None


def record(workspace: str, block: dict[str, Any], statement: str, agent: str) -> dict[str, Any]:
    """Count one sighting of *block* by *agent*; returns the block's updated sighting row."""
    import fcntl

    from ..capture import content_hash
    from ..evidence_objects import EvidenceAction
    from ..governance_gate import get_gate

    block_id = str(block["_id"])
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    os.makedirs(os.path.dirname(_path(workspace)), exist_ok=True)
    with open(_path(workspace) + ".lock", "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = load(workspace)
        row = rows.get(block_id, {"seen_count": 0, "agents": []})
        row["seen_count"] = int(row.get("seen_count", 0)) + 1
        row["last_seen_at"] = now
        row["agents"] = sorted(set(row.get("agents", [])) | {agent})
        rows[block_id] = row
        get_gate(workspace).evidence.create(
            action=EvidenceAction.VERIFY,
            actor=agent,
            target_block_id=block_id,
            target_file=str(block.get("_source_file", "")),
            payload=statement,
            metadata={"verify_kind": "sighting", "seen_count": row["seen_count"], "content_hash": content_hash(statement)},
        )
        tmp = _path(workspace) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(dict(sorted(rows.items())), handle, indent=2, sort_keys=True)
        replace_file(tmp, _path(workspace))  # the MCP server and the CLI read this table while another one records
    return {"block_id": block_id, **row}


def sight(**arguments: Any) -> str:
    """The sighting leg of ``propose_update``: a JSON answer when it sighted, ``""`` to let the proposal run.

    Wrapped by the served-door hook with the same observability and ACL
    decorator ``propose_update`` carries, under that tool's name, so only a
    caller allowed to propose can record a sighting.
    """
    from ..mcp.infra.workspace import _workspace

    statement = arguments.get("statement")
    if not isinstance(statement, str) or not statement.strip() or arguments.get("supersedes"):
        return ""
    workspace = _workspace()
    block = match(workspace, statement)
    if block is None:
        return ""
    agent = next((str(arguments[k]) for k in ("actor_id", "session_id", "tool_id") if arguments.get(k)), "unattributed")
    row = record(workspace, block, statement, agent)
    body = {"_schema_version": "1.0", "status": "sighted", "written": 0, "staged": 0, **row}
    return json.dumps(body, indent=2)
