# Copyright 2026 STARGA, Inc.
"""Git-portable team sync (``mm sync export`` / ``mm sync import``).

Export writes the admitted active corpus as append-only, content-addressed
chunk files under ``<dir>/chunks/`` (``<sha256>.json``, canonical JSON). A
chunk is created once and never rewritten, so a team shares memory through an
ordinary git repository and every change is a new file. A block that leaves
the admitted active set is not deleted: a lifecycle record (``"retired"``)
travels instead. A block that comes back gets a new chunk with a higher
``generation``.

Import reads a chunk folder and stages every live decision or task the
receiving workspace does not already hold as a ``propose_update`` signal.
Nothing is applied: the receiving workspace reviews each one like any other
proposal. A chunk folder is untrusted input: a chunk whose name is not the
digest of its bytes, that is larger than :data:`MAX_CHUNK_BYTES`, that nests
deeper than :data:`MAX_CHUNK_DEPTH`, that is not UTF-8 JSON, or whose record
is not of the shape below is refused with
:class:`SyncError` before anything is staged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..block_cas import record_fields
from .corpus import admitted_blocks, canonical_bytes, sha256_hex

SURFACE = "team_sync"
DEFAULT_DIR = os.path.join(".mind-mem", "sync")
_KINDS = {"D-": "decision", "T-": "task"}
#: Largest chunk file read; a block record is far smaller.
MAX_CHUNK_BYTES = 1 << 20
#: Deepest nesting of arrays and objects a chunk may hold; a block record nests 3 levels.
#: Checked before the JSON is parsed, so no interpreter's recursion limit decides.
MAX_CHUNK_DEPTH = 32


class SyncError(ValueError):
    """A chunk folder this sync may not read or write."""


def _chunks_dir(sync_dir: str) -> Path:
    return Path(sync_dir) / "chunks"


def _depth(text: str) -> int:
    """The deepest nesting of arrays and objects in the JSON *text*, read without recursion."""
    depth = deepest = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            escaped, in_string = (False, True) if escaped else (char == "\\", char != '"')
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            deepest = max(deepest, depth)
        elif char in "]}":
            depth -= 1
    return deepest


def _record(name: str, data: bytes) -> dict[str, Any]:
    """The chunk record in *data*, or :class:`SyncError` naming what is wrong with it."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SyncError(f"chunk {name} is not UTF-8 JSON") from exc
    if _depth(text) > MAX_CHUNK_DEPTH:
        raise SyncError(f"chunk {name} nests deeper than {MAX_CHUNK_DEPTH} levels")
    try:
        record = json.loads(text)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise SyncError(f"chunk {name} is not UTF-8 JSON") from exc
    if not isinstance(record, dict) or record.get("kind") not in ("block", "lifecycle"):
        raise SyncError(f"chunk {name} is not a block or lifecycle record")
    generation = record.get("generation")
    if not isinstance(record.get("id"), str) or not record["id"]:
        raise SyncError(f"chunk {name} has no block id")
    if type(generation) is not int or generation < 0:
        raise SyncError(f"chunk {name} has no generation that is a whole number")
    if record["kind"] == "block" and not isinstance(record.get("fields"), dict):
        raise SyncError(f"chunk {name} has no fields object")
    if "fields" in record and not isinstance(record["fields"], dict):
        raise SyncError(f"chunk {name} has fields that are not an object")
    fields = record.get("fields") or {}
    tags = fields.get("Tags", "")
    if not isinstance(fields.get("Statement", ""), str):
        raise SyncError(f"chunk {name} has a Statement that is not text")
    if not isinstance(tags, str) and not (isinstance(tags, list) and all(isinstance(tag, str) for tag in tags)):
        raise SyncError(f"chunk {name} has Tags that are not text or a list of text")
    if record["kind"] == "lifecycle" and record.get("event") != "retired":
        raise SyncError(f"chunk {name} names an unknown lifecycle event")
    try:  # a JSON escape can spell a lone surrogate, which no later write can encode
        json.dumps(record, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SyncError(f"chunk {name} holds text that is not valid Unicode") from exc
    return record


def read_chunks(sync_dir: str) -> list[dict[str, Any]]:
    """Every chunk in *sync_dir*, verified against its name and shape. Raises :class:`SyncError`."""
    folder = _chunks_dir(sync_dir)
    if not folder.is_dir():
        return []
    chunks: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            raise SyncError(f"chunk {path.name} is not a regular file")
        try:
            with open(path, "rb") as handle:
                data = handle.read(MAX_CHUNK_BYTES + 1)
        except OSError as exc:
            raise SyncError(f"chunk {path.name} cannot be read: {exc.strerror or type(exc).__name__}") from exc
        if len(data) > MAX_CHUNK_BYTES:
            raise SyncError(f"chunk {path.name} is larger than {MAX_CHUNK_BYTES} bytes")
        if sha256_hex(data) != path.stem:
            raise SyncError(f"chunk {path.name} does not match its content digest")
        chunks.append({**_record(path.name, data), "_chunk": path.stem})
    return chunks


def live_blocks(chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """``{id: newest block chunk}`` for ids whose newest generation is not retired."""
    retired: dict[str, int] = {}
    for chunk in chunks:
        if chunk["kind"] == "lifecycle" and chunk.get("event") == "retired":
            retired[chunk["id"]] = max(retired.get(chunk["id"], -1), int(chunk.get("generation", 0)))
    live: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        if chunk["kind"] != "block":
            continue
        gen = int(chunk.get("generation", 0))
        if gen <= retired.get(chunk["id"], -1):
            continue
        if chunk["id"] not in live or gen > int(live[chunk["id"]].get("generation", 0)):
            live[chunk["id"]] = chunk
    return live


def _write_chunk(folder: Path, record: dict[str, Any]) -> bool:
    data = canonical_bytes(record)
    path = folder / f"{sha256_hex(data)}.json"
    if path.exists():
        return False
    with open(path, "xb") as handle:  # create-only: a chunk is never rewritten
        handle.write(data)
    return True


def export(workspace: str, sync_dir: str) -> dict[str, int]:
    """Write new block chunks and retire records into *sync_dir*. Returns counts."""
    folder = _chunks_dir(sync_dir)
    folder.mkdir(parents=True, exist_ok=True)
    chunks = read_chunks(sync_dir)
    live = live_blocks(chunks)
    retired_gens: dict[str, int] = {}
    for chunk in chunks:
        if chunk["kind"] == "lifecycle":
            retired_gens[chunk["id"]] = max(retired_gens.get(chunk["id"], -1), int(chunk.get("generation", 0)))
    current = {str(b["_id"]): record_fields(b) for b in admitted_blocks(workspace, surface=SURFACE)}
    written = retired = 0
    for block_id, fields in sorted(current.items()):
        known = live.get(block_id)
        if known is not None and known.get("fields") == fields:
            continue
        generation = max(int(known.get("generation", 0)) if known else -1, retired_gens.get(block_id, -1)) + 1
        written += _write_chunk(folder, {"kind": "block", "id": block_id, "generation": generation, "fields": fields})
    for block_id in sorted(set(live) - set(current)):
        gen = int(live[block_id].get("generation", 0))
        retired += _write_chunk(folder, {"kind": "lifecycle", "id": block_id, "event": "retired", "generation": gen})
    return {"written": written, "retired": retired, "live": len(current)}


def _local_ids(workspace: str) -> set[str]:
    from ..storage import iter_blocks

    return {str(b.get("_id", "")) for b in iter_blocks(workspace, active_only=False)}


def import_chunks(workspace: str, sync_dir: str) -> dict[str, Any]:
    """Stage every live decision or task in *sync_dir* that *workspace* lacks. Returns counts and replies."""
    from ..mcp.infra.workspace import use_workspace
    from ..mcp.tools.governance import propose_update

    live = live_blocks(read_chunks(sync_dir))
    have = _local_ids(workspace)
    staged: list[dict[str, Any]] = []
    skipped = 0
    for block_id, chunk in sorted(live.items()):
        kind = _KINDS.get(block_id[:2])
        fields = chunk.get("fields") or {}
        statement = str(fields.get("Statement", "")).strip()
        if block_id in have or kind is None or not statement:
            skipped += 1
            continue
        tags = fields.get("Tags", "")
        tags = ",".join(tags) if isinstance(tags, list) else str(tags)
        rationale = f"team sync: block {block_id} from chunk {chunk['_chunk']} (generation {chunk.get('generation', 0)})"
        with use_workspace(workspace):
            reply = json.loads(propose_update(kind, statement, rationale=rationale, tags=tags, purpose="team sync"))
        staged.append({"id": block_id, "chunk": chunk["_chunk"], "reply": reply})
    done = sum(1 for item in staged if item["reply"].get("status") in ("proposed", "duplicate"))
    return {"staged": done, "refused": len(staged) - done, "skipped": skipped, "proposals": staged}
