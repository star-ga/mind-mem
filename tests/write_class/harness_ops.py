# Copyright 2026 STARGA, Inc.
"""The apply ops and the extra doors of the property suite (approval note N9, ruling 504-W section 9.3).

Apply ops: ``append_list_item`` (a nonce in ``Lineage``), ``update_field``
(the nonce is the new ``Rationale``), ``set_status`` (the nonce is its
``History`` item), ``append_block`` and ``supersede_decision`` (a new record
whose ``Lineage`` holds the nonce) and, on a plain Markdown store,
``insert_after_block`` (the nonce is text between records: a gap nonce).

Doors beyond compare-and-set write, same-content rewrite and delete:
``create`` (a new record with the door's nonce), ``reextract`` (the MCP
pipeline re-stamp, a compare-and-set write with no nonce) and ``inbox`` (an
inbox drop: a created record the history checker expects at the end).
"""

from __future__ import annotations

import os
import random
from typing import Any

FILE = "decisions/DECISIONS.md"
APPLY_OPS = ("append_list_item", "append_list_item", "update_field", "set_status")
APPLY_OPS += ("append_block", "supersede_decision", "insert_after_block")


def _patch(bid: str, nonce: str) -> str:
    lines = [f"[{bid}]", f"Statement: Record {bid} made by an apply of the property suite.", "Date: 2026-12-05", "Status: active"]
    return "\n".join(lines + ["Type: decision", "Scope: global", "Rationale: made by an apply", "Lineage:", f"- {nonce}"])


def build_ops(
    rng: random.Random, seed: int, records: tuple[str, ...], plain: bool, crash: bool
) -> tuple[list[dict[str, str]], dict[str, list[str]], list[str]]:
    """The ops of one proposal, the apply's nonces by record (new records included), and its gap nonces."""
    ops: list[dict[str, str]] = []
    nonces: dict[str, list[str]] = {}
    gaps: list[str] = []
    fields: set[str] = set()
    supersede = False
    for i in range(rng.randint(2 if crash else 1, 4)):
        nonce, bid = f"a{seed}x{i}", rng.choice(records[:3])
        kind = rng.choice(("append_list_item", "update_field") if crash else APPLY_OPS)
        if (kind == "update_field" and bid in fields) or (kind == "supersede_decision" and supersede):
            kind = "append_list_item"
        if kind == "insert_after_block" and not plain:
            kind = "set_status"
        op = {"op": kind, "file": FILE, "target": bid}
        if kind == "append_list_item":
            op.update(list="Lineage", item=nonce)
        elif kind == "update_field":
            fields.add(bid)
            op.update(field="Rationale", value=nonce)
        elif kind == "set_status":
            op.update(status="active", history=nonce)
        elif kind in ("append_block", "supersede_decision"):
            bid = f"D-20261206-{(seed * 10 + i) % 900 + 100:03d}"
            supersede |= kind == "supersede_decision"
            op = {"op": kind, "file": FILE, "patch": _patch(bid, nonce)}
            op.update(target=rng.choice(records[:3])) if kind == "supersede_decision" else op.pop("target", None)
        else:
            op.update(patch=f"NOTE {nonce} written by an apply between records")
            gaps.append(nonce)
            ops.append(op)
            continue
        nonces.setdefault(bid, []).append(nonce)
        ops.append(op)
    return ops, nonces, gaps


def render_ops(ops: list[dict[str, str]]) -> list[str]:
    """The ``Ops:`` lines of a staged proposal (a multi-line patch as ``patch: |`` with indented lines)."""
    lines: list[str] = []
    for op in ops:
        lines.append(f"- op: {op['op']}")
        for key, value in op.items():
            if key == "op":
                continue
            if "\n" in value:
                lines += [f"  {key}: |"] + [f"    {line}" for line in value.split("\n")]
            else:
                lines.append(f"  {key}: {value}")
    return lines


def extra_door(store: Any, ws: str, action: str, bid: str, nonce: str) -> dict[str, Any]:
    """The ``create``, ``reextract`` and ``inbox`` doors (each acknowledged write is one history event)."""
    from mind_mem.governance_gate import get_gate

    if action == "create":
        from mind_mem.block_create import create_block

        new = f"D-20261207-{int(nonce.rsplit('x', 1)[-1]) % 900 + 100:03d}"  # nonce d<seed>x<n>: n is unique per run
        block = {"_id": new, "Statement": f"Made by door {nonce}.", "Date": "2026-12-05", "Status": "active", "Type": "decision"}
        with get_gate(ws).admit_proposal(proposal_id=f"DOOR-{nonce}", content="[]", actor="door"):
            create_block(store, {**block, "Scope": "global", "Lineage": [nonce]})
        return {"kind": "door_write", "id": new, "nonce": nonce, "ack": True}
    if action == "reextract":
        from mind_mem import pipeline_hash

        pipeline_hash.pipeline_dirty_blocks = lambda _ws: [bid]
        result = pipeline_hash.reextract_dirty_blocks(ws)
        return {"kind": "reextract", "id": bid, "ack": bid in (result.get("ids") or ()), "refused": result.get("refused")}
    from mind_mem import inbox

    drop = os.path.join(ws, f"drop-{nonce}.txt")
    with open(drop, "w", encoding="utf-8") as handle:
        handle.write(f"inbox drop {nonce} of the property suite\n")
    return {"kind": "door_create", "id": str(inbox.ingest_text_file(ws, drop)), "ack": True}
