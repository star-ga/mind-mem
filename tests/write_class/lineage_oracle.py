# Copyright 2026 STARGA, Inc.
"""The history checker of the write-class property suite (ruling 504-W, section 9.3).

Each test record carries a list field ``Lineage``. Every acknowledged write
appends a unique nonce to what it read (compare-and-set), an acknowledged
delete records the lineage it read, and an undo puts back an older list. So a
lost write shows as a nonce that is in no final lineage and in no deleted
lineage.

A history is a list of events (plain dicts, so a failing run can be written
to JSON and read again):

* ``{"kind": "door_write", "id", "nonce", "ack"}``: a door's compare-and-set write.
* ``{"kind": "door_delete", "id", "lineage", "ack"}``: a door's compare-and-set delete.
* ``{"kind": "apply", "snap", "nonces": {id: [nonce, ...]}, "outcome", "kept", "reply"}``:
  ``outcome`` is ``committed``, ``undone`` (a failed apply whose undo ran) or
  ``pending`` (its undo did not run yet); ``kept`` names the records the undo kept.
* ``{"kind": "rollback", "snap", "ok", "kept", "forced"}``: an operator rollback; a ``forced`` one
  follows an apply whose records no door wrote, so it must succeed (F9).
* ``{"kind": "retry", "snap", "ok", "kept", "reply"}``: ``mm apply-undo`` of a pending undo.
* ``{"kind": "same", "id", "ack"}``: a same-content rewrite (a new write all the same; N9).
* ``{"kind": "door_create", "id", "ack"}``: a created record with no lineage (an inbox drop).
* An ``apply`` event may carry ``gaps``: nonces it wrote as text between records.

:func:`check` returns every violation as text; an empty list is a pass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _deleted(history: Sequence[Mapping[str, Any]]) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for ev in history:
        if ev["kind"] == "door_delete" and ev.get("ack"):
            out.setdefault(str(ev["id"]), []).append([str(n) for n in ev.get("lineage") or ()])
    return out


def _seen(bid: str, nonce: str, final: Mapping[str, Sequence[str] | None], deleted: Mapping[str, list[list[str]]]) -> bool:
    if nonce in (final.get(bid) or ()):
        return True
    return any(nonce in lineage for lineage in deleted.get(bid, ()))


def _apply_states(history: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per snapshot: its nonces, its last outcome, and the records named kept by its undo or retry."""
    states: dict[str, dict[str, Any]] = {}
    for ev in history:
        snap = str(ev.get("snap") or "")
        if ev["kind"] == "apply":
            states[snap] = {"nonces": dict(ev["nonces"]), "outcome": ev["outcome"], "kept": set(ev.get("kept") or ())}
        elif ev["kind"] == "retry" and snap in states and ev.get("ok"):
            states[snap]["outcome"] = "undone"
            states[snap]["kept"] |= set(ev.get("kept") or ())
        elif ev["kind"] == "rollback" and snap in states and ev.get("ok"):
            states[snap]["outcome"] = "rolled_back"
    return states


def check(history: Sequence[Mapping[str, Any]], final: Mapping[str, Sequence[str] | None]) -> list[str]:
    """Every violation of oracle parts 1, 2 and 5 in *history* against the *final* lineages (``None``: record absent)."""
    out: list[str] = []
    deleted = _deleted(history)
    for ev in history:  # part 1: no acknowledged door write is lost
        if ev["kind"] == "door_write" and ev.get("ack") and not _seen(str(ev["id"]), str(ev["nonce"]), final, deleted):
            out.append(f"lost write: door nonce {ev['nonce']} of {ev['id']} is in no final or deleted lineage")
    for snap, state in sorted(_apply_states(history).items()):
        for bid, nonces in sorted(state["nonces"].items()):
            for nonce in nonces:
                present = nonce in (final.get(bid) or ())
                if state["outcome"] == "committed" and not _seen(bid, nonce, final, deleted):
                    out.append(f"lost write: committed apply {snap} nonce {nonce} of {bid} is gone")
                elif state["outcome"] == "rolled_back" and present:
                    out.append(f"rollback of {snap} left its nonce {nonce} in {bid}")
                elif state["outcome"] == "undone" and present and bid not in state["kept"]:
                    out.append(f"silent leftover: undone apply {snap} left nonce {nonce} in {bid}, not named kept")
    out += [f"forced rollback of {ev['snap']} was refused: {ev.get('reply')}" for ev in history if ev.get("forced") and not ev["ok"]]
    out += _same_and_creates(history, final)
    for ev in history:  # part 5: each kept record is named in the reply the caller got
        reply = str(ev.get("reply") or "")
        if ev["kind"] in ("apply", "retry") and reply:
            out.extend(f"reply of {ev.get('snap')} does not name kept record {bid}" for bid in ev.get("kept") or () if bid not in reply)
    return out


def check_untouched(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    """Part 3: every record outside the apply is byte-identical at two quiescent points."""
    return [f"untouched record {bid} changed" for bid in sorted(before) if after.get(bid) != before[bid]]


def check_files(before: set[str], after: set[str], created: set[str] = frozenset()) -> list[str]:  # type: ignore[assignment]
    """Part 4: no file outside the apply's own creations was removed."""
    return [f"file removed: {name}" for name in sorted(before - after - set(created))]


def _same_and_creates(history: Sequence[Mapping[str, Any]], final: Mapping[str, Sequence[str] | None]) -> list[str]:
    """A same-content rewrite after a committed apply blocks its rollback (B31); an acknowledged create is never lost."""
    out: list[str] = []
    applied: dict[str, set[str]] = {}
    for ev in history:
        if ev["kind"] == "apply" and ev.get("outcome") == "committed":
            applied[str(ev["snap"])] = set(ev["nonces"])
        elif ev["kind"] == "same" and ev.get("ack"):
            for snap, ids in applied.items():
                if str(ev["id"]) in ids:
                    applied[snap] = ids | {f"same:{ev['id']}"}
        elif ev["kind"] == "rollback" and ev.get("ok"):
            rewritten = sorted(i for i in applied.get(str(ev["snap"]), ()) if i.startswith("same:"))
            out += [f"rollback of {ev['snap']} undid a same-content rewrite of {i[5:]}" for i in rewritten]
        elif ev["kind"] == "door_create" and ev.get("ack") and final.get(str(ev["id"]), ()) is None:
            out.append(f"lost write: door-created record {ev['id']} is gone")
    return out


def check_gaps(history: Sequence[Mapping[str, Any]], text: str) -> list[str]:
    """Gap nonces (text an apply wrote between records): kept after a commit, gone after an undo unless a reply named the file."""
    out: list[str] = []
    for snap, state in sorted(_apply_states(history).items()):
        for nonce in next((ev.get("gaps") or () for ev in history if ev["kind"] == "apply" and ev.get("snap") == snap), ()):
            present, named = nonce in text, any("text after" in str(k) for k in state["kept"])
            if state["outcome"] == "committed" and not present:
                out.append(f"lost write: committed apply {snap} gap text {nonce} is gone")
            elif state["outcome"] in ("rolled_back", "undone") and present and not named:
                out.append(f"silent leftover: {state['outcome']} apply {snap} left gap text {nonce}, no file named")
    return out
