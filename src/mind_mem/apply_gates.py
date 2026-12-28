# Copyright 2026 STARGA, Inc.
"""The checks that can refuse an apply after its proposal is valid: hidden text, source, duplicate, backlog, cooldown, pause,
contradiction, ACL.

:func:`gate_refusal` runs once per apply, inside the apply locks, on the
proposal that was read inside them. Up to 5.0.6 the checks ran before the lock
was taken, so two approvals that started together both passed the pause and the
contradiction check before either had landed. A dry run takes no lock and
changes nothing, so it runs the same checks on what it reads.
The contradiction check, the long one, is prepared before the lock
(:mod:`mind_mem.contradiction_verdict`) and runs again here when a text changed since.

A contradiction check that raises proves nothing: the apply is refused.
"""

from __future__ import annotations

from typing import Any

from . import hidden_text, superseded_source
from .path_redact import public_cause
from .storage.corpus_files import pass_refusal

CONTRADICTIONS = "Blocked: contradictions detected"


def gate_refusal(ws: str, proposal: dict[str, Any], *, dry_run: bool = False, agent_id: str | None = None, store: Any = None) -> str | None:
    """Why *proposal* may not be applied now, or ``None``. Prints each result, as the apply transcript always did.

    *store* is the one that the apply started, so no check starts another one.
    """
    if refusal := hidden_text.refusal(ws, proposal):
        print(f"  FAIL: {refusal}")
        return refusal
    return (
        _source_refusal(ws, proposal, store)
        or _hardening_refusal(ws, proposal, dry_run)
        or _contradiction_refusal(ws, proposal)
        or _acl_refusal(ws, proposal, agent_id)
    )


def _source_refusal(ws: str, proposal: dict[str, Any], store: Any) -> str | None:
    """The block that the proposal changes is still the one that it was made from. Read from *store*, only for an op that needs it."""
    if not any(isinstance(op, dict) and superseded_source.concerns(op) for op in proposal.get("Ops") or []):
        return None
    from .apply_engine import _store_for

    if refusal := superseded_source.refusal(store if store is not None else _store_for(ws), proposal):
        print(f"  FAIL: {refusal}")
    return refusal


def _hardening_refusal(ws: str, proposal: dict[str, Any], dry_run: bool) -> str | None:
    from . import apply_engine as ae

    print("\n--- Hardening Checks ---")
    is_dup, dup_id = ae.check_fingerprint_dedup(ws, proposal)
    if is_dup:
        print(f"  FAIL: Duplicate fingerprint — matches {dup_id}")
        return f"Duplicate proposal (matches {dup_id})"
    print("  Dedup: PASS")

    backlog_count, over_limit = ae.check_backlog_limit(ws, staging=False)
    if over_limit:
        print(f"  FAIL: Backlog limit exceeded ({backlog_count} staged)")
        return f"Backlog limit exceeded ({backlog_count} staged)"
    print(f"  Backlog: PASS ({backlog_count} staged)")

    ok_cool, cool_reason = ae.check_deferred_cooldown(ws, proposal)
    if not ok_cool:
        print(f"  FAIL: {cool_reason}")
        return str(cool_reason)
    print("  Cooldown: PASS")

    ok_touch, touch_reason = ae.check_no_touch_window(ws)
    if ok_touch:
        print("  No-touch window: PASS")
    elif dry_run:
        print(f"  WARN: {touch_reason} (dry-run, continuing)")
    else:
        print(f"  FAIL: {touch_reason}")
        return str(touch_reason)
    return None


def _contradiction_refusal(ws: str, proposal: dict[str, Any]) -> str | None:
    from .contradiction_detector import contradiction_settings
    from .contradiction_verdict import check

    print("\n--- Contradiction Check ---")
    try:
        report = check(ws, proposal)  # the verdict from before the lock, when no byte that it was read from has changed
        # only a written ``false`` switches the block off
        blocking = not report["has_contradictions"] or contradiction_settings(ws).get("block_on_detect", True) is not False
    except Exception as exc:  # no verdict is no permission: refused before any write, and the cause is named
        pass_refusal(exc)  # a store that refuses answers for itself
        cause = public_cause(exc)
        print(f"  FAIL: the contradiction check could not run: {cause}")
        return f"Blocked: the contradiction check could not run ({cause}); check the contradiction settings in mind-mem.json"
    print(f"  {report['summary']}")
    if not report["has_contradictions"]:
        return None
    for conflict in report["conflicts"]:
        if conflict["conflict_type"] == "contradiction":
            print(f"  ⚠️  {conflict['block_id']} (sim={conflict['similarity']:.2f}): {conflict['existing_excerpt'][:100]}...")
    if blocking:
        print("  Contradiction blocking is ENABLED (contradiction.block_on_detect=true)")
        return CONTRADICTIONS
    print("  Contradiction blocking is DISABLED (contradiction.block_on_detect=false), continuing")
    return None


def _acl_refusal(ws: str, proposal: dict[str, Any], agent_id: str | None) -> str | None:
    """The namespace ACL: *agent_id* must be able to write each file that an op names."""
    from .namespaces import NamespaceManager

    if not agent_id:
        return None
    namespaces = NamespaceManager(ws, agent_id=agent_id)
    for op in proposal.get("Ops", []):
        target = op.get("file", "")
        if target and not namespaces.can_write(target):
            print(f"\nACL DENIED: agent '{agent_id}' cannot write to '{target}'")
            return f"ACL denied: agent '{agent_id}' cannot write to '{target}'"
    print(f"  ACL: PASS (agent '{agent_id}' has write access)")
    return None
