"""Render a staged closed-slot proposal (``closed_slots.stage_slot_update``).

Split out of :mod:`mind_mem.closed_slots` to keep that module in its
size budget. Pure: formats a dict, writes nothing.

Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

from typing import Any, Mapping

from .approval_identity import PROPOSER_FIELD

__all__ = ["render_slot_proposal"]

#: Optional fields, in emission order: the declared provenance, then the proposer stamp.
_PROPOSAL_FIELDS = ("ActorId", "ActorRole", "SessionId", "ToolId", "Purpose", PROPOSER_FIELD)


def render_slot_proposal(proposal: Mapping[str, Any]) -> str:
    """The staged closed-slot proposal as the line-based block the parser reads back.

    Provenance fields, then the transport-bound ``ProposedBy`` stamp,
    are emitted only when present.
    """
    ops_lines: list[str] = []
    for op in proposal["Ops"]:
        ops_lines.extend([f"- op: {op['op']}", f"  file: {op['file']}"])
        if "target" in op:
            ops_lines.append(f"  target: {op['target']}")
        ops_lines.append("  patch: |")
        ops_lines.extend(f"    {line}" for line in str(op["patch"]).splitlines())
    evidence = "\n".join(f"- {line}" for line in proposal["Evidence"])
    touched = "\n".join(f"- {line}" for line in proposal["FilesTouched"])
    sources = "\n".join(f"- {line}" for line in proposal["Sources"])
    return (
        f"\n[{proposal['ProposalId']}]\n"
        f"ProposalId: {proposal['ProposalId']}\nType: {proposal['Type']}\n"
        f"TargetBlock: {proposal['TargetBlock']}\nRisk: {proposal['Risk']}\n"
        f"Evidence:\n{evidence}\nRollback: {proposal['Rollback']}\nOps:\n"
        + "\n".join(ops_lines)
        + f"\nFingerprint: {proposal['Fingerprint']}\nStatus: {proposal['Status']}\n"
        f"SlotNamespace: {proposal['SlotNamespace']}\nSlotName: {proposal['SlotName']}\n"
        f"SlotSetVersion: {proposal['SlotSetVersion']}\n"
        + "".join(f"{field}: {proposal[field]}\n" for field in _PROPOSAL_FIELDS if proposal.get(field))
        + f"FilesTouched:\n{touched}\nSources:\n{sources}\n"
    )
