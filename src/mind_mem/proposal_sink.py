"""The one writer of a staged governance proposal.

Every door that stages a proposal for ``approve_apply`` (``propose_update``
corrections, closed-slot proposals, ``lint_autofix`` repairs, scan
proposals, import releases) renders its block and hands it here. The sink
stamps ``ProposedBy`` from the principal the transport bound, or the
unattributed identity when none is bound
(:func:`mind_mem.approval_identity.proposer_stamp`), and drops any
``ProposedBy`` line the rendered text carried, so the stamp is never a
caller claim and no door can stage a proposal without it.

The caller holds the proposal-file lock (it allocated the ``P-`` id under
it). Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

from .approval_identity import PROPOSER_FIELD, proposer_stamp

__all__ = ["stage_proposal_block", "stamped_block"]

_ID_PREFIX = "ProposalId:"


def stamped_block(block_text: str) -> str:
    """*block_text* (one rendered proposal) with the transport-bound ``ProposedBy`` line.

    Raises :class:`ValueError` unless the text holds exactly one
    ``ProposalId:`` line: one call stages one proposal.
    """
    lines = [line for line in block_text.split("\n") if not line.startswith(f"{PROPOSER_FIELD}:")]
    at = [index for index, line in enumerate(lines) if line.startswith(_ID_PREFIX)]
    if len(at) != 1:
        raise ValueError(f"a staged proposal block needs exactly one {_ID_PREFIX} line, found {len(at)}")
    stamp = f"{PROPOSER_FIELD}: {proposer_stamp()[PROPOSER_FIELD]}"
    return "\n".join([*lines[: at[0] + 1], stamp, *lines[at[0] + 1 :]])


def stage_proposal_block(path: str, block_text: str) -> str:
    """Append the stamped *block_text* to the proposal file *path*; return the text written."""
    stamped = stamped_block(block_text)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(stamped)
    return stamped
