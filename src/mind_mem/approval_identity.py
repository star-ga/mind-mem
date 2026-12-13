"""Separation of duties for staged proposals: the approver is not the proposer.

A staged proposal records who proposed it in its ``ActorId`` field (the
provenance ``propose_update`` and the supersede path stamp). Approving a
proposal is the second key of a two-key change; when the same identity
turns both keys, the review never happened. This module names the two
identities and refuses the approval when they are the same.

Identity rules, stated once:

* An identity is compared after ``strip()`` and ``casefold()``: a
  difference in case or padding is not a second person.
* A blank identity and :data:`~mind_mem.audit_context.UNATTRIBUTED`
  (``"anonymous"``) are the same blank identity: the absence of a name.
* A proposal that records no proposer is refused only when the approver
  is that same blank identity. A named approver may approve it.
* A transport call (MCP, REST) approves as the identity the transport
  bound, or as the blank identity when it bound none. A direct in-process
  or CLI call with no bound identity approves as the local OS operator,
  and so does the ``mm review`` operator door (:func:`approving_as`).

Stdlib plus :mod:`mind_mem.audit_context`; no I/O, no write.

Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

import getpass
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

from .audit_context import UNATTRIBUTED, current_agent_id, current_audit_context

__all__ = ["PROPOSER_FIELD", "approval_refusal", "approving_as", "bound_identity", "local_operator", "resolve_approver"]

#: The proposal field that names the proposing identity.
PROPOSER_FIELD = "ActorId"


def _identity(value: Any) -> str:
    """Normalised identity; blank and the unattributed sentinel are both ``""``."""
    text = str(value or "").strip()
    return "" if text == UNATTRIBUTED else text.casefold()


#: The approver an operator door named for the approvals in its scope.
_DOOR_APPROVER: ContextVar[str] = ContextVar("mind_mem_door_approver", default="")


@contextmanager
def approving_as(identity: str) -> Iterator[str]:
    """Name the approver for every approval in the block.

    For an operator door (``mm review``) that knows its human: it sets the
    APPROVER only, never the caller principal, so read scoping is unchanged.
    """
    token = _DOOR_APPROVER.set(str(identity or "").strip())
    try:
        yield _DOOR_APPROVER.get()
    finally:
        _DOOR_APPROVER.reset(token)


def bound_identity() -> str:
    """The approver a door named, else the identity a transport bound, else ``""``."""
    named = _DOOR_APPROVER.get()
    if named:
        return named
    bound = current_agent_id.get()
    if bound and bound != UNATTRIBUTED:
        return bound
    ctx = current_audit_context()
    return (ctx.agent_authenticated or "").strip() if ctx is not None else ""


def local_operator() -> str:
    """The OS account running an in-process call, or ``""`` when it cannot be read."""
    try:
        return getpass.getuser().strip()
    except (OSError, KeyError, ImportError):  # no login name: fail closed to the blank identity
        return ""


def resolve_approver(approver: Optional[str] = None, agent_id: Optional[str] = None) -> str:
    """The identity approving this call.

    Precedence: an explicit *approver*, else the ACL *agent_id*, else the
    identity a transport bound (:func:`bound_identity`), else the local OS
    operator of an in-process or CLI call (:func:`local_operator`). A
    transport (MCP, REST) passes :func:`bound_identity` explicitly, so an
    unidentified remote caller approves as the blank identity, never as
    the server's OS account.
    """
    if approver is not None:
        return str(approver).strip()
    if agent_id:
        return str(agent_id).strip()
    return bound_identity() or local_operator()


def approval_refusal(proposal: Mapping[str, Any], approver: str) -> Optional[str]:
    """The refusal message when *approver* proposed *proposal*, else ``None``.

    Compares the normalised ``ActorId`` of the proposal with the
    normalised *approver*. Equal identities are refused, including the
    case where both are blank: an unnamed proposal approved by an unnamed
    approver has no second key. Pure: reads nothing but its arguments.
    """
    proposer = _identity(proposal.get(PROPOSER_FIELD))
    if proposer != _identity(approver):
        return None
    who = proposer or "the blank (unattributed) identity"
    return f"Self-approval refused: {who} proposed {proposal.get('ProposalId', '?')}; a different identity must approve it"
