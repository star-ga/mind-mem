"""Separation of duties: the approver is not the proposer.

A two-key change has a proposer and an approver. When the same identity
turns both keys, the review never happened. This module names the two
identities and refuses the approval when they are the same.

The proposer identity comes from the TRANSPORT, never from the caller:

* Every staged proposal passes one writer, :mod:`mind_mem.proposal_sink`,
  which stamps :data:`PROPOSER_FIELD` (``ProposedBy``) from the bound
  principal, or the unattributed identity when none is bound
  (:func:`proposer_stamp`). No door can stage a proposal without it.
  ``ActorId`` stays what the caller declared and is never read by the check.
* A caller bound as one principal cannot declare a different
  ``actor_id`` (:func:`declared_actor` refuses it).
* Graph proposals carry the same stamp as ``metadata.proposer``, written
  by the graph store itself (:func:`stamp_graph_proposer`).

Identity rules, stated once:

* An identity is compared after ``strip()`` and ``casefold()``: a
  difference in case or padding is not a second person.
* A blank identity and :data:`~mind_mem.audit_context.UNATTRIBUTED`
  (``"anonymous"``) are the same blank identity: the absence of a name.
* A proposal stamped with the blank identity is refused only when the
  approver is that same blank identity. A named approver may approve it.
* A proposal with NO ``ProposedBy`` field was not staged by the sink (a
  legacy or hand-written proposal): only an operator door approves it
  (:func:`approver_and_door`), never a transport caller.
* A transport call (MCP, REST) approves as the identity the transport
  bound, or as the blank identity when it bound none. A direct in-process
  or CLI call with no bound identity approves as the local OS operator,
  and so does the ``mm review`` operator door (:func:`approving_as`).
* An outcome report is a VERIFIED actor only when its ``actor_id`` is the
  bound principal (:func:`is_verified_actor`); any other declared actor
  counts as the one blank actor.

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

__all__ = [
    "PROPOSER_FIELD",
    "approval_refusal",
    "approver_and_door",
    "approving_as",
    "bound_identity",
    "bound_principal",
    "declared_actor",
    "graph_approval_refusal",
    "identity_of",
    "is_verified_actor",
    "local_operator",
    "proposer_stamp",
    "resolve_approver",
    "self_approval_refusal",
    "stamp_graph_proposer",
]

#: The proposal field the staging code writes the transport-bound proposer to.
PROPOSER_FIELD = "ProposedBy"


def _identity(value: Any) -> str:
    """Normalised identity; blank and the unattributed sentinel are both ``""``."""
    text = str(value or "").strip().casefold()
    return "" if text == UNATTRIBUTED else text


def identity_of(value: Any) -> str:
    """The normalised identity of *value* (strip, casefold; blank and ``anonymous`` give ``""``)."""
    return _identity(value)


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


def bound_principal() -> str:
    """The principal a transport bound to this call, else ``""``. Never a caller claim."""
    bound = current_agent_id.get()
    if bound and bound != UNATTRIBUTED:
        return bound
    ctx = current_audit_context()
    authenticated = (ctx.agent_authenticated or "").strip() if ctx is not None else ""
    return "" if authenticated == UNATTRIBUTED else authenticated  # "anonymous" names nobody


def bound_identity() -> str:
    """The approver a door named, else the identity a transport bound, else ``""``."""
    return _DOOR_APPROVER.get() or bound_principal()


def proposer_stamp() -> dict[str, str]:
    """``{PROPOSER_FIELD: principal}``, or the unattributed identity for an unbound caller.

    Written by :func:`mind_mem.proposal_sink.stamped_block` on every staged
    proposal, so the field is present on every proposal the sink wrote.
    """
    return {PROPOSER_FIELD: bound_principal() or UNATTRIBUTED}


def stamp_graph_proposer(metadata: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """*metadata* with ``proposer`` set from the bound principal; a caller-supplied one is dropped."""
    meta = {key: value for key, value in dict(metadata or {}).items() if key != "proposer"}
    principal = bound_principal()
    return {**meta, "proposer": principal} if principal else meta


def is_verified_actor(actor_id: Any) -> bool:
    """True when *actor_id* is the principal the transport bound (a verified reporter)."""
    principal = _identity(bound_principal())
    return bool(principal) and _identity(actor_id) == principal


def declared_actor(actor_id: Optional[str], *, fill: bool = True) -> str:
    """The actor to record for a write whose caller declared *actor_id*.

    With a bound principal, a declared *actor_id* that names a different
    identity raises :class:`ValueError` before any write, so one principal
    cannot speak as several; a matching or blank one records the principal
    (a blank one only with *fill*: a proposal door keeps a blank ``ActorId``
    blank, its proposer is the :func:`proposer_stamp`). With no bound
    principal: the declared value, kept for audit only; it is unverified
    (:func:`is_verified_actor` is False) and counts as the blank actor.
    """
    declared = str(actor_id or "").strip()
    principal = bound_principal()
    if not principal:
        return declared
    if declared and _identity(declared) != _identity(principal):
        raise ValueError(f"actor_id {declared!r} does not match the authenticated caller; omit it or pass {principal!r}")
    return principal if declared or fill else ""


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


def self_approval_refusal(proposer: Any, approver: Any, proposal_id: Any) -> Optional[str]:
    """The refusal message when *approver* is *proposer*, else ``None``.

    Both identities are normalised (strip, casefold, blank). Equal
    identities are refused, including the case where both are blank: an
    unnamed proposal approved by an unnamed approver has no second key.
    Pure: reads nothing but its arguments.
    """
    who = _identity(proposer)
    if who != _identity(approver):
        return None
    named = who or "the blank (unattributed) identity"
    return f"Self-approval refused: {named} proposed {proposal_id or '?'}; a different identity must approve it"


def approver_and_door(approver: Optional[str] = None, agent_id: Optional[str] = None) -> tuple[str, bool]:
    """``(identity approving, True when this is an operator door)``.

    An operator door is ``mm review`` (:func:`approving_as`) or a direct
    in-process / CLI call with no transport identity. A transport passes an
    explicit *approver* and is never an operator door on its own.
    """
    in_process = approver is None and agent_id is None and not bound_principal()
    return resolve_approver(approver, agent_id), bool(_DOOR_APPROVER.get()) or in_process


def approval_refusal(proposal: Mapping[str, Any], approver: str, *, operator_door: Optional[bool] = None) -> Optional[str]:
    """:func:`self_approval_refusal` for a staged proposal: reads only :data:`PROPOSER_FIELD`.

    A proposal with no :data:`PROPOSER_FIELD` was not staged by the sink;
    it is refused unless *operator_door* (default: an :func:`approving_as`
    block is active).
    """
    if PROPOSER_FIELD not in proposal and not (bool(_DOOR_APPROVER.get()) if operator_door is None else operator_door):
        return (
            f"Unstamped proposal refused: {proposal.get('ProposalId') or '?'} has no {PROPOSER_FIELD} field "
            "(legacy or hand-written); approve it through the operator door (mm review) or the local CLI"
        )
    return self_approval_refusal(proposal.get(PROPOSER_FIELD), approver, proposal.get("ProposalId"))


def graph_approval_refusal(metadata: Any, approver: str, proposal_id: str) -> Optional[str]:
    """:func:`self_approval_refusal` for a graph proposal: reads ``metadata.proposer``.

    The graph store stamps ``proposer`` from the bound principal only
    (:func:`stamp_graph_proposer`); an unbound proposal has none and is the
    blank identity.
    """
    proposer = metadata.get("proposer") if isinstance(metadata, Mapping) else None
    return self_approval_refusal(proposer, approver, proposal_id)
