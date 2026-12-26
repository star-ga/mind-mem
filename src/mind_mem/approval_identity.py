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
* Graph proposals carry the same stamp as ``metadata.proposer``
  (:data:`GRAPH_PROPOSER_KEY`), written by the graph store itself
  (:func:`stamp_graph_proposer`), and relation signals carry
  ``ProposedBy`` from the same sink. Every store writes the key, the
  unattributed identity when unbound, so a missing key means legacy.

Identity rules, stated once:

* An identity is compared after ``strip()`` and ``casefold()``: a
  difference in case or padding is not a second person.
* A blank identity and :data:`~mind_mem.audit_context.UNATTRIBUTED`
  (``"anonymous"``) are the same blank identity: the absence of a name.
* One credential is one identity on every transport: the static tokens are
  :data:`ADMIN_PRINCIPAL` and :data:`USER_PRINCIPAL`, and their older names
  (``admin``, ``user``) are the same identity (:data:`LEGACY_PRINCIPALS`).
* An approval needs a NAMED approver: a blank approver is refused for every
  record, at every door. A blank-stamped proposal takes a named approver.
* A proposal with NO stamp key was not staged by the sink (a legacy or
  hand-written proposal): only an operator door approves it. The operator
  door is a positive grant only (:func:`approving_as`: ``mm review``, the
  apply and graph-backfill CLIs); no caller is inferred to be one.
* Inside a transport tool call (:func:`transport_call`, entered once at the
  MCP tool dispatch that REST and gRPC reach too) the approver is
  :func:`bound_identity`, whatever the caller passed, and never the OS
  operator. Outside one, a library call with no approver approves as the
  bound identity, else the local OS operator.
* A rollback asks the same question of its caller, with the same function:
  who may not approve a proposal may not roll it back. The automatic undo of
  an apply that failed or died has no caller and asks nothing.
* A stamp never holds a line separator or a control character
  (:func:`checked_stamp`); an approver or a stored stamp that holds one is
  refused at every door.
* The stamp is fixed at staging: a record whose stamp field holds a second
  value is refused at every door, the operator door included.
* An approval that re-reads its proposal under a lock checks the stamp
  again on the fresh copy (:func:`stamp_recheck_refusal`): a stamp that
  changed between the two reads is refused.
* Each store-level approve function refuses by itself
  (:func:`require_approval`), with the approver as an argument.
* An outcome report is a VERIFIED actor only when its ``actor_id`` is the
  bound principal (:func:`is_verified_actor`); any other declared actor
  counts as the one blank actor.

* An API key is one party with the credential that created or rotated it, and
  with every other key of that credential: none of them approves what another
  proposed. A key the operator issued in a shell is a party of its own.
* The credentials behind the key of a proposer are written beside its stamp
  (:data:`PARTY_FIELD`, ``metadata.proposer_party`` on a graph proposal), so
  the rule holds on a server that does not read the key store.

Stdlib plus :mod:`mind_mem.audit_context` and :mod:`mind_mem.key_lineage`,
which reads the API key store only when ``MIND_MEM_API_KEY_DB`` names one.

Copyright (c) STARGA, Inc.
"""

from __future__ import annotations

import getpass
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

from .audit_context import UNATTRIBUTED, current_agent_id, current_audit_context

__all__ = [
    "ADMIN_PRINCIPAL",
    "GRAPH_PARTY_KEY",
    "GRAPH_PROPOSER_KEY",
    "LEGACY_PRINCIPALS",
    "USER_PRINCIPAL",
    "acl_entry_name",
    "PARTY_FIELD",
    "PROPOSER_FIELD",
    "RollbackRefused",
    "approval_refusal",
    "approving_as",
    "bound_identity",
    "bound_principal",
    "checked_stamp",
    "declared_actor",
    "graph_approval_refusal",
    "identity_of",
    "is_reserved_principal",
    "is_verified_actor",
    "local_operator",
    "in_transport",
    "proposer_stamp",
    "require_approval",
    "resolve_approver",
    "rollback_text",
    "self_approval_refusal",
    "stamp_recheck_refusal",
    "stamp_graph_proposer",
    "stamp_record",
    "transport_call",
]

#: The proposal field the staging code writes the transport-bound proposer to.
PROPOSER_FIELD = "ProposedBy"
#: The ``metadata`` key the graph store writes the transport-bound proposer to.
GRAPH_PROPOSER_KEY = "proposer"
#: Beside each stamp field, only when the proposer holds an API key: the credentials behind that key.
PARTY_FIELD = "ProposerParty"
GRAPH_PARTY_KEY = "proposer_party"
_PARTY_OF: Mapping[str, str] = {PROPOSER_FIELD: PARTY_FIELD, GRAPH_PROPOSER_KEY: GRAPH_PARTY_KEY}
#: The principal of ``MIND_MEM_ADMIN_TOKEN`` on every transport.
ADMIN_PRINCIPAL = "mind-mem-admin"
#: The principal of ``MIND_MEM_TOKEN`` on every transport.
USER_PRINCIPAL = "mind-mem-user"
#: The older name of each static-token principal; it names the same identity.
LEGACY_PRINCIPALS: Mapping[str, str] = {"admin": ADMIN_PRINCIPAL, "user": USER_PRINCIPAL}


#: Names that no API key and no OIDC subject may carry: the static tokens, their older names, and the names of nobody.
_RESERVED = frozenset({ADMIN_PRINCIPAL, USER_PRINCIPAL, *LEGACY_PRINCIPALS, UNATTRIBUTED, "oidc-user"})


def is_reserved_principal(name: Any) -> bool:
    """True when *name* is, in any case or padding, a name that a credential of another kind or nobody holds."""
    return str(name or "").strip().casefold() in _RESERVED


def _identity(value: Any) -> str:
    """Normalised identity; blank and the unattributed sentinel are both ``""``, a legacy name is its principal."""
    text = str(value or "").strip().casefold()
    text = LEGACY_PRINCIPALS.get(text, text)
    return "" if text == UNATTRIBUTED else text


def acl_entry_name(agent_id: str, entries: Mapping[str, Any]) -> Optional[str]:
    """The *entries* key *agent_id* matches exactly: its own name, else the legacy name of a static-token principal."""
    if agent_id in entries:
        return agent_id
    legacy = next((old for old, new in LEGACY_PRINCIPALS.items() if new == agent_id), None)
    return legacy if legacy in entries else None


def identity_of(value: Any) -> str:
    """The normalised identity of *value* (strip, casefold; blank and ``anonymous`` give ``""``)."""
    return _identity(value)


#: The approver an operator door named for the approvals in its scope.
_DOOR_APPROVER: ContextVar[str] = ContextVar("mind_mem_door_approver", default="")
#: True inside one transport tool call (set once, at the MCP tool dispatch).
_IN_TRANSPORT: ContextVar[bool] = ContextVar("mind_mem_in_transport", default=False)


@contextmanager
def transport_call() -> Iterator[None]:
    """Mark the block as one transport tool call: the approver is :func:`bound_identity` only."""
    token = _IN_TRANSPORT.set(True)
    try:
        yield
    finally:
        _IN_TRANSPORT.reset(token)


def in_transport() -> bool:
    """True inside :func:`transport_call`."""
    return _IN_TRANSPORT.get()


@contextmanager
def approving_as(identity: str) -> Iterator[str]:
    """Name the approver for every approval in the block.

    For an operator door (``mm review``) that knows its human: it sets the
    APPROVER only, never the caller principal, so read scoping is unchanged.
    A blank identity (``""``, ``anonymous``) names nobody: it opens no door.
    """
    token = _DOOR_APPROVER.set(str(identity or "").strip() if _identity(identity) else "")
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


def _holds_refused(value: Any) -> bool:
    """True when *value* holds a line separator a reader honours or any other control character.

    Category ``Cc`` covers CR, LF, VT, FF, FS, GS, RS, NEL (U+0085), tab and
    the rest; ``Zl`` and ``Zp`` are LS (U+2028) and PS (U+2029).
    """
    return any(unicodedata.category(char) in ("Cc", "Zl", "Zp") for char in str(value or ""))


def checked_stamp(value: Any) -> str:
    """*value* as a stamp; :class:`ValueError` when it holds a line separator or a control character.

    A reader that splits the stored record on such a character sees a
    shorter stamp than the one written, and a second identity: no stamp
    writer stores one.
    """
    if _holds_refused(value):
        raise ValueError("a proposer stamp must not hold a line separator or a control character")
    return str(value)


def proposer_stamp() -> dict[str, str]:
    """``{PROPOSER_FIELD: principal}``, or the unattributed identity for an unbound caller.

    A principal with an API key that another credential issued has
    :data:`PARTY_FIELD` too (:func:`mind_mem.key_lineage.party_record`).

    Written by :func:`mind_mem.proposal_sink.stamped_block` on every staged
    proposal, so the field is present on every proposal the sink wrote. A
    principal that holds a line separator or a control character raises
    :class:`ValueError` (:func:`checked_stamp`), so nothing is staged; a key
    store that can not be read does the same.
    """
    from .key_lineage import party_record  # late: that module compares names with identity_of

    principal = checked_stamp(bound_principal() or UNATTRIBUTED)
    party = party_record(principal)
    return {PROPOSER_FIELD: principal, **({PARTY_FIELD: party} if party else {})}


def stamp_graph_proposer(metadata: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """*metadata* with :func:`proposer_stamp` under the graph keys; caller-supplied ones are dropped."""
    kept = {key: value for key, value in dict(metadata or {}).items() if key not in (GRAPH_PROPOSER_KEY, GRAPH_PARTY_KEY)}
    stamp = proposer_stamp()
    party = {GRAPH_PARTY_KEY: stamp[PARTY_FIELD]} if PARTY_FIELD in stamp else {}
    return {**kept, GRAPH_PROPOSER_KEY: stamp[PROPOSER_FIELD], **party}


def stamp_record(stamp: Optional[str], party: Optional[str] = None) -> dict[str, Any]:
    """The approval record of a store that keeps the stamp in columns: ``{}`` (legacy) when *stamp* is ``None``."""
    return {} if stamp is None else {PROPOSER_FIELD: stamp, **({PARTY_FIELD: party} if party else {})}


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

    Inside a transport tool call (:func:`in_transport`): :func:`bound_identity`
    only, so an unidentified remote caller approves as the blank identity,
    never as the server's OS account or a name it passed. Elsewhere: an
    explicit *approver* (a blank one is the blank identity, which
    :func:`approval_refusal` refuses), else a non-blank ACL *agent_id*, else
    :func:`bound_identity`, else the local OS operator (:func:`local_operator`).
    A blank *agent_id* names nobody, so it never replaces the bound identity.
    """
    if in_transport():
        return bound_identity()
    if approver is not None:
        return str(approver).strip()
    if str(agent_id or "").strip():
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


def approval_refusal(record: Mapping[str, Any], approver: str, proposal_id: Any = None, *, field: str = PROPOSER_FIELD) -> Optional[str]:
    """The one approval rule of every staging store: :func:`self_approval_refusal` on the stamp *field*.

    *record* is a staged proposal (``ProposedBy``), a relation signal
    (``ProposedBy``) or graph proposal metadata (:data:`GRAPH_PROPOSER_KEY`).
    A record with no *field* was not staged by a stamping writer; it is
    refused unless an operator door (:func:`approving_as`) is active. A
    record whose *field* was replaced (a second value after the stage-time
    stamp) is refused at every door. A blank approver is refused for every
    record: it has no name, so it cannot show that it is not the proposer.
    Outside of an operator door, two names behind one credential are one party
    (:func:`mind_mem.key_lineage.same_party_refusal`), by the party on the
    record and by the key store of this server when it has one.
    """
    record = record if isinstance(record, Mapping) else {}
    pid = proposal_id or record.get("ProposalId")
    party_field = _PARTY_OF[field]
    if any(str(line).startswith((f"{field}:", f"{party_field}:")) for line in record.get("_unparsed", ())):
        # The stamp is written once, at stage time; a second or changed value came later.
        return f"Restamped proposal refused: {pid or '?'} holds more than one {field} value; the stamp is fixed at staging"
    if _holds_refused(approver) or _holds_refused(record.get(field)):
        return f"Approval refused: the approver or the {field} of {pid or '?'} holds a line separator or a control character"
    if field not in record and not _DOOR_APPROVER.get():
        return (
            f"Unstamped proposal refused: {pid or '?'} has no {field} field "
            "(legacy or hand-written); approve it through the operator door (mm review) or the local CLI"
        )
    if refusal := self_approval_refusal(record.get(field), approver, pid):
        return refusal
    if not _identity(approver):
        return (
            f"Unnamed approver refused: {pid or '?'} needs a named approver; approve it through "
            "the operator door (mm review) or a transport that authenticates the caller"
        )
    if not _DOOR_APPROVER.get():
        from .key_lineage import same_party_refusal  # late: that module compares names with identity_of

        return same_party_refusal(_identity(record.get(field)), _identity(approver), pid, record.get(party_field))
    return None


class RollbackRefused(str):
    """The text of a rollback that its caller may not do; ``key`` is the stable name of the refusal in a reply."""

    key = "rollback_refused"


def rollback_text(refusal: str, receipt: str) -> RollbackRefused:
    """The words of a rollback refused by :func:`approval_refusal`: who may not approve a proposal may not roll it back."""
    return RollbackRefused(
        f"who may not approve a proposal may not roll it back: {refusal}. The operator rolls back in the workspace folder with"
        f" `python3 -m mind_mem.apply_engine --rollback {receipt}`"
    )


def stamp_recheck_refusal(first: Mapping[str, Any], fresh: Mapping[str, Any], approver: str, proposal_id: Any = None) -> Optional[str]:
    """:func:`approval_refusal` on *fresh* (the copy re-read under a lock), or a refusal when its stamp differs from *first*."""
    if any((key in first, first.get(key)) != (key in fresh, fresh.get(key)) for key in (PROPOSER_FIELD, PARTY_FIELD)):
        return f"Restamped proposal refused: the {PROPOSER_FIELD} of {proposal_id or '?'} changed after the approval check"
    return approval_refusal(fresh, approver, proposal_id)


def graph_approval_refusal(metadata: Any, approver: str, proposal_id: str) -> Optional[str]:
    """:func:`approval_refusal` for a graph proposal: reads ``metadata`` :data:`GRAPH_PROPOSER_KEY`."""
    return approval_refusal(metadata, approver, proposal_id, field=GRAPH_PROPOSER_KEY)


def require_approval(record: Any, approver: Optional[str], proposal_id: str, *, field: str = PROPOSER_FIELD) -> None:
    """Raise :class:`PermissionError` when :func:`approval_refusal` refuses *approver* (resolved by :func:`resolve_approver`)."""
    if refusal := approval_refusal(record, resolve_approver(approver), proposal_id, field=field):
        raise PermissionError(refusal)
