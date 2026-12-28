# Copyright 2026 STARGA, Inc.
"""Which names one credential made: the party behind an API key.

A credential that issues a key holds that key, so the two names are one party
in a two-party approval. The key store records on each key the identity that
created or rotated it, with the issuers of that identity. This module reads
that record for the approval rule of :mod:`mind_mem.approval_identity`.

The staging step writes the issuers of the proposer on the proposal
(:func:`party_record`), and the approval step reads them there
(:func:`same_party_refusal`). So a server of the same workspace that does not
know the key store applies the same rule.

A key that the operator issued in a shell
(``python3 -m mind_mem.api.issue_key``) has no issuer: it is a party of its
own. Without ``MIND_MEM_API_KEY_DB`` no store is read. A store that exists and
can not be read refuses the staging and the approval.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from typing import Any, Optional

from .approval_identity import ADMIN_PRINCIPAL, identity_of, is_reserved_principal
from .private_files import connect_private
from .sqlite_uri import read_only_uri


def recorded_issuers(stored: str | None) -> frozenset[str]:
    """The issuers written on one key; the admin token for a key from before the record."""
    return frozenset({ADMIN_PRINCIPAL} if stored is None else json.loads(stored))


def issuers_of(conn: sqlite3.Connection, name: str) -> frozenset[str]:
    """Every identity behind the keys of *name*, revoked keys included: what such a key proposed is still staged."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(api_keys)")}
    if not columns:
        return frozenset()
    stored = "issuers" if "issuers" in columns else "NULL"
    rows = conn.execute(f"SELECT agent_id, {stored} FROM api_keys").fetchall()  # nosec B608 -- one of two constants
    wanted = identity_of(name)
    return frozenset(issuer for agent_id, value in rows if identity_of(agent_id) == wanted for issuer in recorded_issuers(value))


def _stored_issuers(*names: str) -> list[frozenset[str]]:
    """:func:`issuers_of` for each of *names* in the store of this server; empty sets when it has none."""
    db_path = os.environ.get("MIND_MEM_API_KEY_DB")
    if not db_path or not os.path.exists(db_path):
        return [frozenset() for _ in names]
    with closing(connect_private(db_path)) as conn:
        return [issuers_of(conn, name) for name in names]


def reserved_name_report() -> dict[str, Any]:
    """What ``mm doctor`` says of the key store of this server: the keys in use whose name is reserved.

    Such a key is from before the rule on names, and it signs in as nobody.
    Empty with no store or no such key; the store is only read.
    """
    db_path = os.environ.get("MIND_MEM_API_KEY_DB")
    if not db_path or not os.path.exists(db_path):
        return {}
    try:
        with closing(sqlite3.connect(read_only_uri(db_path), uri=True)) as conn:
            rows = conn.execute("SELECT key_id, agent_id FROM api_keys WHERE revoked = 0 ORDER BY created_at, key_id").fetchall()
    except sqlite3.Error as exc:
        advice = "the file that MIND_MEM_API_KEY_DB names is no readable key store"
        return {"api_key_reserved_names": {"keys": [], "error": type(exc).__name__, "advice": advice}}
    keys = [{"key_id": key_id, "agent_id": agent_id} for key_id, agent_id in rows if is_reserved_principal(agent_id)]
    if not keys:
        return {}
    advice = (
        "no server accepts these keys: a reserved name is the name of a static token. Issue each holder a key with another name "
        "(`python3 -m mind_mem.api.issue_key --agent-id NAME`), then revoke these (`DELETE /v1/admin/api_keys/KEY_ID`)."
    )
    return {"api_key_reserved_names": {"keys": keys, "advice": advice}}


def party_record(principal: str) -> str:
    """The issuers behind *principal* as one line of JSON for its proposal, or ``""`` when there is none.

    :class:`ValueError` when the key store can not be read: the proposal would
    not say whose it is.
    """
    name = identity_of(principal)
    if not name:
        return ""
    try:
        issuers = _stored_issuers(name)[0] - {name}
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise ValueError("the API key store that names the issuer of each key can not be read") from exc
    return json.dumps(sorted(issuers)) if issuers else ""


def _read_party(stored: Any) -> frozenset[str]:
    """The names of a :func:`party_record`; :class:`ValueError` for any other value."""
    if stored is None:
        return frozenset()
    names = json.loads(stored) if isinstance(stored, str) else None
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("no party record")
    return frozenset(identity_of(name) for name in names)


def same_party_refusal(proposer: str, approver: str, proposal_id: Any, recorded: Any = None) -> Optional[str]:
    """The refusal message when one credential stands behind both normalised names, else ``None``.

    *recorded* is the :func:`party_record` on the proposal. The key store of
    this server, when it has one, adds what it knows.
    """
    if not proposer:
        return None
    try:
        behind_proposer, behind_approver = _stored_issuers(proposer, approver)
        shared = ({proposer} | behind_proposer | _read_party(recorded)) & ({approver} | behind_approver)
    except (OSError, sqlite3.Error, ValueError):
        return f"Approval refused: the record that names the issuer of each API key can not be read ({proposal_id or '?'})"
    if not shared:
        return None
    return (
        f"Same-party approval refused: {sorted(shared)[0]} stands behind both {proposer} and {approver} for "
        f"{proposal_id or '?'}; approve it with a credential that the other party did not issue, or with mm review"
    )
