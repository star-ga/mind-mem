# Copyright 2026 STARGA, Inc.
"""Which names one credential made: the party behind an API key.

A credential that issues a key holds that key, so the two names are one party
in a two-party approval. The key store records on each key the identity that
created or rotated it, with the issuers of that identity. This module reads
that record for the approval rule of :mod:`mind_mem.approval_identity`.

A key that the operator issued in a shell
(``python3 -m mind_mem.api.issue_key``) has no issuer: it is a party of its
own. Without ``MIND_MEM_API_KEY_DB`` nothing is read. A store that exists and
can not be read refuses the approval.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from typing import Any, Optional

from .approval_identity import ADMIN_PRINCIPAL, identity_of
from .private_files import connect_private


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


def same_party_refusal(proposer: str, approver: str, proposal_id: Any) -> Optional[str]:
    """The refusal message when one credential stands behind both normalised names, else ``None``."""
    db_path = os.environ.get("MIND_MEM_API_KEY_DB")
    if not db_path or not proposer or not os.path.exists(db_path):
        return None
    try:
        with closing(connect_private(db_path)) as conn:
            shared = ({proposer} | issuers_of(conn, proposer)) & ({approver} | issuers_of(conn, approver))
    except (OSError, sqlite3.Error, ValueError):
        return f"Approval refused: the API key store that names the issuer of each key can not be read ({proposal_id or '?'})"
    if not shared:
        return None
    return (
        f"Same-party approval refused: {sorted(shared)[0]} stands behind both {proposer} and {approver} for "
        f"{proposal_id or '?'}; approve it with a credential that the other party did not issue, or with mm review"
    )
