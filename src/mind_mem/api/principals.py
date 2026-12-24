# Copyright 2026 STARGA, Inc.
"""Which names a REST credential may carry.

The static tokens, API keys and OIDC tokens share one flat name space, and
the approval rule compares names. So a name that belongs to a static token,
or that stands for "nobody", is given to no key and taken from no token.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mind_mem.approval_identity import is_reserved_principal


def checked_key_name(agent_id: str) -> str:
    """*agent_id* for a new key; :class:`ValueError` when it is reserved or no namespace name."""
    from mind_mem.namespaces import InvalidAgentIdError, _validate_agent_id

    try:
        _validate_agent_id(agent_id)
    except InvalidAgentIdError as exc:
        raise ValueError("agent_id is not a valid agent name") from exc
    if is_reserved_principal(agent_id):
        raise ValueError("agent_id is a reserved name")
    return agent_id


def oidc_principal(claims: Mapping[str, Any]) -> str | None:
    """The principal of a verified OIDC token: its ``sub``, else ``None``.

    ``sub`` is the one claim that the issuer assigns and never gives to
    another account. A token without it identifies nobody.
    """
    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject.strip() or is_reserved_principal(subject):
        return None
    return subject
