"""Provenance claims a REST proposal carries in request headers.

``ActorId`` comes from the authenticated identity and ``Purpose`` from the
``X-MindMem-Purpose`` header. The other three Group E fields ride in their own
headers, so ``POST /v1/propose_update`` can meet a policy that requires all
five. Each is a claim, exactly as on the MCP door. An absent header stays
empty, so a request without them writes the block it wrote before.
"""

from __future__ import annotations

from collections.abc import Mapping

#: Header name for each claimed field, keyed as ``propose_update`` takes it.
CLAIM_HEADERS: dict[str, str] = {
    "actor_role": "X-MindMem-Actor-Role",
    "session_id": "X-MindMem-Session-Id",
    "tool_id": "X-MindMem-Tool-Id",
}


def header_claims(headers: Mapping[str, str]) -> dict[str, str]:
    """The three claimed fields from ``headers``; empty when absent.

    Values pass through unchanged: ``propose_update`` applies the same length
    and character checks it applies to the MCP door, so one rule refuses both.
    """
    return {key: headers.get(name) or "" for key, name in CLAIM_HEADERS.items()}
