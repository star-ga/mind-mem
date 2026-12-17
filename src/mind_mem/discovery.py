# Copyright 2026 STARGA, Inc.
"""Discovery document served at ``/.well-known/mind-mem``.

Advertises the server version, REST capabilities, accepted auth schemes and
any public keys the operator chose to publish. It never includes host paths.
"""

import json
import os
from collections.abc import Callable
from typing import Any

from mind_mem import __version__

WELL_KNOWN_PATH = "/.well-known/mind-mem"
MAX_PUBLIC_KEYS = 16
MAX_PUBLIC_KEY_CHARS = 4096
_ENDPOINTS = (
    "/v1/health",
    "/v1/recall",
    "/v1/block/{block_id}",
    "/v1/propose_update",
    "/v1/approve_apply",
    "/v1/rollback_proposal",
    "/v1/scan",
    "/v1/contradictions",
)


def _configured_public_keys(workspace: str) -> list[str]:
    """Operator-published keys from ``mind-mem.json`` ``discovery.public_keys``."""
    try:
        with open(os.path.join(workspace, "mind-mem.json"), encoding="utf-8") as handle:
            raw = json.load(handle).get("discovery", {}).get("public_keys", [])
    except (OSError, ValueError, AttributeError):
        return []
    if not isinstance(raw, list):
        return []
    keys = [key for key in raw if isinstance(key, str) and key and len(key) <= MAX_PUBLIC_KEY_CHARS and not any(c in key for c in "\r\n\0")]
    return keys[:MAX_PUBLIC_KEYS]


def _accepted_auth_schemes() -> list[str]:
    """Bearer always; OIDC only when the server is configured to accept it (as rest.py)."""
    if os.environ.get("OIDC_ISSUER") is not None and os.environ.get("OIDC_AUDIENCE") is not None:
        return ["bearer", "oidc"]
    return ["bearer"]


def build_discovery_document(workspace: str) -> dict[str, Any]:
    return {
        "name": "mind-mem",
        "version": __version__,
        "endpoints": list(_ENDPOINTS),
        "auth": _accepted_auth_schemes(),
        "public_keys": _configured_public_keys(workspace),
    }


def register_discovery_route(application: Any, *, rate_limit: Callable[..., Any], workspace_of: Callable[[], str]) -> None:
    """Mount ``GET /.well-known/mind-mem`` on ``application``.

    Anonymous by design (discovery precedes credentials), so it carries the
    caller's public rate limit (by source address) and never returns host paths.
    """
    from fastapi import Depends
    from fastapi.responses import JSONResponse

    # No postponed annotations here: FastAPI must resolve this local name.

    @application.get(
        WELL_KNOWN_PATH,
        tags=["observability"],
        summary="Capability and public-key discovery document",
        dependencies=[Depends(rate_limit)],
    )
    def well_known_discovery() -> JSONResponse:
        return JSONResponse(build_discovery_document(workspace_of()))
