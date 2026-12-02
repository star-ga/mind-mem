"""``mind-mem://mesh_status``: what the peer configuration and conflict log say, nothing more.

Read-only and built per call from live sources: the ``memory_mesh`` block of
``mind-mem.json`` and the ``v4.federation`` conflict log. No peer is contacted
and no mesh object exists, so ``sync`` is ``not_attached``, ``connected_peers``
is empty and ``sync_lag_seconds`` is null with its reason. Those three keys
stay as they are until a sync surface is attached.

A peer is shown as scheme and host only. Userinfo, port, path and query never
leave this module, and text that does not parse as ``scheme://host`` is shown
as ``invalid`` instead of being echoed, because a mistyped URL may hold a secret.
A namespace-bound caller gets no peer list and no conflict count, as ``get_health``
gives such a caller no counts.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any
from urllib.parse import urlsplit

from mind_mem.observability import get_logger
from mind_mem.read_authz import caller_principal, is_bound
from mind_mem.v4.feature_flags import FeatureDisabledError, is_enabled_for_workspace
from mind_mem.v4.federation import FLAG as FEDERATION_FLAG
from mind_mem.v4.federation import list_conflicts

from .infra.config import _load_config
from .infra.workspace import _workspace

_log = get_logger("mcp_mesh_status")

URI = "mind-mem://mesh_status"
_MAX_PEERS = 100
_MAX_CONFLICTS = 1000
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]{0,15}$")
_NOT_ATTACHED = "not_attached"


def _peer_view(raw: Any) -> dict[str, str]:
    """Scheme and host of one configured peer, or ``invalid``; never the raw text."""
    endpoint = raw.get("endpoint") if isinstance(raw, dict) else raw
    if not isinstance(endpoint, str) or len(endpoint) > 2048:
        return {"endpoint": "invalid"}
    try:
        parts = urlsplit(endpoint.strip())
        host = parts.hostname
    except ValueError:
        return {"endpoint": "invalid"}
    scheme = parts.scheme.lower()
    # An unescaped / ? # inside userinfo ends the netloc early; the credential would then pose as the host.
    if "@" in parts.path + parts.query + parts.fragment:
        return {"endpoint": "invalid"}
    if not host or len(host) > 253 or not _SCHEME.match(scheme):
        return {"endpoint": "invalid"}
    return {"scheme": scheme, "host": host}


def _mesh_block(cfg: dict) -> tuple[bool, list[Any]]:
    block = cfg.get("memory_mesh")
    if not isinstance(block, dict):
        return False, []
    peers = block.get("peers")
    return block.get("enabled") is True, peers if isinstance(peers, list) else []


def _scope_health(ws: str) -> Any:
    """``federation_off`` or the open conflict count of the federation log."""
    if not is_enabled_for_workspace(ws, FEDERATION_FLAG):
        return "federation_off"
    try:
        found = len(list_conflicts(ws, limit=_MAX_CONFLICTS))
    except FeatureDisabledError:
        return "federation_off"
    except sqlite3.Error as exc:
        _log.warning("mesh_status_conflict_log_unreadable", error=str(exc))
        return {"error": "conflict_log_unreadable"}
    return {"open_conflicts": found, "open_conflicts_capped": found >= _MAX_CONFLICTS}


def build_mesh_status(ws: str, *, bound: bool) -> dict[str, Any]:
    """The status document for workspace *ws*; a bound caller gets the withheld form."""
    enabled, peers = _mesh_block(_load_config(ws))
    doc: dict[str, Any] = {"resource": URI, "enabled": enabled}
    if bound:
        doc["peers"] = "withheld_for_scoped_caller"
        doc["scope_health"] = "withheld_for_scoped_caller"
    else:
        doc["peers"] = [_peer_view(p) for p in peers[:_MAX_PEERS]]
        doc["peer_count"] = len(peers)
        doc["scope_health"] = _scope_health(ws)
    doc["sync"] = _NOT_ATTACHED
    doc["connected_peers"] = []
    doc["sync_lag_seconds"] = None
    doc["sync_lag_reason"] = _NOT_ATTACHED
    return doc


def get_mesh_status() -> str:
    """Peer configuration and federation conflict health. Sync state reads ``not_attached``."""
    doc = build_mesh_status(_workspace(), bound=is_bound(caller_principal()))
    return json.dumps(doc, indent=2, sort_keys=True)
