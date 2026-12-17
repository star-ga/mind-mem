# Copyright 2026 STARGA, Inc.
"""Namespace scope of a sampled recall (P7390).

A recall served to an agent reads only the files that agent may read. The replay must rank
and compare over the same files, so the scope is recorded with the sample and rebuilt here.
A scope that cannot be rebuilt (invalid agent id, custom namespace roots) returns ``None``
and the replay counts the row as unverified: it is never replayed workspace-wide.
"""

from __future__ import annotations

import os
from typing import Any

from .observability import get_logger

_log = get_logger("recall_replay")


def scope_record(workspace: str, agent_id: str) -> dict[str, Any]:
    """What the sample row stores for an agent scope: the id and its resolved read namespaces."""
    from .namespaces import NamespaceManager

    try:
        manager = NamespaceManager(workspace, agent_id=agent_id)
    except ValueError:
        return {"agent_id": agent_id, "namespaces": [], "scope_bound": False}
    read = manager._agent_policy.get("read", [])  # noqa: SLF001 - same package, no public accessor
    return {"agent_id": agent_id, "namespaces": sorted(str(n) for n in read), "scope_bound": True}


def _scoped_files(workspace: str, agent_id: str) -> list[str]:
    from ._recall_constants import CORPUS_FILES
    from .corpus_registry import discover_corpus_files

    root = [rel for _label, rel in discover_corpus_files(workspace)]
    shared = [os.path.join("shared", rel) for rel in CORPUS_FILES.values()]
    private = [os.path.join("agents", agent_id, rel) for rel in CORPUS_FILES.values()]
    return list(dict.fromkeys([*root, *shared, *private]))


def _declares_custom_namespaces(workspace: str) -> bool:
    from ._recall_core import _get_config
    from .namespace_retrieval import declared_custom_namespaces

    try:
        return bool(declared_custom_namespaces(_get_config(workspace)))
    except ValueError:
        return True


def load_scoped_blocks(workspace: str, agent_id: str) -> list[dict] | None:
    """Raw blocks of the files *agent_id* may read, as the engine's agent scope reads them; None if unbound."""
    from .block_parser import parse_file
    from .namespaces import NamespaceManager

    try:
        manager = NamespaceManager(workspace, agent_id=agent_id)
    except ValueError:
        return None
    if _declares_custom_namespaces(workspace):
        return None
    real_root = os.path.realpath(workspace)
    blocks: list[dict] = []
    seen: set[str] = set()
    for rel in _scoped_files(workspace, agent_id):
        real = os.path.realpath(os.path.join(real_root, rel))
        if not real.startswith(real_root + os.sep) or real in seen or not os.path.isfile(real):
            continue
        if not (manager.can_read(rel) and manager.can_read(os.path.relpath(real, real_root))):
            continue
        seen.add(real)
        try:
            blocks.extend(parse_file(real))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            _log.debug("replay_scope_parse_failed", file=rel, error=str(exc))
    return blocks
