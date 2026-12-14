# Copyright 2026 STARGA, Inc.
"""Shared fixture and reach helpers for the unbound stdio reach tests.

The workspace is the registry-sweep workspace of
``tests/test_read_surface_acl_tools.py`` (declared ACL agents ``eve``,
``alice`` and ``ops``; canaries in the root corpus, ``shared``,
``agents/bob`` and ``agents/alice``) plus one declared custom namespace,
``lab``, with its own canary. Knowledge-graph entities are seeded for
every class, so an entity probe can reach each class.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

from test_read_surface_acl_tools import _blk, _w

CUSTOM_NS = "lab"

#: Namespace class -> strings that only content of that class carries.
CLASS_MARKERS: dict[str, tuple[str, ...]] = {
    "root": ("zqROOT", "D-ROOT", "T-ROOT", "C-ROOT", "DRIFT-ROOT", "rootent", "secretcomp"),
    "shared": ("zqSHARED", "D-SHARED", "T-SHARED", "FACT-SH", "sharedent", "sharedcomp"),
    "agents": ("zqBOB", "D-BOB", "T-BOB", "zqALICE", "D-ALICE", "T-ALICE", "bobent", "bobcomp"),
    "custom": ("zqLAB", "D-LAB", "labent", "labcomp"),
}

#: Environment a server under test may inherit: the workspace and its config.
#: Every other ``MIND_MEM_*`` or ``OIDC_*`` variable (token, scope, ACL switch,
#: key store, issuer, store DSN) and ``DATABASE_URL`` is removed.
KEPT_ENV = frozenset({"MIND_MEM_WORKSPACE", "MIND_MEM_CONFIG"})

#: Classes that a caller bound to ``eve`` (``shared`` only) must never receive.
OTHER_THAN_EVE = tuple(c for name, cs in CLASS_MARKERS.items() if name != "shared" for c in cs)


def add_custom_namespace(root: Path) -> None:
    """Declare ``lab`` as a searchable custom namespace and seed its canary."""
    _w(root, f"{CUSTOM_NS}/decisions/DECISIONS.md", _blk("D-LAB-ACT", "zqLABACTIVEcanary"))
    cfg_path = root / "mind-mem.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    recall_cfg = cfg.setdefault("recall", {})
    recall_cfg.setdefault("namespace_properties", {})[CUSTOM_NS] = {"reachability": "searchable", "floor": "none"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    _seed_class_entities(root)
    from mind_mem import sqlite_index

    sqlite_index.build_index(str(root))


def _seed_class_entities(root: Path) -> None:
    from mind_mem.governance_gate import get_gate
    from mind_mem.knowledge_graph import KnowledgeGraph
    from mind_mem.mcp.tools._helpers import _kg_path

    kg = KnowledgeGraph(_kg_path(str(root)))
    try:
        with get_gate(str(root)).admit_proposal(proposal_id="SEED-KG-CLASSES", content="[]", actor="seed"):
            kg.add_edge("bobent", "related_to", "bobcomp", source_block_id="D-BOB-ACT")
            kg.add_edge("labent", "related_to", "labcomp", source_block_id="D-LAB-ACT")
    finally:
        kg.close()


def is_auth_env(name: str) -> bool:
    """True for a variable that could carry identity, scope or a store into a server under test."""
    return name not in KEPT_ENV and (name.startswith(("MIND_MEM_", "OIDC_")) or name == "DATABASE_URL")


def server_env(src: Path) -> dict[str, str]:
    """The current environment without :func:`is_auth_env` variables, with *src* on the path."""
    env = {k: v for k, v in os.environ.items() if not is_auth_env(k)}
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(src), env.get("PYTHONPATH", "")) if p)
    return env


def classes_in(body: str) -> frozenset[str]:
    """The namespace classes whose marker strings appear in *body*."""
    return frozenset(name for name, markers in CLASS_MARKERS.items() if any(m in body for m in markers))


def reach_table(responses: Mapping[str, list[str]]) -> dict[str, frozenset[str]]:
    """``{tool: classes reached}`` for every tool that reaches at least one class."""
    table: dict[str, frozenset[str]] = {}
    for name, bodies in responses.items():
        reached = frozenset().union(*(classes_in(b) for b in bodies)) if bodies else frozenset()
        if reached:
            table[name] = reached
    return table


def other_session_canaries(responses: Mapping[str, list[str]]) -> dict[str, list[str]]:
    """Markers of root, agents or custom content found in each response set."""
    return {
        n: sorted({c for b in bs for c in OTHER_THAN_EVE if c in b})
        for n, bs in responses.items()
        if any(c in b for b in bs for c in OTHER_THAN_EVE)
    }
