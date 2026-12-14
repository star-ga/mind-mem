# Copyright 2026 STARGA, Inc.
"""No public text claims stdio isolation or a caller-supplied agent id.

A stdio session is unbound: it has no token and no bound principal, and the
namespace ACL is not a boundary against it (docs/governance.md, L3). Two
documents once said otherwise. These pins keep the corrected sentences in
place, stop the old claim shapes from coming back in any document, README or
docstring, and stop an MCP tool from taking a namespace identity from the caller.
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

import pytest

from mind_mem.mcp.infra.acl import ADMIN_TOOLS

ROOT = Path(__file__).resolve().parents[1]
L3_LINK = "governance.md#l3--inference-time"

# Each claim shape, with a sentence it must catch (the text the docs once had).
BANNED: dict[str, tuple[str, str]] = {
    "caller agent_id on recall": (
        r"recall\s+supports\s+`?agent_id",
        "Recall supports `agent_id` parameter for namespace-based access control.",
    ),
    "agent_id parameter": (
        r"(?:supports|takes|accepts|has)\s+(?:an?\s+)?`?agent_id`?\s+(?:param|arg)",
        "The tool accepts an `agent_id` argument.",
    ),
    "agent sees only its blocks": (r"each\s+agent\s+sees\s+only", "Each agent sees only its authorized blocks."),
    "partition by agent id": (
        r"partitions?\s+(?:queries|reads|recall|memory)\s+by\s+agent[-_ ]?id",
        "then partitions queries by agent-id so writes",
    ),
    "own isolated namespace": (r"own\s+isolated\s+namespace", "To give a single client its own isolated namespace, pass"),
    "private namespace": (r"private\s+namespace", "Workspace-level + per-agent private namespaces with JSON-based ACL."),
    "private to the agent": (r"private\s+to\s+(?:this|each|the|its)\s+agent", "<agent-id>/            # Private to this agent"),
    "private agent directories": (r"\(private\)\s+directories", "`agents/reviewer-1/` (private) directories with ACL config."),
    "stdio isolated": (
        r"stdio\b[^.\n]*?\b(?:isolates|partitions|(?:is|are)\s+isolated|gives\s+(?:per-agent|session)\s+isolation)\b",
        "Each stdio session is isolated by its agent.",
    ),
}
SKIP_DIRS = {".git", "tests", ".venv", "venv", "build", "dist", "node_modules", ".mypy_cache", ".ruff_cache", ".pytest_cache"}


def _public_text() -> list[Path]:
    """Every document, README and Python source of the repo, tests excluded (they quote the old claims)."""
    out: list[Path] = []
    for here, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        out.extend(Path(here, f) for f in files if f.endswith((".md", ".py")))
    return out


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def offending_lines(text: str) -> list[str]:
    flat = _flat(text)
    return [
        f"{name}: ...{flat[max(0, m.start() - 40) : m.end() + 40]}..."
        for name, (pat, _s) in BANNED.items()
        for m in re.finditer(pat, flat, re.I)
    ]


@pytest.mark.parametrize("name", sorted(BANNED))
def test_each_banned_shape_catches_the_claim_it_names(name: str) -> None:
    pattern, sample = BANNED[name]
    assert re.search(pattern, _flat(sample), re.I), f"{name!r} no longer catches its own sample"


def test_the_scan_covers_the_documents_the_claims_were_in() -> None:
    names = {p.relative_to(ROOT).as_posix() for p in _public_text()}
    for must in ("README.md", "SECURITY.md", "docs/security-model.md", "docs/client-integrations.md", "src/mind_mem/namespaces.py"):
        assert must in names, f"{must} is not scanned"


def test_no_document_readme_or_docstring_claims_stdio_isolation_or_a_caller_agent_id() -> None:
    found = {
        p.relative_to(ROOT).as_posix(): hits
        for p in _public_text()
        if (hits := offending_lines(p.read_text(encoding="utf-8", errors="replace")))
    }
    assert not found, found


def test_security_model_states_no_caller_agent_id_and_points_to_the_reach_table() -> None:
    text = _flat((ROOT / "docs/security-model.md").read_text(encoding="utf-8"))
    assert "`recall` has no `agent_id` parameter" in text
    assert "stdio gives no isolation between sessions or agents" in text
    assert "On stdio, a separate workspace is the only isolation between clients." in text
    assert f"]({L3_LINK})" in text


def test_local_viewer_agent_id_is_an_operator_view_not_an_authentication() -> None:
    text = _flat((ROOT / "docs/local-viewer.md").read_text(encoding="utf-8"))
    assert "it is not an authentication and it is not an MCP surface" in text


def test_client_integrations_states_stdio_clients_are_not_partitioned() -> None:
    text = _flat((ROOT / "docs/client-integrations.md").read_text(encoding="utf-8"))
    assert "the namespace ACL does not partition stdio clients by agent" in text
    assert "The only isolation between stdio clients is a separate workspace" in text
    assert f"]({L3_LINK})" in text


def test_readme_multi_agent_claims_carry_the_stdio_carve_out() -> None:
    text = _flat((ROOT / "README.md").read_text(encoding="utf-8"))
    assert "| Multi-agent | <sub>**ACL-based** (authenticated HTTP; stdio is unbound)</sub> |" in text
    assert text.count(f"](docs/{L3_LINK})") >= 3, "the README ACL lines must link the L3 reach table"


def test_the_roadmap_namespace_isolation_line_carries_the_stdio_carve_out() -> None:
    lines = [
        line
        for line in (ROOT / "ROADMAP.md").read_text(encoding="utf-8").splitlines()
        if "**Namespace isolation** — shared vs private" in line
    ]
    assert lines, "the roadmap namespace isolation line moved"
    assert all("unbound local stdio session is not restricted" in line for line in lines), lines


def test_the_l3_anchor_the_documents_link_exists() -> None:
    assert re.search(r"^## L3 — Inference-time$", (ROOT / "docs/governance.md").read_text(encoding="utf-8"), re.M)


# --- no MCP tool takes a namespace identity from the caller ----------------------------

IDENTITY_PARAM = re.compile(r"agent|principal|actor|caller|identity|user_id|on_behalf|^sub$|^who$", re.I)
# Identity-looking parameters that are labels, never a namespace identity.
LABELS = {
    ("agent_inject", "agent"),  # output format of the snippet (generic, claude-code, ...)
    ("propose_update", "actor_id"),  # declared provenance label of a staged proposal
    ("propose_update", "actor_role"),  # declared provenance label of a staged proposal
    ("propose_slot_update", "actor_id"),  # declared provenance label of a staged slot value
    ("propose_slot_update", "actor_role"),  # declared provenance label of a staged slot value
    ("report_outcome", "actor_id"),  # declared provenance label of an outcome signal
    ("arch_session_start", "agent_id"),  # admin scope; an architecture-session evidence label
}


def _published_params() -> dict[str, set[str]]:
    from mind_mem.mcp.server import mcp

    return {t.name: set((t.parameters or {}).get("properties", {})) for t in asyncio.run(mcp.list_tools())}


def test_no_mcp_tool_publishes_a_namespace_identity_parameter() -> None:
    params = _published_params()
    found = {(tool, p) for tool, names in params.items() for p in names if IDENTITY_PARAM.search(p)}
    assert found == LABELS, f"new identity-like parameters: {sorted(found - LABELS)}; gone: {sorted(LABELS - found)}"
    assert not {p for p in params["recall"] if IDENTITY_PARAM.search(p)}, params["recall"]
    assert "arch_session_start" in ADMIN_TOOLS
