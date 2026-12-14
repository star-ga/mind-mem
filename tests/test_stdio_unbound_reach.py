# Copyright 2026 STARGA, Inc.
"""What an unbound stdio session reads under a configured namespace ACL.

The stdio peer is the process that started the server, under the same OS
account. It carries no token and no bound principal, so the namespace ACL
does not restrict it. That default stays. These tests pin what it reaches so
that the documented reach is a measured table, not a phrase:

* arm U: the registry sweep, unbound, on a workspace with declared ACL agents
  and canaries in the root corpus, ``shared``, ``agents/*`` and one declared
  custom namespace. The exact (tool, namespace class) table is pinned here and
  quoted in ``docs/governance.md``.
* arm B: the same sweep bound to ``eve`` (``shared`` only) returns no canary of
  another namespace. Forcing ``caller_principal`` to ``None`` turns it red.
* arm X: an identity that cannot be resolved is refused, never read as unbound.

The real stdio process and MCP call are in ``test_stdio_unbound_transport.py``.
"""

# ruff: noqa: F811
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from stdio_reach_fixture import CLASS_MARKERS, add_custom_namespace, classes_in, other_session_canaries, reach_table
from test_read_surface_acl_enumeration import _call, _id_cases, _invocations, _read_resource, _tools, sweep
from test_read_surface_acl_tools import ws  # noqa: F401

RESOURCES = (
    "mind-mem://decisions",
    "mind-mem://tasks",
    "mind-mem://signals",
    "mind-mem://contradictions",
    "mind-mem://health",
    "mind-mem://ledger",
    "mind-mem://entities/projects",
    "mind-mem://recall/frost%20telemetry%20rollout",
)

R, S, A, C = "root", "shared", "agents", "custom"

#: Arm U, default argument sets: every user-scope tool or resource that reaches
#: a namespace class for an unbound caller. Any tool not listed reaches none.
UNBOUND_REACH: dict[str, frozenset[str]] = {
    "agent_inject": frozenset({R, C}),
    "audit_model_tool": frozenset({R}),
    "category_summary": frozenset({R}),
    "chat_with_memory": frozenset({R, C}),
    "compile_truth_walkthrough": frozenset({R, C}),
    "hybrid_search": frozenset({R, C}),
    "lint": frozenset({R}),
    "list_edge_proposals": frozenset({R, S}),
    "list_evidence": frozenset({R, S, A}),
    "memory_health": frozenset({R, S, A}),
    "pack_recall_budget": frozenset({R, C}),
    "pipeline_status": frozenset({R}),
    "prefetch": frozenset({R, C}),
    "recall": frozenset({R, C}),
    "recall_with_axis": frozenset({R, C}),
    "recall_with_guardrails": frozenset({R, C}),
    "recall_with_persona": frozenset({R, C}),
    "resume_brief": frozenset({R}),
    "similar_trajectories": frozenset({R}),
    "stale_blocks": frozenset({R, S, A}),
    "mind-mem://contradictions": frozenset({R}),
    "mind-mem://decisions": frozenset({R}),
    "mind-mem://ledger": frozenset({S}),
    "mind-mem://recall/frost%20telemetry%20rollout": frozenset({R, C}),
    "mind-mem://tasks": frozenset({R}),
}

#: Arm U, id-keyed tools: the class of the id asked for -> classes in the answer
#: (the echoed id removed). Lineage and traversal return the neighbours of the id.
ID_PROBES = {R: "D-ROOT-ACT", S: "D-SHARED-ACT", A: "D-BOB-ACT", C: "D-LAB-ACT"}
UNBOUND_ID_REACH: dict[str, dict[str, frozenset[str]]] = {
    "block_lineage": {R: frozenset({S, A}), S: frozenset({R, S, A}), A: frozenset({R, S})},
    "get_block": {R: frozenset({R})},
    "traverse_graph": {R: frozenset({S, A}), S: frozenset({R, S, A}), A: frozenset({R, S})},
}


@pytest.fixture
def uws(ws: Path) -> Path:  # noqa: F811
    add_custom_namespace(ws)
    return ws


def _full_sweep(ws: Path, who: str | None) -> dict[str, list[str]]:
    responses = sweep(ws, who)
    for uri in RESOURCES:
        responses[uri] = [_read_resource(ws, who, uri)]
    return responses


def _id_reach(ws: Path, who: str | None) -> dict[str, dict[str, frozenset[str]]]:
    tools = _tools()
    table: dict[str, dict[str, frozenset[str]]] = {}
    for tool, param in _id_cases():
        if param not in {"block_id", "seed_block_ids"}:
            continue
        base = _invocations(tool, tools[tool], ws)[0]
        for cls, block_id in ID_PROBES.items():
            body = _call(tools[tool], ws, who, **{**base, param: block_id}).replace(block_id, "")
            if classes_in(body):
                table.setdefault(tool, {})[cls] = classes_in(body)
    return table


def documented_rows() -> list[str]:
    """The reach table as the Markdown rows ``docs/governance.md`` carries."""
    order = (R, S, A, C)
    groups: dict[tuple[str, ...], list[str]] = {}
    for name, classes in UNBOUND_REACH.items():
        groups.setdefault(tuple(c for c in order if c in classes), []).append(name)
    rows = [f"| {', '.join(key)} | {', '.join(f'`{n}`' for n in sorted(names))} |" for key, names in sorted(groups.items())]
    for name, by_id in sorted(UNBOUND_ID_REACH.items()):
        cells = "; ".join(f"{cls} id -> {', '.join(c for c in order if c in got)}" for cls, got in by_id.items())
        rows.append(f"| by id | `{name}`: {cells} |")
    return rows


# --- arm U: the unbound stdio session -------------------------------------------------


def test_arm_u_unbound_reach_is_exactly_the_pinned_table(uws: Path) -> None:
    got = reach_table(_full_sweep(uws, None))
    assert got == UNBOUND_REACH, {k: sorted(v) for k, v in got.items()}
    # Non-vacuous: every namespace class of the workspace is reached by some surface.
    assert frozenset().union(*got.values()) == frozenset(CLASS_MARKERS)


def test_arm_u_unbound_id_reach_is_exactly_the_pinned_table(uws: Path) -> None:
    assert _id_reach(uws, None) == UNBOUND_ID_REACH


def test_arm_u_unbound_ranked_recall_is_root_and_declared_custom_only(uws: Path) -> None:
    """Not workspace-wide: ranked recall leaves ``shared`` and ``agents/*`` out."""
    for name in ("recall", "hybrid_search", "mind-mem://recall/frost%20telemetry%20rollout"):
        assert UNBOUND_REACH[name] == frozenset({R, C})


def test_the_documented_reach_table_is_the_pinned_table() -> None:
    text = (Path(__file__).resolve().parents[1] / "docs" / "governance.md").read_text(encoding="utf-8")
    missing = [row for row in documented_rows() if row not in text]
    assert not missing, "docs/governance.md does not carry these pinned rows:\n" + "\n".join(missing)
    security = (Path(__file__).resolve().parents[1] / "SECURITY.md").read_text(encoding="utf-8")
    row = next((line for line in security.splitlines() if line.startswith("| Unbound stdio session")), "")
    assert "no session isolation" in row and "stdio_session_unbound_under_namespace_acl" in row, "SECURITY.md threat row missing"


# --- arm B: a bound caller on the same sweep ------------------------------------------


def _arm_b(ws: Path) -> tuple[dict[str, list[str]], dict[str, frozenset[str]]]:
    responses = _full_sweep(ws, "eve")
    return other_session_canaries(responses), reach_table(responses)


def test_arm_b_bound_eve_gets_no_canary_of_another_namespace(uws: Path) -> None:
    leaked, reach = _arm_b(uws)
    assert not leaked, f"bound eve received other-namespace canaries: {leaked}"
    # Positive control: eve is served her own namespace through the same sweep.
    assert reach.get("recall") == frozenset({S}) and reach.get("mind-mem://ledger") == frozenset({S})


def test_arm_b_goes_red_when_caller_principal_is_forced_to_none(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import read_authz
    from mind_mem.mcp import resources

    unbound: Callable[[], None] = lambda: None  # noqa: E731
    monkeypatch.setattr(read_authz, "caller_principal", unbound)
    monkeypatch.setattr(resources, "caller_principal", unbound)
    leaked, _reach = _arm_b(uws)
    assert leaked, "forcing caller_principal to None had no effect: arm B cannot fail"


# --- arm X: an identity that cannot be resolved ---------------------------------------


def _provider_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        raise RuntimeError("token provider unavailable")

    monkeypatch.setattr("mind_mem.mcp.infra.acl.get_access_token", broken)


def test_arm_x_unresolved_identity_is_refused_not_read_as_unbound(uws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _provider_failure(monkeypatch)
    got = reach_table(_full_sweep(uws, None))
    assert got == {}, {k: sorted(v) for k, v in got.items()}
    assert _id_reach(uws, None) == {}
