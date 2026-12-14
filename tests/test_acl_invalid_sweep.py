# Copyright 2026 STARGA, Inc.
"""An invalid ACL file fails closed on the whole registry sweep.

Workspace: the registry-sweep workspace (``default_policy: deny``; ``eve``
reads ``shared`` only; canaries in the root corpus, ``shared``, ``agents/*``)
plus the declared custom namespace ``lab``. For every invalid state of
``mind-mem-acl.json``:

* bound ``eve`` gets zero canaries of ANY class (not even ``shared``) from
  every user-scope tool, every resource and every id-keyed probe, and no
  exception;
* the unbound caller reaches exactly what it reaches under the valid ACL;
* the workspace counts as configured.

Control: under the valid ACL the same sweep serves ``eve`` the ``shared``
canary, so an empty result means the file was denied, not that the seed failed.
"""

# ruff: noqa: F811
from __future__ import annotations

from pathlib import Path

import pytest
from _platform_compat import chmod_denies_read, is_root
from acl_invalid_states import STATES, plant
from stdio_reach_fixture import CLASS_MARKERS, add_custom_namespace, classes_in, reach_table
from test_read_surface_acl_enumeration import _call, _id_cases, _invocations, _read_resource, _tools, sweep
from test_read_surface_acl_tools import ws  # noqa: F401

from mind_mem import read_authz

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
#: Unbound tools that read every file under the workspace with the OS account.
FILE_HASHERS = frozenset({"audit_model_tool"})
ID_PROBES = ("D-ROOT-ACT", "D-SHARED-ACT", "D-BOB-ACT", "D-LAB-ACT", "T-SHARED-ACT", "FACT-SH-ACT")


@pytest.fixture
def uws(ws: Path) -> Path:
    add_custom_namespace(ws)
    return ws


def _full_sweep(ws: Path, who: str | None) -> dict[str, list[str]]:
    responses = sweep(ws, who)
    for uri in RESOURCES:
        responses[uri] = [_read_resource(ws, who, uri)]
    tools = _tools()
    for tool, param in _id_cases():
        base = _invocations(tool, tools[tool], ws)[0]
        for block_id in ID_PROBES:
            body = _call(tools[tool], ws, who, **{**base, param: block_id}).replace(block_id, "")
            responses.setdefault(f"{tool}[{param}]", []).append(body)
    return responses


def _exceptions(responses: dict[str, list[str]]) -> dict[str, list[str]]:
    return {
        name: [b[:160] for b in bodies if b.startswith("EXC ")]
        for name, bodies in responses.items()
        if any(b.startswith("EXC ") for b in bodies)
    }


def test_control_the_valid_acl_serves_eve_shared_and_nothing_else(uws: Path) -> None:
    responses = _full_sweep(uws, "eve")
    reach = reach_table(responses)
    assert reach.get("recall") == frozenset({"shared"}), reach
    assert reach.get("mind-mem://ledger") == frozenset({"shared"}), reach
    assert frozenset().union(*reach.values()) == frozenset({"shared"}), reach
    assert _exceptions(responses) == {}
    unbound = reach_table(_full_sweep(uws, None))
    assert frozenset().union(*unbound.values()) == frozenset(CLASS_MARKERS), "the seed does not reach every class"


@pytest.mark.parametrize("state", STATES)
def test_bound_eve_reads_nothing_and_unbound_is_unchanged(uws: Path, state: str) -> None:
    unbound_valid = reach_table(_full_sweep(uws, None))
    plant(uws, state)
    assert read_authz.namespace_acl_configured(str(uws)) is True

    eve = _full_sweep(uws, "eve")
    assert _exceptions(eve) == {}, f"{state}: a bound caller saw an exception"
    leaked = {name: sorted(classes_in(body) for body in bodies if classes_in(body)) for name, bodies in eve.items()}
    leaked = {name: got for name, got in leaked.items() if got}
    assert leaked == {}, f"{state}: bound eve was served content: {leaked}"

    unbound = _full_sweep(uws, None)
    if state == "unreadable":  # see the test below: the tool fails on ANY mode 000 file, ACL or not
        unbound = {k: v for k, v in unbound.items() if k not in FILE_HASHERS}
        unbound_valid = {k: v for k, v in unbound_valid.items() if k not in FILE_HASHERS}
    assert _exceptions(unbound) == {}, f"{state}: the unbound caller saw an exception"
    assert reach_table(unbound) == unbound_valid, f"{state}: the unbound reach changed"


def test_the_file_hasher_fails_on_any_unreadable_file_not_only_the_acl(uws: Path) -> None:
    """Why ``audit_model_tool`` is left out of the unbound check of the unreadable state."""
    if is_root() or not chmod_denies_read(uws):
        pytest.skip("this user or platform can read a mode 000 file")
    other = uws / "unreadable-note.json"
    other.write_text("{}", encoding="utf-8")
    other.chmod(0)
    fn = _tools()["audit_model_tool"]
    bodies = [_call(fn, uws, None, **kw) for kw in _invocations("audit_model_tool", fn, uws)]
    assert any(b.startswith("EXC PermissionError") for b in bodies), [b[:120] for b in bodies]
