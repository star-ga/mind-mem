# Copyright 2026 STARGA, Inc.
"""Every typed field of ``mind-mem-acl.json`` is checked on its own.

Each state gives ``eve`` a full grant (read, write and list ``shared`` and
``agents/eve``) and breaks the type of exactly one field: the top value,
``default_policy``, ``agents``, one agent policy, or one of the policy lists
``read``, ``write`` and ``namespaces``. A wrong type makes the whole file
INVALID, so ``eve`` reads nothing, writes nothing and lists no namespace.

The wrong list values are chosen so that a loader that skips the check of
that one field would grant: ``"*"`` and ``{"*": true}`` iterate to the glob
``*``, and ``["*", 7]`` starts with it. With the check of the field removed,
every probe below grants or raises (the last test shows this for the three
policy lists).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mind_mem import acl_file, read_authz
from mind_mem.namespaces import NamespaceManager

EVE = {"namespaces": ["shared", "agents/eve"], "read": ["shared", "agents/eve"], "write": ["agents/eve"]}
STAR = {"namespaces": ["shared"], "read": ["shared"], "write": []}
POLICY_LISTS = ("read", "write", "namespaces")
WRONG_LIST = {"string": "*", "int": 7, "object": {"*": True}, "list_non_string": ["*", 7]}
WRONG_OBJECT = {"string": "*", "int": 7, "list": [EVE], "null": None}
WRONG_POLICY_NAME = {"string": "Deny", "int": 1, "object": {"deny": True}, "list": ["deny"], "null": None}


def _eve(policy: object) -> dict[str, Any]:
    # The bad entry comes after a good one: a loader that checks the first entry only must still go red.
    return {"default_policy": "deny", "agents": {"*": STAR, "eve": policy}}


def _states() -> dict[str, object]:
    states: dict[str, object] = {}
    for field in POLICY_LISTS:
        for kind, bad in WRONG_LIST.items():
            states[f"{field}-{kind}"] = _eve({**EVE, field: bad})
    for kind, bad in WRONG_POLICY_NAME.items():
        states[f"default_policy-{kind}"] = {"default_policy": bad, "agents": {"eve": EVE}}
    for kind, bad in WRONG_OBJECT.items():
        states[f"top-{kind}"] = bad
        states[f"agents-{kind}"] = {"default_policy": "deny", "agents": bad}
        states[f"policy-{kind}"] = _eve(bad)
    return states


STATES = _states()
LIST_STATES = tuple(f"{field}-{kind}" for field in POLICY_LISTS for kind in WRONG_LIST)


def _can_read(ns: NamespaceManager) -> object:
    return ns.can_read("shared/decisions/DECISIONS.md")


def _can_write(ns: NamespaceManager) -> object:
    return ns.can_write("agents/eve/decisions/DECISIONS.md")


def _listing(ns: NamespaceManager) -> object:
    return ns.resolve_corpus_paths("decisions/DECISIONS.md")


PROBES: dict[str, Callable[[NamespaceManager], object]] = {"can_read": _can_read, "can_write": _can_write, "listing": _listing}
DENIED: dict[str, object] = {"can_read": False, "can_write": False, "listing": []}


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    for ns in ("shared", "agents/eve"):
        (tmp_path / ns / "decisions").mkdir(parents=True)
        (tmp_path / ns / "decisions" / "DECISIONS.md").write_text("[D-1]\nStatement: x\n", encoding="utf-8")
    return tmp_path


def _write(ws: Path, acl: object) -> None:
    (ws / acl_file.ACL_FILENAME).write_text(json.dumps(acl), encoding="utf-8")


def _probe(ws: Path, probe: str) -> object:
    return PROBES[probe](NamespaceManager(str(ws), agent_id="eve"))


@pytest.mark.parametrize("probe", PROBES)
def test_control_the_full_grant_reads_writes_and_lists(ws: Path, probe: str) -> None:
    _write(ws, _eve(EVE))
    assert acl_file.load_acl_file(str(ws)).state is acl_file.AclState.VALID
    assert _probe(ws, probe) not in (False, [])


@pytest.mark.parametrize("state", STATES)
def test_one_wrong_type_makes_the_file_invalid(ws: Path, state: str) -> None:
    _write(ws, STATES[state])
    loaded = acl_file.load_acl_file(str(ws))
    assert loaded.state is acl_file.AclState.INVALID and loaded.reason
    assert loaded.acl == {"default_policy": "deny", "agents": {}}
    assert read_authz.namespace_acl_configured(str(ws)) is True


@pytest.mark.parametrize("probe", PROBES)
@pytest.mark.parametrize("state", STATES)
def test_one_wrong_type_denies_every_probe(ws: Path, state: str, probe: str) -> None:
    _write(ws, STATES[state])
    assert _probe(ws, probe) == DENIED[probe]


@pytest.mark.parametrize("probe", PROBES)
@pytest.mark.parametrize("state", LIST_STATES)
def test_the_state_needs_its_own_field_check(ws: Path, state: str, probe: str, monkeypatch: pytest.MonkeyPatch) -> None:
    field = state.split("-", 1)[0]
    _write(ws, STATES[state])
    monkeypatch.setattr(acl_file, "_POLICY_LISTS", tuple(key for key in POLICY_LISTS if key != field))
    try:
        opened = _probe(ws, probe)
    except TypeError:
        return  # the unchecked value broke the probe: also not a deny
    assert opened not in (False, [])


# Every field is optional: an absent field is not a wrong type. Each row is VALID and gives eve the
# answer that origin/main gives (measured). A loader that requires the field would deny or mark it invalid.
SHARED = ["shared/decisions/DECISIONS.md"]
BOTH = [*SHARED, "agents/eve/decisions/DECISIONS.md"]
OPTIONAL: dict[str, tuple[object, tuple[bool, bool, list[str]], bool]] = {
    "no-fields": ({}, (True, False, SHARED), False),
    "no-agents-read": ({"default_policy": "read"}, (True, False, SHARED), False),
    "no-agents-deny": ({"default_policy": "deny"}, (False, False, []), True),
    "no-default_policy": ({"agents": {"eve": EVE}}, (True, True, BOTH), True),
    "policy-read-only": ({"agents": {"eve": {"read": ["shared"]}}}, (True, False, []), True),
    "policy-write-only": ({"agents": {"eve": {"write": ["agents/eve"]}}}, (False, True, []), True),
    "policy-namespaces-only": ({"agents": {"eve": {"namespaces": ["shared"]}}}, (False, False, []), True),
    "policy-empty": ({"agents": {"eve": {}}}, (False, False, []), True),
}


@pytest.mark.parametrize("state", OPTIONAL)
def test_an_absent_field_is_valid_and_keeps_its_meaning(ws: Path, state: str) -> None:
    acl, expected, configured = OPTIONAL[state]
    _write(ws, acl)
    loaded = acl_file.load_acl_file(str(ws))
    assert (loaded.state, loaded.reason) == (acl_file.AclState.VALID, "")
    assert acl_file.validation_error(acl) == ""
    assert read_authz.namespace_acl_configured(str(ws)) is configured
    ns = NamespaceManager(str(ws), agent_id="eve")
    listing = [Path(path).relative_to(ws).as_posix() for path in ns.resolve_corpus_paths("decisions/DECISIONS.md")]
    assert (_can_read(ns), _can_write(ns), listing) == expected
