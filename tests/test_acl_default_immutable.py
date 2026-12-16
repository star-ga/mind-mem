# Copyright 2026 STARGA, Inc.
"""The shared default ACL cannot be changed by any caller.

``DEFAULT_ACL`` (and ``DENY_ALL_ACL``) are read-only at every level, so a
shallow copy that a caller then edits raises at once instead of leaking a
grant into every workspace with no ACL file in the same process.
:func:`~mind_mem.acl_file.default_acl` gives a fresh mutable copy. Every
check compares with a literal, so the result does not depend on test order.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mind_mem import acl_file, namespaces
from mind_mem.namespaces import NamespaceManager, init_multi_agent_workspace

EXPECTED = {"default_policy": "read", "agents": {"*": {"namespaces": ["shared"], "write": [], "read": ["shared"]}}}
EXPECTED_DENY = {"default_policy": "deny", "agents": {}}
AGENT = "only-this-test-agent-7f3"


def _set_top(acl: Any) -> None:
    acl["default_policy"] = "deny"


def _add_agent(acl: Any) -> None:
    acl["agents"][AGENT] = {"read": ["agents"]}


def _add_agent_to_shallow_copy(acl: Any) -> None:
    dict(acl)["agents"][AGENT] = {"read": ["agents"]}


def _widen_wildcard(acl: Any) -> None:
    acl["agents"]["*"]["read"].append("agents")


def _replace_wildcard_list(acl: Any) -> None:
    acl["agents"]["*"]["write"] = ["shared"]


def _delete_top(acl: Any) -> None:
    del acl["agents"]


MUTATIONS: dict[str, Callable[[Any], None]] = {
    "set_top": _set_top,
    "add_agent": _add_agent,
    "shallow_copy_add_agent": _add_agent_to_shallow_copy,
    "widen_wildcard": _widen_wildcard,
    "replace_wildcard_list": _replace_wildcard_list,
    "delete_top": _delete_top,
}


def test_the_defaults_have_their_documented_values() -> None:
    assert acl_file.default_acl() == EXPECTED
    assert namespaces.DEFAULT_ACL is acl_file.DEFAULT_ACL
    assert acl_file.load_acl_file("/no/such/workspace/for/this/test").acl == EXPECTED


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_no_caller_can_change_the_shared_default(name: str) -> None:
    with pytest.raises((TypeError, AttributeError)):
        MUTATIONS[name](acl_file.DEFAULT_ACL)
    assert acl_file.default_acl() == EXPECTED


@pytest.mark.parametrize("name", ["set_top", "add_agent", "shallow_copy_add_agent", "delete_top"])
def test_no_caller_can_change_the_shared_deny_all(name: str) -> None:
    with pytest.raises((TypeError, AttributeError)):
        MUTATIONS[name](acl_file.DENY_ALL_ACL)
    assert dict(acl_file.DENY_ALL_ACL) == EXPECTED_DENY


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_each_copy_is_fresh_at_every_level(tmp_path: Path, name: str) -> None:
    MUTATIONS[name](acl_file.default_acl())
    MUTATIONS[name](acl_file.load_acl_file(str(tmp_path)).acl)
    assert acl_file.default_acl() == EXPECTED
    assert acl_file.load_acl_file(str(tmp_path)).acl == EXPECTED


def test_init_leaves_the_default_alone_for_another_workspace(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    init_multi_agent_workspace(str(tmp_path / "multi"), [AGENT])
    written = acl_file.load_acl_file(str(tmp_path / "multi"))
    assert written.state is acl_file.AclState.VALID and AGENT in written.acl["agents"]
    assert acl_file.default_acl() == EXPECTED
    assert AGENT not in acl_file.DEFAULT_ACL["agents"]
    # The measured effect of a shared default: a workspace with no ACL file granted the init agent a write.
    assert NamespaceManager(str(other), agent_id=AGENT).can_write(f"agents/{AGENT}/x.md") is False
