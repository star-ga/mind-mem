# Copyright 2026 STARGA, Inc.
"""Invalid states of ``mind-mem-acl.json`` for the fail-closed ACL tests.

Each state replaces a valid ACL file with something that exists but is not a
usable ACL. Two states keep a ``*`` grant of ``shared`` beside one bad entry
for ``eve``: a loader that skipped the bad entry would hand ``eve`` that grant.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _platform_compat import chmod_denies_read, is_root

ACL_NAME = "mind-mem-acl.json"
STAR_SHARED = {"namespaces": ["shared"], "read": ["shared"], "write": []}


def _with(valid: dict[str, Any], **changes: Any) -> str:
    return json.dumps({**valid, **changes})


def _with_eve(valid: dict[str, Any], eve: object) -> str:
    return json.dumps({**valid, "agents": {**valid.get("agents", {}), "eve": eve, "*": STAR_SHARED}})


def _text(text: str) -> Callable[[Path, dict[str, Any]], None]:
    def plant(path: Path, valid: dict[str, Any]) -> None:
        path.write_text(text, encoding="utf-8")

    return plant


def _computed(make: Callable[[dict[str, Any]], str]) -> Callable[[Path, dict[str, Any]], None]:
    def plant(path: Path, valid: dict[str, Any]) -> None:
        path.write_text(make(valid), encoding="utf-8")

    return plant


def _truncated(path: Path, valid: dict[str, Any]) -> None:
    text = json.dumps(valid)
    path.write_text(text[: len(text) // 2], encoding="utf-8")


def _bad_utf8(path: Path, valid: dict[str, Any]) -> None:
    path.write_bytes(b'{"default_policy": "deny", "agents": {"\xff\xfe": {}}}')


def _unreadable(path: Path, valid: dict[str, Any]) -> None:
    if is_root() or not chmod_denies_read(path.parent):
        pytest.skip("this user or platform can read a mode 000 file")
    path.write_text(json.dumps(valid), encoding="utf-8")
    path.chmod(0)


def _dangling_link(path: Path, valid: dict[str, Any]) -> None:
    path.symlink_to(path.parent / "no-such-acl-target.json")


def _directory(path: Path, valid: dict[str, Any]) -> None:
    path.mkdir()


PLANTERS: dict[str, Callable[[Path, dict[str, Any]], None]] = {
    "truncated": _truncated,
    "empty": _text(""),
    "top_list": _text("[]"),
    "top_string": _text('"x"'),
    "agents_list": _text('{"agents": []}'),
    "agents_string": _computed(lambda v: _with(v, agents="all")),
    "policy_string": _text('{"agents": {"eve": "all"}}'),
    "read_string": _text('{"agents": {"eve": {"read": "agents/*"}}}'),
    "policy_string_beside_star": _computed(lambda v: _with_eve(v, "all")),
    "read_string_beside_star": _computed(lambda v: _with_eve(v, {"namespaces": ["shared"], "read": "shared", "write": []})),
    "read_int_item": _computed(lambda v: _with_eve(v, {"namespaces": ["shared"], "read": ["shared", 7], "write": []})),
    "default_policy_Deny": _computed(lambda v: _with(v, default_policy="Deny")),
    "bad_utf8": _bad_utf8,
    "deep_nesting": _text('{"note": ' + "[" * 200_000 + "]" * 200_000 + "}"),
    "unreadable": _unreadable,
    "dangling_link": _dangling_link,
    "directory": _directory,
}

STATES = tuple(PLANTERS)


def plant(workspace: Path, state: str) -> dict[str, Any]:
    """Replace the workspace ACL with *state*. Returns the valid ACL it replaced."""
    path = workspace / ACL_NAME
    valid: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    path.unlink()
    PLANTERS[state](path, valid)
    return valid
