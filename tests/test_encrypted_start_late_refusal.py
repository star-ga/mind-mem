# Copyright 2026 STARGA, Inc.
"""A late refusal of an MCP resource: the door start succeeds, then the start in the body fails.

The resource wrapper starts the store at its door. Here a hook in the test
damages the salt right after the door: the start in the body then fails, and
the late handler of the wrapper answers. Its answer is the refusal body (the
code, the cause, the base name of the workspace), never the exception text,
which names the absolute path and the error (``str(exc)``).
"""

from __future__ import annotations

import json
import os

import pytest
from _f6_entries import mcp_resources
from _f6_sites import TOKEN, build
from _f6_sweep import call_resource, copy, pinned
from test_encrypted_start_refuses_doors import GOOD, SHORT

import mind_mem.mcp.infra.workspace as door_module

#: The resources whose body starts the store (the others answer from a derived copy or the server state).
STORE_RESOURCES = ("mind-mem://decisions", "mind-mem://tasks", "mind-mem://entities/{entity_type}", "mind-mem://signals")


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-late")), "backend")


def _damage_after_the_door(monkeypatch, ws: str, doors: list[str | None]) -> None:
    """Run the real door, then damage the salt before the body starts the store."""
    real = door_module._door_refusal

    def door(name, roots=()):
        answer = real(name, roots)
        doors.append(answer)
        with open(os.path.join(ws, ".mind-mem-keys", "salt"), "wb") as fh:
            fh.write(b"torn")
        return answer

    monkeypatch.setattr(door_module, "_door_refusal", door)


def test_the_store_resources_are_resources_of_the_server() -> None:
    assert set(STORE_RESOURCES) <= set(mcp_resources())


@pytest.mark.parametrize("state", ["sealed", "unsealed"])
@pytest.mark.parametrize("uri", STORE_RESOURCES)
def test_a_late_refusal_answers_the_refusal_body_never_the_exception_text(template, tmp_path, monkeypatch, uri, state) -> None:
    ws = copy(template, state, tmp_path, monkeypatch, None)
    doors: list[str | None] = []
    _damage_after_the_door(monkeypatch, ws, doors)
    with pinned(ws) as seen:
        answer = call_resource(uri, ws, template["staged"])
    assert doors == [None], f"the door did not start well: {doors}"
    body = json.loads(answer)
    assert body.get("code") == "encrypted_store_refused" and body.get("cause") == "salt_damaged", answer[:300]
    assert body.get("workspace") == os.path.basename(ws) and body.get("resource"), body
    assert ws not in answer and os.path.dirname(ws) not in answer, "an absolute path in a network answer"
    assert "salt file" not in answer and "cannot start (" not in answer, "the exception text in a network answer"
    assert GOOD not in answer and SHORT not in answer and TOKEN not in answer
    assert seen["opens"] == [], f"{uri} opened {seen['opens'][:3]}"


def test_control_without_the_hook_the_resource_answers_from_the_store(template, tmp_path, monkeypatch) -> None:
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    answer = call_resource("mind-mem://tasks", ws, template["staged"])
    assert "encrypted_store_refused" not in answer, answer[:300]
