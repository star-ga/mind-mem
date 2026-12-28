# Copyright 2026 STARGA, Inc.
"""With ``v4.redaction`` on, a credential in any text argument of any door reaches no file and no row of a database.

The doors come from the registers of the package itself. ``fixtures/storing_doors.json`` names each one and the arguments
that it stores with no policy: that list is the control of the search, and a new door that is not in it makes the walk red.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from _door_walk import call_map
from _storing_doors import ADMIN, ONLINE, SERVERS, all_doors, leaf_verbs, stored_by, tools
from test_acl_user_scope_read_only import _build_template

from mind_mem.mcp.infra.acl import cross_client_reader_config_keys
from mind_mem.v4.feature_flags import ALL_V4_FLAGS

FIXTURE = Path(__file__).parent / "fixtures" / "storing_doors.json"
#: What each door stores with no policy, or the reason in words why it stores nothing.
STORED: dict[str, list[str] | str] = json.loads(FIXTURE.read_text(encoding="utf-8"))
LISTED: dict[str, list[str]] = {door: [] if isinstance(kept, str) else kept for door, kept in STORED.items()}


@pytest.fixture(scope="module")
def template() -> Iterator[str]:
    yield from _build_template({flag: {"enabled": True} for flag in ALL_V4_FLAGS}, cross_client_reader_config_keys())


@pytest.fixture
def place(template: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    shutil.copytree(template, tmp_path / "root")
    ws, ext = str(tmp_path / "root" / "ws"), str(tmp_path / "root" / "ext")
    for name in ("MIND_MEM_TOKENS", "MIND_MEM_TOKEN", "MIND_MEM_CONFIG", "MIND_MEM_ACL_DISABLED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_ADMIN_TOKEN", ADMIN)
    monkeypatch.setenv("MIND_MEM_API_KEY_DB", str(tmp_path / "keys.db"))
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOWLIST", ext)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    monkeypatch.setenv("MIND_MEM_FED_PEERS", "127.0.0.1/32")
    monkeypatch.chdir(tmp_path)
    return ws, ext


def _policy(ws: str, mode: str | None) -> None:
    path = Path(ws) / "mind-mem.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["v4"].pop("redaction", None)
    if mode:
        config["v4"]["redaction"] = {"enabled": True, "mode": mode}
    path.write_text(json.dumps(config), encoding="utf-8")


def _walk(door: str, place: tuple[str, str], tmp_path: Path, mode: str | None) -> dict[str, list[str]]:
    _policy(place[0], mode)
    return stored_by(door, *place, str(tmp_path), os.environ["HOME"], os.environ["MIND_MEM_WORKSPACE_REGISTRY"])


def test_each_door_lands_or_says_why_it_stores_nothing() -> None:
    assert [door for door, kept in STORED.items() if not kept or isinstance(kept, str) and len(kept.split()) < 4] == []


def test_each_door_of_the_registers_is_in_the_walk(place: tuple[str, str]) -> None:
    doors = all_doors()
    assert len(doors) > 210  # the registers are read
    assert sorted(set(doors) - set(LISTED)) == [], "a new door: drive it, and list what it stores with no policy"
    assert sorted(set(LISTED) - set(doors)) == []
    verbs = {name.split()[0] for name in leaf_verbs()}
    assert SERVERS | ONLINE <= verbs


@pytest.mark.parametrize("mode", ["redact", "reject"])
@pytest.mark.parametrize("door", sorted(LISTED))
def test_a_credential_in_any_argument_reaches_no_file(door: str, mode: str, place: tuple[str, str], tmp_path: Path) -> None:
    assert _walk(door, place, tmp_path, mode) == {}


@pytest.mark.parametrize("door", sorted(LISTED))
def test_the_control_with_no_policy_the_door_stores_what_the_list_says(door: str, place: tuple[str, str], tmp_path: Path) -> None:
    stored = sorted(_walk(door, place, tmp_path, None))
    assert stored == LISTED[door], f"STORES {json.dumps({door: stored})}"


#: Functions of the write door registry that no walked door reaches, and where their text comes from.
NOT_BEHIND_A_DOOR = {
    "restore": "puts files of a snapshot or a backup back as they were",
    "rewind_snapshot": "puts files of a snapshot back as they were",
    "_write_findings": "the scan writes findings that it made from stored blocks",
    "write_seed": "the seed of a bench workspace, from a file that the operator named",
    "_seed_governed": "the seed of a bench workspace, from a file that the operator named",
}


def test_each_writer_of_the_registry_is_behind_a_door_of_the_walk() -> None:
    """A new writer that no walked door reaches is red until it is behind one, or its text is shown to need no screen."""
    from mind_mem.http_transport import ROUTES

    reached = {name for name in tools()} | {route.handler.__name__ for route in ROUTES}
    reached |= {parser.get_default("func").__name__ for parser in leaf_verbs().values()}
    todo, calls = list(reached), call_map()
    while todo:
        for name in calls.get(todo.pop(), frozenset()) - reached:
            reached.add(name)
            todo.append(name)
    listed = json.loads((FIXTURE.parent / "write_door_registry.json").read_text(encoding="utf-8"))
    writers = {key.split("::")[1].rsplit(".", 1)[-1] for key, entry in listed.items() if entry["class"] != "NON_CORPUS"}
    assert "send_message" in writers & reached  # positive control
    assert writers - reached <= set(NOT_BEHIND_A_DOOR), sorted(writers - reached - set(NOT_BEHIND_A_DOOR))
