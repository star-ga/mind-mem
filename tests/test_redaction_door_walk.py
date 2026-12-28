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
from _storing_doors import ADMIN, ONLINE, SERVERS, all_doors, leaf_verbs, stored_by
from test_acl_user_scope_read_only import _build_template

from mind_mem.mcp.infra.acl import cross_client_reader_config_keys
from mind_mem.v4.feature_flags import ALL_V4_FLAGS

FIXTURE = Path(__file__).parent / "fixtures" / "storing_doors.json"
LISTED: dict[str, list[str]] = json.loads(FIXTURE.read_text(encoding="utf-8"))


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


def test_each_door_of_the_registers_is_in_the_walk(place: tuple[str, str]) -> None:
    doors = all_doors()
    assert len(doors) > 190  # the registers are read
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
