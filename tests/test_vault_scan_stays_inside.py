# Copyright 2026 STARGA, Inc.
"""A vault scan reads only regular files of the vault: no link out of it, no pipe or device, no file over the size limit.

Each test keeps a normal note beside the odd entry, so "not listed" cannot pass because the scan listed nothing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mind_mem.agent_bridge import VaultBridge
from mind_mem.mcp.tools import agent

OUTSIDE = "INVENTED-TEXT-OF-AN-OUTSIDE-FILE-8812"

needs_links = pytest.mark.skipif(os.name == "nt", reason="creating a link needs a privilege on Windows")


def _vault(tmp_path: Path) -> tuple[Path, Path]:
    vault, outside = tmp_path / "vault", tmp_path / "outside"
    (vault / "notes").mkdir(parents=True)
    outside.mkdir()
    (vault / "notes" / "ok.md").write_text("# normal\nhello\n", encoding="utf-8")
    (outside / "private.md").write_text(OUTSIDE + "\n", encoding="utf-8")
    return vault, outside


def _relative_link(vault: Path, outside: Path) -> str:
    os.symlink("../../outside/private.md", vault / "notes" / "readme.md")
    return "notes/readme.md"


def _absolute_link(vault: Path, outside: Path) -> str:
    os.symlink(outside / "private.md", vault / "notes" / "readme.md")
    return "notes/readme.md"


def _linked_folder(vault: Path, outside: Path) -> str:
    os.symlink(outside, vault / "more")
    return "more"


def _link_chain(vault: Path, outside: Path) -> str:
    os.symlink(outside / "private.md", vault / "second")
    os.symlink("../second", vault / "notes" / "first.md")
    return "notes/first.md"


def _link_through_a_linked_folder(vault: Path, outside: Path) -> str:
    os.symlink(outside, vault / "dir")
    os.symlink("../dir/private.md", vault / "notes" / "via.md")
    return "notes/via.md"


@needs_links
@pytest.mark.parametrize("plant", [_relative_link, _absolute_link, _linked_folder, _link_chain, _link_through_a_linked_folder])
def test_a_link_out_of_the_vault_is_not_read_and_is_named(plant, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vault, outside = _vault(tmp_path)
    name = plant(vault, outside)
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOWLIST", str(vault))

    reply = agent.vault_scan(str(vault))

    assert OUTSIDE not in reply
    payload = json.loads(reply)
    assert [b["relative_path"] for b in payload["blocks"]] == ["notes/ok.md"]
    assert {"path": name, "reason": "link_leaves_root"} in payload["skipped"]
    assert OUTSIDE not in "".join(b.body for b in VaultBridge(vault_root=str(vault)).scan())


@needs_links
def test_a_link_that_stays_in_the_vault_is_still_read(tmp_path: Path) -> None:
    vault, _outside = _vault(tmp_path)
    os.symlink("ok.md", vault / "notes" / "again.md")

    paths = sorted(b.relative_path for b in VaultBridge(vault_root=str(vault)).scan())

    assert paths == ["notes/again.md", "notes/ok.md"]


@needs_links
def test_the_command_line_scan_names_what_it_left_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem import mm_cli

    vault, outside = _vault(tmp_path)
    _relative_link(vault, outside)

    assert mm_cli.main(["vault", "scan", str(vault)]) == 0

    out, err = capsys.readouterr()
    assert OUTSIDE not in out
    assert [b["relative_path"] for b in json.loads(out)] == ["notes/ok.md"]
    assert "notes/readme.md" in err and "link_leaves_root" in err


#: The child limits its own memory: a scan that reads a device without an end must fail, not fill the machine.
_SCAN = """
import json, resource, sys, time
try:
    resource.setrlimit(resource.RLIMIT_AS, (1_500_000_000, 1_500_000_000))
except ValueError:  # macOS refuses this limit: there the time limit of the caller ends the child
    assert sys.platform == "darwin"
from mind_mem.agent_bridge import VaultBridge
started = time.monotonic()
blocks = VaultBridge(vault_root=sys.argv[1]).scan()
print(json.dumps({"seconds": time.monotonic() - started, "paths": [b.relative_path for b in blocks]}))
"""


def _scan_in_a_child(vault: Path) -> dict:
    done = subprocess.run([sys.executable, "-c", _SCAN, str(vault)], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_a_pipe_in_the_vault_is_not_opened_for_its_text(tmp_path: Path) -> None:
    vault, _outside = _vault(tmp_path)
    os.mkfifo(vault / "notes" / "pipe.md")

    result = _scan_in_a_child(vault)

    assert result["paths"] == ["notes/ok.md"]
    assert result["seconds"] < 2


@pytest.mark.skipif(not os.path.exists("/dev/zero"), reason="no /dev/zero here")
def test_a_link_to_a_device_is_not_read(tmp_path: Path) -> None:
    vault, _outside = _vault(tmp_path)
    os.symlink("/dev/zero", vault / "notes" / "n.md")

    result = _scan_in_a_child(vault)

    assert result["paths"] == ["notes/ok.md"]
    assert result["seconds"] < 2


def test_a_note_over_the_size_limit_is_left_out_and_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vault, _outside = _vault(tmp_path)
    (vault / "notes" / "big.md").write_bytes(b"x" * (1024 * 1024 + 1))
    (vault / "notes" / "full.md").write_bytes(b"y" * (1024 * 1024))
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOWLIST", str(vault))

    payload = json.loads(agent.vault_scan(str(vault)))

    assert sorted(b["relative_path"] for b in payload["blocks"]) == ["notes/full.md", "notes/ok.md"]
    assert payload["skipped"] == [{"path": "notes/big.md", "reason": "oversize"}]


def test_a_clean_vault_reply_has_no_skipped_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vault, _outside = _vault(tmp_path)
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOWLIST", str(vault))

    assert "skipped" not in json.loads(agent.vault_scan(str(vault)))


@pytest.mark.parametrize("limit, value", [("MAX_TREE_FILES", 2), ("MAX_TREE_BYTES", 40)])
def test_a_vault_over_a_total_limit_is_an_error_that_names_the_way_out(
    limit: str, value: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem import agent_bridge

    vault, _outside = _vault(tmp_path)
    for n in range(3):
        (vault / f"n{n}.md").write_text("twenty characters ok\n", encoding="utf-8")
    monkeypatch.setattr(agent_bridge, limit, value)
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOWLIST", str(vault))

    assert "sync_dirs" in json.loads(agent.vault_scan(str(vault)))["error"]
