"""A vault write never changes a file of a workspace's store.

Both vault doors (``mm vault write`` and the MCP tool ``vault_sync`` at admin
scope, with the vault on the allowlist) call one writer. A target inside a
directory that a workspace's store owns is refused there with the cause, and
nothing under the workspace root changes: no file, no folder, no ``.tmp``.
A vault outside every workspace is written as before, also when it mirrors the
store's folder names, and so is a ``vault/`` folder under the workspace root.
"""

from __future__ import annotations

import hashlib
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from mind_mem import agent_bridge
from mind_mem.init_workspace import init

STORE_DIRS = ("decisions", "tasks", "entities", "intelligence", "memory", "summaries", "shared", "agents", "maintenance")
STORE_ID = "D-20261219-001"
STAMP = "2026-12-19T00:00:00Z"


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    init(str(ws))
    path = ws / "decisions" / "DECISIONS.md"
    path.write_text(path.read_text(encoding="utf-8") + f"\n[{STORE_ID}]\nStatement: held by the store\nStatus: active\n", encoding="utf-8")
    return ws


def _tree(root: Path) -> tuple[list[str], dict[str, str]]:
    dirs, files = [], {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir() and not path.is_symlink():
            dirs.append(rel)
        elif path.is_file():
            files[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dirs, files


def _cli(monkeypatch: pytest.MonkeyPatch, served: Path, vault: Path, rel: str, overwrite: bool) -> tuple[int, str]:
    from mind_mem.mm_cli import main

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(served))
    argv = ["vault", "write", str(vault), rel, "--id", STORE_ID, "--body", "a note"] + (["--overwrite"] if overwrite else [])
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(argv)
    return rc, out.getvalue() + err.getvalue()


def _mcp(monkeypatch: pytest.MonkeyPatch, served: Path, vault: Path, rel: str, overwrite: bool) -> tuple[int, str]:
    import asyncio

    from mind_mem.mcp.infra import rate_limit
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.server import mcp

    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(served))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_VAULT_ALLOWLIST", str(vault))
    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    tools = {tool.name: tool.fn for tool in asyncio.run(mcp.list_tools())}
    with use_workspace(str(served)):
        reply = str(tools["vault_sync"](vault_root=str(vault), block_id=STORE_ID, relative_path=rel, body="a note", overwrite=overwrite))
    return (1 if '"error"' in reply else 0), reply


DOORS = {"cli": _cli, "mcp": _mcp}


def _refused_cell(tmp_path: Path, cell: str) -> tuple[Path, Path, str, bool]:
    """(served workspace, vault root, relative path, overwrite) for one refused cell."""
    ws = _ws(tmp_path)
    if cell in STORE_DIRS:
        return ws, ws, f"{cell}/NOTE.md", False
    if cell == "two-deep":
        return ws, ws, "decisions/a/b/NOTE.md", False
    if cell == "case-folded":
        return ws, ws, "Decisions/NOTE.md", False
    if cell == "config":
        return ws, ws, "mind-mem.json", True
    if cell == "state":
        return ws, ws, ".mind-mem-index/NOTE.md", False
    if cell == "ledger":
        return ws, ws, "memory/hash_chain_v2.db", True
    if cell == "ledger-hardlink":
        ledger = ws / "memory" / "evidence_chain.jsonl"
        if not ledger.exists():
            ledger.write_text("", encoding="utf-8")
        (ws / "notes").mkdir()
        os.link(ledger, ws / "notes" / "chain.jsonl")
        return ws, ws, "notes/chain.jsonl", True
    if cell == "root-is-corpus-dir":
        return ws, ws / "decisions", "NOTE.md", False
    if cell == "linked-folder":
        vault = tmp_path / "vault"
        vault.mkdir()
        os.symlink(ws / "tasks", vault / "linked")
        return ws, vault, "linked/NOTE.md", False
    if cell == "linked-root":
        os.symlink(ws / "tasks", tmp_path / "vault")
        return ws, tmp_path / "vault", "NOTE.md", False
    if cell == "served-without-config":
        (ws / "mind-mem.json").unlink()
        return ws, ws, "decisions/NOTE.md", False
    if cell == "overwrite-decisions":
        return ws, ws, "decisions/DECISIONS.md", True
    raise AssertionError(cell)


CELLS = [
    *STORE_DIRS,
    "two-deep",
    "case-folded",
    "config",
    "state",
    "ledger",
    "ledger-hardlink",
    "root-is-corpus-dir",
    "linked-folder",
    "linked-root",
]
CELLS += ["served-without-config", "overwrite-decisions"]


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_store_target_is_refused_and_nothing_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, cell: str) -> None:
    served, vault, rel, overwrite = _refused_cell(tmp_path, cell)
    before = _tree(served)
    rc, out = DOORS[door](monkeypatch, served, vault, rel, overwrite)
    assert rc != 0
    # A linked folder inside the vault resolves out of the vault root: the
    # containment check refuses it first, with its own cause.
    cause = "escapes vault root" if cell == "linked-folder" else "vault write refused"
    assert cause in out and repr(rel) in out
    assert str(tmp_path) not in out  # the caller's relative path, never the host path
    if door == "cli":
        assert out.count("ERROR:") == 1 and "Traceback" not in out
    assert _tree(served) == before


# sha256 of the note bytes on main, with the timestamp fixed, where a line ends in LF.
NOTE_SHA = "ed790c276e8ee5bcfe135559e28838aa8776bb8b658c1e0420136a21f525d393"
NOTE_TEXT = "---\nid: D-20261219-001\ntitle: D-20261219-001\ntype: note\nupdated: 2026-12-19T00:00:00Z\n---\na note\n"


def note_sha() -> str:
    """The sha256 of the note as this platform writes it: text mode ends a line in ``os.linesep``, as the writer on main does."""
    if os.linesep == "\n":
        return NOTE_SHA
    return hashlib.sha256(NOTE_TEXT.replace("\n", os.linesep).encode("utf-8")).hexdigest()


def test_the_note_text_is_the_pinned_note() -> None:
    assert hashlib.sha256(NOTE_TEXT.encode("utf-8")).hexdigest() == note_sha()


@pytest.mark.parametrize("where", ["outside-mirroring-the-layout", "vault-folder-under-the-workspace"])
@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_vault_outside_the_store_is_written_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, where: str) -> None:
    monkeypatch.setattr(agent_bridge, "_now_iso", lambda: STAMP)
    ws = _ws(tmp_path)
    if where == "outside-mirroring-the-layout":
        vault = tmp_path / "vault"
        (vault / "decisions").mkdir(parents=True)
        (vault / "tasks").mkdir()
        rel = "decisions/NOTE.md"
    else:
        vault = ws / "vault"
        vault.mkdir()
        rel = "NOTE.md"
    before = _tree(ws)
    rc, out = DOORS[door](monkeypatch, ws, vault, rel, False)
    assert rc == 0, out
    assert hashlib.sha256((vault / rel).read_bytes()).hexdigest() == note_sha()
    after = _tree(ws)
    if where == "vault-folder-under-the-workspace":
        after[1].pop("vault/NOTE.md")
    assert after == before


def test_an_encrypted_workspace_keeps_no_plain_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.block_store_encrypted import encrypt_workspace
    from mind_mem.encryption import _MAGIC

    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", "a passphrase for the vault test")
    ws = _ws(tmp_path)
    assert encrypt_workspace(str(ws))["encrypted"] >= 1
    sealed = ws / "decisions" / "DECISIONS.md"
    assert sealed.read_bytes().startswith(_MAGIC)
    before = _tree(ws)
    for rel, overwrite in (("decisions/DECISIONS.md", True), ("decisions/NOTE.md", False)):
        rc, out = _cli(monkeypatch, ws, ws, rel, overwrite)
        assert rc != 0 and "vault write refused" in out
    assert _tree(ws) == before
    assert sealed.read_bytes().startswith(_MAGIC)
