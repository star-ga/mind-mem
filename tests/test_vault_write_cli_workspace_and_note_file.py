"""How the CLI vault door finds its workspace, and how a note file is made.

``mm vault write`` serves a workspace only when ``MIND_MEM_WORKSPACE`` names
one or the current folder holds ``mind-mem.json``. A caller standing in a
vault folder is not serving it, so a one-segment note there is written as on
main. Every workspace above the target is checked, the nearest included, so a
one-segment note in a configured workspace that is not served is refused, and
so is a target under a nested workspace. A new note gets the mode that the
umask gives, an overwrite keeps the old mode, and the temporary file is made
in the target's own folder.
"""

from __future__ import annotations

import hashlib
import io
import os
import stat
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest
from test_vault_write_store_target import DOORS, STAMP, STORE_ID, _tree, _ws, note_sha

from mind_mem import agent_bridge, vault_target_guard


def _cli_in(monkeypatch: pytest.MonkeyPatch, cwd: Path, vault: Path, rel: str, overwrite: bool = False) -> tuple[int, str]:
    from mind_mem.mm_cli import main

    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    monkeypatch.chdir(cwd)
    argv = ["vault", "write", str(vault), rel, "--id", STORE_ID, "--body", "a note"] + (["--overwrite"] if overwrite else [])
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(argv)
    return rc, out.getvalue() + err.getvalue()


@pytest.mark.parametrize("rel", ["NOTE.md", "decisions/X.md"])
def test_the_cli_standing_in_a_vault_writes_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel: str) -> None:
    monkeypatch.setattr(agent_bridge, "_now_iso", lambda: STAMP)
    vault = tmp_path / "vault"
    (vault / "decisions").mkdir(parents=True)
    rc, out = _cli_in(monkeypatch, vault, Path("."), rel)
    assert rc == 0, out
    assert hashlib.sha256((vault / rel).read_bytes()).hexdigest() == note_sha()


def test_the_cli_standing_in_a_configured_workspace_serves_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _ws(tmp_path)
    vault = tmp_path / "vault"
    vault.mkdir()
    os.symlink(ws / "tasks", vault / "t")
    before = _tree(ws)
    rc, out = _cli_in(monkeypatch, ws, ws, "decisions/X.md")
    assert rc != 0 and "vault write refused" in out, out
    assert _tree(ws) == before


def test_limit_the_cli_standing_in_a_workspace_with_no_configuration_does_not_serve_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The known limit: with no variable and no configuration file, the current folder is a vault to the CLI."""
    ws = _ws(tmp_path)
    (ws / "mind-mem.json").unlink()
    rc, out = _cli_in(monkeypatch, ws, ws, "notes/X.md")
    assert rc == 0, out
    rc, out = _cli_in(monkeypatch, ws, ws, "decisions/X.md")
    assert rc == 0, out


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_one_segment_note_in_a_configured_workspace_that_is_not_served_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str
) -> None:
    served = _ws(tmp_path)
    other = _ws(tmp_path / "second")
    before = _tree(other)
    rc, out = DOORS[door](monkeypatch, served, other, "NOTE.md", False)
    assert rc != 0 and "the root folder" in out, out
    assert _tree(other) == before


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_target_under_a_nested_workspace_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    outer = tmp_path / "outer"
    outer.mkdir()
    (outer / "mind-mem.json").write_text("{}", encoding="utf-8")
    inner = _ws(outer)
    before = _tree(outer)
    rc, out = DOORS[door](monkeypatch, inner, inner, "decisions/X.md", False)
    assert rc != 0 and "the store directory 'decisions'" in out, out
    assert _tree(outer) == before


@pytest.mark.parametrize("door", sorted(DOORS))
def test_a_configuration_in_the_parent_of_the_served_workspace_is_seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str) -> None:
    (tmp_path / "mind-mem.json").write_text("{}", encoding="utf-8")
    ws = _ws(tmp_path)
    before = _tree(ws)
    rc, out = DOORS[door](monkeypatch, ws, ws, "NOTE.md", False)
    assert rc != 0 and "the root folder" in out, out
    assert _tree(ws) == before


def _umask() -> int:
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


def test_a_new_note_gets_the_umask_mode_and_an_overwrite_keeps_its_mode(tmp_path: Path) -> None:
    posix = os.name == "posix"  # Windows has no umask bits and keeps only the read-only bit
    for mask in (0o022, 0o002):
        old = os.umask(mask)
        try:
            target = tmp_path / f"new-{mask:o}.md"
            vault_target_guard.write_note(str(target), "a note")
            assert target.read_text(encoding="utf-8") == "a note"
            if posix:
                assert stat.S_IMODE(target.stat().st_mode) == 0o666 & ~mask
        finally:
            os.umask(old)
    kept = tmp_path / "kept.md"
    kept.write_text("old\n", encoding="utf-8")
    kept.chmod(0o640)
    vault_target_guard.write_note(str(kept), "a note")
    assert kept.read_text(encoding="utf-8") == "a note"
    if posix:
        assert stat.S_IMODE(kept.stat().st_mode) == 0o640


def test_the_temporary_file_is_made_in_the_target_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []
    real = os.replace

    def spy(src: str, dst: str) -> None:
        seen.append((os.path.dirname(src), os.path.dirname(dst)))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "elsewhere"))
    folder = tmp_path / "vault"
    folder.mkdir()
    vault_target_guard.write_note(str(folder / "x.md"), "a note")
    assert seen == [(str(folder), str(folder))]
