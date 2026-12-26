"""A vault write works where the system has no ``os.fchmod``, as on Windows below Python 3.13.

The mode of an old note is read before the temporary file is opened and set
on that file by its descriptor where the system can, else by its path, so a
new note and an overwrite are written through both doors on every supported
platform, and an overwrite keeps the old mode.
"""

from __future__ import annotations

import builtins
import os
import stat
from pathlib import Path

import pytest
from test_vault_write_store_folder_links import _written
from test_vault_write_store_target import _ws

from mind_mem import vault_target_guard

DOORS = ("cli", "mcp")


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize("overwrite", [False, True], ids=["new note", "overwrite"])
def test_a_vault_write_works_with_no_fchmod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, overwrite: bool) -> None:
    ws = _ws(tmp_path)
    vault = tmp_path / "vault"
    vault.mkdir()
    if overwrite:
        (vault / "n.md").write_text("old\n", encoding="utf-8")
        (vault / "n.md").chmod(0o640)
    monkeypatch.delattr(os, "fchmod", raising=False)
    _written(door, monkeypatch, ws, vault, "n.md", overwrite)
    if overwrite and os.name == "posix":
        assert stat.S_IMODE((vault / "n.md").stat().st_mode) == 0o640
    assert [p.name for p in vault.iterdir()] == ["n.md"]  # no temporary file is left


def test_the_old_mode_is_read_before_the_temporary_file_is_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "kept.md"
    target.write_text("old\n", encoding="utf-8")
    events: list[str] = []
    real_stat = os.stat

    def spy_stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        if str(path) == str(target):
            events.append("stat target")
        return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

    def spy_open(file: str, *args: object, **kwargs: object) -> object:
        if str(file).endswith(".tmp"):
            events.append("open temporary")
        return builtins.open(file, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(vault_target_guard.os, "stat", spy_stat)
    monkeypatch.setattr(vault_target_guard, "open", spy_open, raising=False)  # the module's own name for the builtin
    vault_target_guard.write_note(str(target), "a note")
    monkeypatch.undo()
    assert events == ["stat target", "open temporary"], events
    assert target.read_text(encoding="utf-8") == "a note"


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits")
def test_with_no_fchmod_the_mode_is_set_by_path_before_the_rename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "kept.md"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o604)
    seen: list[tuple[str, int]] = []
    real_chmod, real_replace = os.chmod, os.replace

    def spy_chmod(path: str, mode: int, **kwargs: object) -> None:
        seen.append((os.path.basename(str(path)), mode))
        real_chmod(path, mode, **kwargs)  # type: ignore[arg-type]

    def spy_replace(src: str, dst: str) -> None:
        seen.append(("replace", stat.S_IMODE(os.lstat(src).st_mode)))
        real_replace(src, dst)

    monkeypatch.delattr(os, "fchmod", raising=False)
    monkeypatch.setattr(vault_target_guard.os, "chmod", spy_chmod)
    monkeypatch.setattr(vault_target_guard.os, "replace", spy_replace)
    vault_target_guard.write_note(str(target), "a note")
    monkeypatch.undo()
    assert len(seen) == 2 and seen[0][0].endswith(".tmp") and seen[0][1] == 0o604 and seen[1] == ("replace", 0o604), seen
    assert stat.S_IMODE(target.stat().st_mode) == 0o604
