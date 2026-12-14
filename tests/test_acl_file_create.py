# Copyright 2026 STARGA, Inc.
"""``init_multi_agent_workspace`` creates the ACL file only when its path is free.

The text is written to a temp file and hard-linked into place, so a reader
never sees a torn (invalid) file and an entry that appears after any check is
kept. The file gets mode 0644: a server that runs under another account must
still read it, or every bound caller of that server would be denied.
"""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

import pytest

from mind_mem import acl_file
from mind_mem.namespaces import init_multi_agent_workspace

FOREIGN = '{"default_policy": "deny", "agents": {}}'


def _assert_created(ws: Path) -> None:
    loaded = acl_file.load_acl_file(str(ws))
    assert loaded.state is acl_file.AclState.VALID and "coder-1" in loaded.acl["agents"]
    assert not list(ws.glob(".mind-mem-acl-*"))
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(ws / acl_file.ACL_FILENAME).st_mode) == acl_file.ACL_FILE_MODE == 0o644


def test_init_links_a_complete_file_into_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    linked: list[str] = []
    real = os.link
    monkeypatch.setattr(acl_file.os, "link", lambda src, dst: (linked.append(str(dst)), real(src, dst))[1])
    old_umask = os.umask(0o077)
    try:
        result = init_multi_agent_workspace(str(tmp_path), ["coder-1"])
    finally:
        os.umask(old_umask)
    assert linked == [str(tmp_path / acl_file.ACL_FILENAME)]
    assert result["acl"] == str(tmp_path / acl_file.ACL_FILENAME)
    _assert_created(tmp_path)


def test_an_entry_created_after_the_check_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.link

    def race(src: str, dst: str) -> None:
        Path(dst).write_text(FOREIGN, encoding="utf-8")
        real(src, dst)

    monkeypatch.setattr(acl_file.os, "link", race)
    result = init_multi_agent_workspace(str(tmp_path), ["coder-1"])
    assert "acl" not in result
    assert (tmp_path / acl_file.ACL_FILENAME).read_text(encoding="utf-8") == FOREIGN
    assert not list(tmp_path.glob(".mind-mem-acl-*"))


@pytest.mark.parametrize("code", [errno.EPERM, errno.EOPNOTSUPP])
def test_no_hard_links_falls_back_to_an_exclusive_create(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    def refuse(src: str, dst: str) -> None:
        raise OSError(code, "no hard links")

    monkeypatch.setattr(acl_file.os, "link", refuse)
    old_umask = os.umask(0o077)
    try:
        assert init_multi_agent_workspace(str(tmp_path), ["coder-1"])["acl"]
    finally:
        os.umask(old_umask)
    _assert_created(tmp_path)
    assert acl_file.create_acl_file(str(tmp_path), {"agents": {}}) is False  # the fallback keeps an occupied path too
    assert "coder-1" in acl_file.load_acl_file(str(tmp_path)).acl["agents"]


def test_any_other_link_error_reaches_the_caller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(src: str, dst: str) -> None:
        raise OSError(errno.EIO, "disk error")

    monkeypatch.setattr(acl_file.os, "link", broken)
    with pytest.raises(OSError, match="disk error"):
        init_multi_agent_workspace(str(tmp_path), ["coder-1"])
    assert not os.path.lexists(tmp_path / acl_file.ACL_FILENAME)
    assert not list(tmp_path.glob(".mind-mem-acl-*"))
