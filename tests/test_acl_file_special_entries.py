# Copyright 2026 STARGA, Inc.
"""The ACL path holds something that is no regular file, or the workspace root is read-only."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from _platform_compat import is_root

from mind_mem.acl_file import ACL_FILENAME, AclState, create_acl_file, load_acl_file
from mind_mem.namespaces import init_multi_agent_workspace

_LOAD = (
    "import sys; from mind_mem.acl_file import load_acl_file; r = load_acl_file(sys.argv[1]); print(r.state.value, r.acl['default_policy'])"
)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are a POSIX feature")
@pytest.mark.parametrize("linked", [False, True])
def test_a_named_pipe_at_the_acl_path_is_invalid_and_never_waited_on(tmp_path: Path, linked: bool) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    pipe = tmp_path / "pipe" if linked else ws / ACL_FILENAME
    os.mkfifo(pipe)
    if linked:
        (ws / ACL_FILENAME).symlink_to(pipe)
    argv = [sys.executable, "-c", _LOAD, str(ws)]
    done = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.stdout.split() == ["invalid", "deny"], done.stderr


@pytest.mark.skipif(not os.path.exists("/dev/null"), reason="needs a character device")
def test_a_device_at_the_acl_path_is_refused_as_no_regular_file(tmp_path: Path) -> None:
    (tmp_path / ACL_FILENAME).symlink_to("/dev/null")
    loaded = load_acl_file(str(tmp_path))
    assert loaded.state is AclState.INVALID and loaded.reason == "unreadable: OSError"


def test_a_link_to_a_regular_acl_file_is_still_read(tmp_path: Path) -> None:
    (tmp_path / "real.json").write_text('{"default_policy": "deny", "agents": {}}', encoding="utf-8")
    try:
        (tmp_path / ACL_FILENAME).symlink_to(tmp_path / "real.json")
    except OSError:
        pytest.skip("this platform refuses the link")
    assert load_acl_file(str(tmp_path)).state is AclState.VALID


@pytest.mark.skipif(os.name != "posix" or is_root(), reason="needs a directory mode that stops this user")
def test_a_second_init_of_a_read_only_root_changes_nothing_and_passes(tmp_path: Path) -> None:
    init_multi_agent_workspace(str(tmp_path))
    before = sorted(p.name for p in tmp_path.iterdir())
    tmp_path.chmod(0o555)
    try:
        init_multi_agent_workspace(str(tmp_path))
        assert sorted(p.name for p in tmp_path.iterdir()) == before
    finally:
        tmp_path.chmod(0o755)


@pytest.mark.skipif(os.name != "posix" or is_root(), reason="needs a directory mode that stops this user")
def test_a_read_only_root_with_no_acl_file_still_fails(tmp_path: Path) -> None:
    tmp_path.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            create_acl_file(str(tmp_path), {"agents": {}})
    finally:
        tmp_path.chmod(0o755)
