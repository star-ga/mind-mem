# Copyright 2026 STARGA, Inc.
"""Folders of the store are 0700 and its files 0600, whatever the umask of the process is."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
from pathlib import Path

import pytest
from test_apply_rollback_rows import _apply, _propose_mode, _seed, _stage

from mind_mem import mm_cli
from mind_mem.capture import append_signals
from mind_mem.category_distiller import CategoryDistiller
from mind_mem.init_workspace import init
from mind_mem.sqlite_index import build_index

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no group and other mode bits")


@pytest.fixture
def open_umask():
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


@pytest.fixture
def places(tmp_path, monkeypatch, open_umask):
    """A project folder that the user made, and an empty home."""
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()
    (project / "src").mkdir()
    (project / "README.md").write_text("the user's own file\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(project))
    return project, home


def _mm(*argv: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = mm_cli.main(list(argv))
        except SystemExit as exc:
            code = exc.code
    assert code in (0, None), f"mm {' '.join(argv)} -> {code}: {out.getvalue()}"
    return out.getvalue()


def _wide(root: Path, users_own: frozenset[str] = frozenset()) -> list[str]:
    """Every entry below *root* that a second account may use, without the entries of the user."""
    found = []
    for folder, subfolders, files in os.walk(root):
        for name in subfolders + files:
            path = os.path.join(folder, name)
            rel = os.path.relpath(path, root)
            mode = os.lstat(path).st_mode
            if rel not in users_own and not stat.S_ISLNK(mode) and mode & 0o077:
                found.append(f"{stat.S_IMODE(mode):o} {rel}")
    return sorted(found)


_USERS_OWN = frozenset({"src", "README.md"})
_SIGNAL = {"line": 1, "type": "decision", "text": "we use X for Y", "pattern": "p", "confidence": "high", "priority": "P1", "structure": {}}


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_init_index_recall_and_config_set_leave_nothing_open(places) -> None:
    project, home = places
    init(str(project))
    _propose_mode(str(project))
    _seed(str(project), [("D-20261201-001", "The alpha service uses plan 1.")])
    build_index(str(project))
    assert "D-20261201-001" in _mm("recall", "alpha service plan")
    _mm("config", "set", "auto_recall", "true")

    assert (project / ".mind-mem-index" / "recall.db").is_file()  # the control of the walk below
    assert _wide(project, _USERS_OWN) == []
    assert _wide(home) == []
    # The folder of the user keeps the mode the user gave it, and so does what the user put into it.
    assert _mode(project) == 0o755
    assert _mode(project / "src") == 0o755
    assert _mode(project / "README.md") == 0o644


def test_a_broad_run_of_the_commands_leaves_nothing_open(places) -> None:
    project, home = places
    ws = str(project)
    init(ws)
    _propose_mode(ws)
    _seed(ws, [("D-20261201-001", "The alpha service uses plan 1."), ("D-20261201-002", "The bravo service uses plan 2.")])
    _mm("index")
    _mm("recall", "alpha service")
    _mm("context", "alpha service")
    proposal_id, _ = _stage(ws, "D-20261201-001", "alpha")
    ok, message = _apply(ws, proposal_id)
    assert ok, message
    _scan(ws)
    _mm("index")
    _mm("tool-run", "--", sys.executable, "-c", "print('hello from a tool')")
    _mm("status")
    _mm("doctor")

    assert _wide(project, _USERS_OWN) == []
    assert _wide(home) == []


def _scan(ws: str) -> None:
    from mind_mem import intel_scan

    before = sys.argv
    sys.argv = ["intel_scan", ws]
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with contextlib.suppress(SystemExit):
                intel_scan.main()
    finally:
        sys.argv = before


def test_a_config_with_a_password_stays_closed_after_config_set(places) -> None:
    project, _home = places
    init(str(project))
    (project / "mind-mem.json").chmod(0o600)
    _mm("config", "set", "auto_recall", "true")
    assert _mode(project / "mind-mem.json") == 0o600


def test_a_new_workspace_folder_is_for_its_owner_and_the_whole_path_to_it(places, tmp_path) -> None:
    init(str(tmp_path / "new" / "ws"))
    assert _mode(tmp_path / "new" / "ws") == 0o700 and _mode(tmp_path / "new") == 0o700
    assert os.access(tmp_path / "new" / "ws" / "maintenance" / "validate.sh", os.X_OK)


#: Invented values with the shape of a real one.
_KEY = "sk-ant-" + "api03-" + "Q7" * 20
_PASSWORD = "hunter" + "2-invented"


def test_the_store_of_tool_outputs_is_closed_and_holds_no_key(places, monkeypatch) -> None:
    project, home = places
    monkeypatch.chdir(home)  # with no MIND_MEM_WORKSPACE the folder of the test run would be asked about
    code = f"print('key {_KEY}'); print('password={_PASSWORD}'); print('the build passed')"
    for workspace in (str(project), ""):
        monkeypatch.setenv("MIND_MEM_WORKSPACE", workspace)
        store = Path(workspace or home / ".mind-mem") / "tool_outputs.db"
        if workspace:  # a file that an earlier version made
            store.touch(mode=0o644)
        printed = _mm("tool-run", "--", sys.executable, "-c", code)
        handle = printed.split("handle=")[1].split()[0]
        recalled = _mm("tool-recall", handle)
        assert "the build passed" in recalled and "[REDACTED]" in recalled
        assert _KEY not in printed + recalled and _PASSWORD not in printed + recalled
        assert _KEY.encode() not in store.read_bytes() and _PASSWORD.encode() not in store.read_bytes()
        assert _mode(store) == 0o600
    assert _mode(home / ".mind-mem") == 0o700


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_an_old_store_of_tool_outputs_that_cannot_be_closed_is_read(places, monkeypatch) -> None:
    from mind_mem.tool_output import store

    project, _home = places
    handle = _mm("tool-run", "--", sys.executable, "-c", "print('the build passed')").split("handle=")[1].split()[0]
    (project / "tool_outputs.db").chmod(0o666)

    def refuses(*_args: object, **_more: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(store.os, "chmod", refuses)
    assert "the build passed" in _mm("tool-recall", handle)


def _doctor() -> dict:
    report = _mm("doctor")
    return json.loads(report[report.index("{") : report.rindex("}") + 1])


def _mode_action(report: dict) -> dict:
    return next((action["file_modes"] for action in report["actions"] if "file_modes" in action), {})


def test_doctor_closes_what_an_earlier_version_left_open_and_says_so(places, tmp_path) -> None:
    project, _home = places
    init(str(project))
    build_index(str(project))
    outside = tmp_path / "outside.md"
    outside.write_text("the user's own file\n", encoding="utf-8")
    (project / "decisions" / "linked.md").symlink_to(outside)
    for path in (project / ".mind-mem-index", project / "memory"):
        path.chmod(0o755)
    for path in (project / ".mind-mem-index" / "recall.db", project / "mind-mem.json", project / "decisions" / "DECISIONS.md"):
        path.chmod(0o644)
    _mm("index")
    (project / "index.md").chmod(0o644)  # written by `mm index`
    (project / "categories").mkdir(mode=0o755)
    (project / "trajectories").mkdir(mode=0o755)
    for name in ("categories/architecture.md", "index.db", "trajectories/T.md"):
        (project / name).write_text("text of a block\n", encoding="utf-8")
    (tmp_path / "frames").mkdir()
    (project / "agents").rmdir() if (project / "agents").is_dir() else None
    (project / "agents").symlink_to(tmp_path / "frames")
    (project / "log.md").unlink()
    (project / "log.md").write_text("the user's own log\n", encoding="utf-8")
    (project / "tasks").chmod(0o770)  # shared with a group, on purpose
    (project / "tasks" / "TASKS.md").chmod(0o660)

    action = _mode_action(_doctor())

    assert action["links_not_followed"] == ["agents"]
    assert _mode(project / "categories") == 0o700 and _mode(project / "categories" / "architecture.md") == 0o600
    assert _mode(project / "index.db") == 0o600
    assert _mode(project / "trajectories" / "T.md") == 0o600
    assert action["closed"] == 11 and action["open_to_their_group"] == 2 and "chmod" in action["to_share"]
    assert _mode(project / ".mind-mem-index") == _mode(project / "memory") == 0o700
    assert _mode(project / ".mind-mem-index" / "recall.db") == _mode(project / "mind-mem.json") == _mode(project / "index.md") == 0o600
    assert _mode(project / "log.md") == 0o644
    assert _mode(project / "tasks") == 0o770 and _mode(project / "tasks" / "TASKS.md") == 0o660
    assert _mode(project) == 0o755 and _mode(project / "README.md") == 0o644 and _mode(outside) == 0o644
    assert set(_mode_action(_doctor())) <= {"links_not_followed", "links_advice", "open_to_their_group"}


def _share(project: Path) -> None:
    """What ``to_share`` in the report of ``mm doctor`` says."""
    for folder, subfolders, files in os.walk(project):
        for name in subfolders + files:
            path = Path(folder, name)
            mode = stat.S_IMODE(path.lstat().st_mode)
            path.chmod((mode | 0o060 | (0o010 if path.is_dir() else 0)) & 0o770)


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_a_store_that_is_shared_with_a_group_stays_shared(places) -> None:
    project, _home = places
    init(str(project))
    _share(project)
    path = project / "decisions" / "DECISIONS.md"
    path.write_text(f"{path.read_text(encoding='utf-8')}\n[D-20260101-001]\nDate: 2026-01-01\nStatement: api design\n", encoding="utf-8")
    build_index(str(project))
    append_signals(str(project), [_SIGNAL], "2026-01-02")
    CategoryDistiller().distill(str(project))
    _mm("index")
    closed = [
        str(entry.relative_to(project))
        for entry in project.rglob("*")
        if entry.relative_to(project).parts[0] not in _USERS_OWN and stat.S_IMODE(entry.lstat().st_mode) & 0o047 != 0o040
    ]
    assert closed == [] and (project / "categories").is_dir()


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_the_mode_of_the_folder_of_the_user_shares_nothing(places) -> None:
    project, home = places
    project.chmod(0o770)
    home.chmod(0o750)
    init(str(project))
    build_index(str(project))
    _mm("index")
    assert _wide(project, _USERS_OWN) == [] and _wide(home) == []


def test_doctor_changes_no_mode_in_a_folder_that_is_no_workspace(places) -> None:
    project, _home = places
    (project / "tasks").mkdir()
    (project / "tasks" / "notes.txt").write_text("plain\n", encoding="utf-8")
    assert _mode_action(_doctor()) == {}
    assert _mode(project / "tasks" / "notes.txt") == 0o644
