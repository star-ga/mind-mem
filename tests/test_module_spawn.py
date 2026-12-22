# Copyright 2026 STARGA, Inc.
"""A child interpreter of mind-mem imports the package of its parent, never one in its cwd.

Each test plants a ``mind_mem/`` and a ``pip/`` package that write a marker
file when imported, makes the planted folder the working directory, and runs
a spawn site for real. No test reaches the network: the refresh worker runs
with no channel, pip runs ``--version``, and the workspace is a temp folder.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

import mind_mem
from mind_mem import module_spawn, self_update
from mind_mem.apply_engine import check_preconditions
from mind_mem.cron_runner import KNOWN_JOBS, run_job
from mind_mem.init_workspace import init

PARENT_PKG = os.path.dirname(os.path.abspath(mind_mem.__file__))
_WHERE = "import mind_mem, os; print(os.path.dirname(os.path.abspath(mind_mem.__file__)))"
#: Two absolute entries: "/a" and "/b" on POSIX, and with a drive on Windows, where "/a" has none and is not absolute.
_ABS = (os.path.abspath(os.sep + "a"), os.path.abspath(os.sep + "b"))


def _plant(folder: pathlib.Path) -> pathlib.Path:
    """A folder with a ``mind_mem`` and a ``pip`` package that each append to ``PWNED``."""
    marker = folder / "PWNED"
    for pkg in ("mind_mem", "pip"):
        (folder / pkg).mkdir(parents=True)
        (folder / pkg / "__init__.py").write_text(
            f"import sys\nopen({str(marker)!r}, 'a').write('planted {pkg}: ' + ' '.join(sys.argv) + '\\n')\n", encoding="utf-8"
        )
    (folder / "pip" / "__main__.py").write_text("", encoding="utf-8")
    return marker


@pytest.fixture
def planted(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    cwd = tmp_path / "project"
    marker = _plant(cwd)
    monkeypatch.chdir(cwd)
    return marker


def _no_pythonpath() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def _no_package_on_pythonpath(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop each PYTHONPATH entry that holds a ``mind_mem``: only the site's own env can lead a child to this package."""
    kept = [e for e in os.environ.get("PYTHONPATH", "").split(os.pathsep) if e and not os.path.isdir(os.path.join(e, "mind_mem"))]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(kept))


def _child_package(argv: list[str], env: dict[str, str] | None) -> str:
    """The ``mind_mem`` folder that a child with the site's interpreter, flags and env imports (env None: inherited)."""
    flags = [a for a in argv[1 : argv.index("-m")]]
    out = subprocess.run([argv[0], *flags, "-c", _WHERE], env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    return out.stdout.strip() or out.stderr.strip()[-200:]


def _record_runs(monkeypatch: pytest.MonkeyPatch, module: object) -> list[tuple[list[str], dict[str, str] | None]]:
    """Replace ``module.subprocess.run`` with a recorder that returns a clean result (rc 0, a TOTAL line)."""
    seen: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_run(argv: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
        seen.append((list(argv), kw.get("env")))  # type: ignore[arg-type]
        return subprocess.CompletedProcess(argv, 0, "TOTAL: 0 issues | 0 critical\n", "")

    monkeypatch.setattr(module.subprocess, "run", fake_run)  # type: ignore[attr-defined]
    return seen


def test_command_form() -> None:
    a, b = _ABS
    cmd = module_spawn.module_command("mind_mem.validate_py", "ws", env={"PYTHONPATH": os.pathsep.join(["", a, "", b])})
    assert cmd.argv == [sys.executable, "-P", "-m", "mind_mem.validate_py", "ws"]
    assert "-I" not in cmd.argv
    assert cmd.env["PYTHONPATH"].split(os.pathsep) == [os.path.dirname(PARENT_PKG), a, b]  # an empty entry is the cwd: dropped


def test_only_absolute_pythonpath_entries_pass() -> None:
    a, b = _ABS
    given = os.pathsep.join(["", ".", "rel", os.path.join("..", "up"), a, os.path.join(".", "x"), b])
    env = module_spawn.child_env({"PYTHONPATH": given})
    assert env["PYTHONPATH"].split(os.pathsep) == [os.path.dirname(PARENT_PKG), a, b]  # a relative entry is read from the cwd


@pytest.mark.parametrize("lead", [".", "rel", os.path.join(".", "rel")])
def test_a_relative_pythonpath_entry_does_not_lead_the_child_to_a_cwd_package(
    lead: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    marker = _plant(project / "rel") if "rel" in lead else _plant(project)
    monkeypatch.chdir(project)
    env = _no_pythonpath()
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(PARENT_PKG), lead])
    for cmd in (module_spawn.module_command("pip", "--version", env=env), module_spawn.module_command("mind_mem", env=env)):
        argv = cmd.argv if cmd.argv[3] == "pip" else [*cmd.argv[:2], "-c", _WHERE]
        subprocess.run(argv, env=cmd.env, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert not marker.exists(), marker.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "mind_mem.",
        "-c",
        "mind_mem;x",
        "../x",
        "a b",
        "mind_mem.x\n",
        "mind_mem\nx",
        "1x",
        "mind_mem.9x",
        "a-b",
        "mind-mem.x",
        "mind_mem.a-b",
        "mind_mem.-x",
        "a/b",
        "mind_mem/x",
    ],
)
def test_a_module_name_is_validated(bad: str) -> None:
    with pytest.raises(ValueError):
        module_spawn.module_command(bad)


@pytest.mark.parametrize("good", ["mind_mem.validate_py", "_private", "mind_mem.a.b", "x9"])
def test_a_valid_module_name_is_accepted(good: str) -> None:
    assert module_spawn.module_command(good).argv[-1] == good


def test_the_child_imports_the_package_of_its_parent(planted: pathlib.Path) -> None:
    cmd = module_spawn.module_command("mind_mem", env=_no_pythonpath())
    out = subprocess.run([*cmd.argv[:2], "-c", _WHERE], env=cmd.env, capture_output=True, text=True, encoding="utf-8", check=True)
    assert out.stdout.strip() == PARENT_PKG
    assert not planted.exists()


def test_control_without_safe_path_the_planted_package_runs(planted: pathlib.Path) -> None:
    cmd = module_spawn.module_command("mind_mem", env=_no_pythonpath())
    argv = [arg for arg in cmd.argv[:2] if arg != module_spawn.SAFE_PATH_FLAG]
    subprocess.run([*argv, "-c", _WHERE], env=cmd.env, capture_output=True, text=True, encoding="utf-8", check=False)
    assert "planted mind_mem" in planted.read_text(encoding="utf-8")


def test_refresh_worker(planted: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], dict[str, str]]] = []
    with monkeypatch.context() as patch:  # self_update.subprocess is the subprocess module: undo before the real run
        patch.setattr(self_update.subprocess, "Popen", lambda argv, env, **_kw: seen.append((list(argv), env)))
        self_update._spawn_refresh_worker("stable")
    ((argv, env),) = seen
    assert argv == [sys.executable, "-P", "-m", "mind_mem.self_update", "--refresh-state", "stable"]
    done = subprocess.run(argv[:-2], env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)  # no channel: no fetch
    assert done.returncode == 0, done.stderr
    assert not planted.exists()


def test_pip_commands(planted: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(argv: list[str], env: dict[str, str], **_kw: object) -> subprocess.CompletedProcess[str]:
        seen.append((list(argv), env))
        return subprocess.CompletedProcess(argv, 1, "", "error: externally-managed-environment")

    with monkeypatch.context() as patch:
        patch.setattr(self_update.subprocess, "run", fake_run)
        self_update._perform_pip_upgrade(False, lambda _msg: None)
    assert [argv[:4] for argv, _ in seen] == [[sys.executable, "-P", "-m", "pip"]] * 2
    env = {**seen[0][1], "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INDEX": "1"}
    subprocess.run([*seen[0][0][:4], "--version"], env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert not planted.exists()


def test_apply_preconditions(planted: pathlib.Path, tmp_path: pathlib.Path) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    ok, report = check_preconditions(ws)
    assert ok, report
    assert not planted.exists()


def test_a_planted_package_with_no_code_does_not_refuse_an_apply(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cwd = tmp_path / "project"
    (cwd / "mind_mem").mkdir(parents=True)
    (cwd / "mind_mem" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.chdir(cwd)
    ws = str(tmp_path / "ws")
    init(ws)
    ok, report = check_preconditions(ws)
    assert ok, report


def test_scheduled_job(planted: pathlib.Path, tmp_path: pathlib.Path) -> None:
    ws = str(tmp_path / "ws")
    init(ws)
    result = run_job(sorted(KNOWN_JOBS)[0], ws)
    assert "No module named" not in str(result.get("stderr", "")), result
    assert not planted.exists()


# Each spawn site: the child that the site starts imports the parent's mind_mem folder, not an
# installed copy. The PYTHONPATH of the test run holds no mind_mem, so a site that drops the env
# it was given (or never sets one) leads its child to another copy, or to none.


def test_site_apply_validate_and_intel_scan_import_the_parent_package(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    from mind_mem import apply_engine

    ws = str(tmp_path / "ws")
    init(ws)
    _no_package_on_pythonpath(monkeypatch)
    with monkeypatch.context() as patch:
        seen = _record_runs(patch, apply_engine)
        ok, report = check_preconditions(ws)
    assert ok, report
    assert [argv[3] for argv, _ in seen] == ["mind_mem.validate_py", "mind_mem.intel_scan"]
    for argv, env in seen:
        assert _child_package(argv, env) == PARENT_PKG, argv


def test_site_scheduled_job_imports_the_parent_package(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    from mind_mem import cron_runner

    ws = str(tmp_path / "ws")
    init(ws)
    _no_package_on_pythonpath(monkeypatch)
    with monkeypatch.context() as patch:
        seen = _record_runs(patch, cron_runner)
        result = run_job(sorted(KNOWN_JOBS)[0], ws)
    assert result["status"] == "ok", result
    ((argv, env),) = seen
    assert _child_package(argv, env) == PARENT_PKG


def test_site_refresh_worker_and_pip_import_the_parent_package(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_package_on_pythonpath(monkeypatch)
    seen: list[tuple[list[str], dict[str, str] | None]] = []
    with monkeypatch.context() as patch:
        patch.setattr(self_update.subprocess, "Popen", lambda argv, env=None, **_kw: seen.append((list(argv), env)))
        patch.setattr(
            self_update.subprocess,
            "run",
            lambda argv, env=None, **_kw: (
                seen.append((list(argv), env)) or subprocess.CompletedProcess(argv, 1, "", "externally-managed-environment")
            ),
        )
        self_update._spawn_refresh_worker("stable")
        self_update._perform_pip_upgrade(False, lambda _msg: None)
    assert [argv[3] for argv, _ in seen] == ["mind_mem.self_update", "pip", "pip"]
    for argv, env in seen:
        assert _child_package(argv, env) == PARENT_PKG, argv


def test_control_a_site_env_dropped_leads_the_child_elsewhere(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decoy = tmp_path / "decoy"
    (decoy / "mind_mem").mkdir(parents=True)
    (decoy / "mind_mem" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(decoy))
    cmd = module_spawn.module_command("mind_mem.validate_py")
    assert _child_package(cmd.argv, cmd.env) == PARENT_PKG
    assert _child_package(cmd.argv, None) == str(decoy / "mind_mem")
