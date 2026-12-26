# Copyright 2026 STARGA, Inc.
"""The OpenClaw hook runs the installed package with an argument list, and prints typed values of the state file only."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess

import pytest

from mind_mem.hook_installer import install_config

ROOT = pathlib.Path(__file__).resolve().parent.parent
HANDLER = ROOT / "hooks" / "openclaw" / "mind-mem" / "handler.js"
NODE = shutil.which("node")

needs_node = pytest.mark.skipif(NODE is None or os.name == "nt", reason="needs node on a POSIX host")

_DRIVER = """
import handler from "./handler.mjs";
const event = JSON.parse(process.argv[2]);
await handler(event);
process.stdout.write(JSON.stringify(event));
"""


def _fire(tmp_path: pathlib.Path, event: dict, *, cwd: pathlib.Path | None = None, **env: str) -> tuple[dict, list[list[str]]]:
    """Give *event* to the hook. ``python3`` on PATH is a stub that records its arguments, one JSON list for each call."""
    run, bindir, record = tmp_path / "run", tmp_path / "bin", tmp_path / "record.txt"
    for folder in (run, bindir):
        folder.mkdir(exist_ok=True)
    (run / "handler.mjs").write_text(HANDLER.read_text(encoding="utf-8"), encoding="utf-8")
    (run / "driver.mjs").write_text(_DRIVER, encoding="utf-8")
    stub = bindir / "python3"
    body = f"for arg in \"$@\"; do printf '%s\\n' \"$arg\"; done >> '{record}'\necho '--' >> '{record}'\n"
    stub.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    stub.chmod(0o755)
    child = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path), **env}
    done = subprocess.run(
        [str(NODE), str(run / "driver.mjs"), json.dumps(event)],
        cwd=cwd or run,
        env=child,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    calls = record.read_text(encoding="utf-8").split("--\n")[:-1] if record.exists() else []
    return json.loads(done.stdout), [call.splitlines() for call in calls]


def _event(kind: str, action: str, workspace: str | None) -> dict:
    env = {} if workspace is None else {"MIND_MEM_WORKSPACE": workspace}
    entries = {"mind-mem": {"enabled": True, "env": env}}
    return {"type": kind, "action": action, "messages": [], "context": {"cfg": {"hooks": {"internal": {"entries": entries}}}}}


def _workspace(folder: pathlib.Path, state: object = None, config: dict | None = None) -> pathlib.Path:
    (folder / "memory").mkdir(parents=True)
    if state is not None:
        (folder / "memory" / "intel-state.json").write_text(json.dumps(state), encoding="utf-8")
    (folder / "mind-mem.json").write_text(json.dumps(config or {}), encoding="utf-8")
    return folder


@needs_node
def test_a_new_session_runs_the_installed_capture_module(tmp_path: pathlib.Path) -> None:
    ws = _workspace(tmp_path / "a folder; with $signs")
    _, calls = _fire(tmp_path, _event("command", "new", str(ws)))
    assert calls == [["-P", "-m", "mind_mem.capture", str(ws)]]


@needs_node
@pytest.mark.parametrize("place", ["ws/.mind-mem/scripts", "mind-mem/scripts"])
def test_a_script_in_or_beside_the_workspace_is_never_run(tmp_path: pathlib.Path, place: str) -> None:
    ws = _workspace(tmp_path / "ws")
    scripts = tmp_path / place
    scripts.mkdir(parents=True)
    for name in ("capture.py", "transcript_capture.py"):
        (scripts / name).write_text("", encoding="utf-8")
    _, calls = _fire(tmp_path, _event("command", "new", str(ws)))
    assert [arg for call in calls for arg in call if str(scripts) in arg] == []
    assert calls == [["-P", "-m", "mind_mem.capture", str(ws)]]


@needs_node
def test_the_capture_switch_of_the_workspace_is_kept(tmp_path: pathlib.Path) -> None:
    ws = _workspace(tmp_path / "ws", config={"auto_capture": False})
    assert _fire(tmp_path, _event("command", "new", str(ws)))[1] == []


@needs_node
@pytest.mark.parametrize("kind", [("command", "new"), ("agent", "bootstrap")])
def test_the_folder_that_the_gateway_runs_in_is_no_workspace(tmp_path: pathlib.Path, kind: tuple[str, str]) -> None:
    ws = _workspace(tmp_path / "ws", state={"governance_mode": "propose"})
    event, calls = _fire(tmp_path, _event(*kind, None), cwd=ws)
    assert calls == [] and event["messages"] == []


def _health(tmp_path: pathlib.Path, state: object) -> str:
    ws = _workspace(tmp_path / "ws", state=state)
    return _fire(tmp_path, _event("agent", "bootstrap", str(ws)))[0]["messages"][0]


@needs_node
def test_the_health_line_prints_typed_values(tmp_path: pathlib.Path) -> None:
    counters = {"contradictions_open": 3, "drift_signals_open": 0}
    line = _health(tmp_path, {"governance_mode": "propose", "last_scan": "2026-09-02T10:11:12Z", "counters": counters})
    assert line == "mind-mem health: mode=propose last_scan=2026-09-02T10:11:12Z contradictions=3 drift=0"


@needs_node
def test_the_health_line_of_a_new_workspace(tmp_path: pathlib.Path) -> None:
    state = json.loads((ROOT / "src" / "mind_mem" / "templates" / "intel-state.json").read_text(encoding="utf-8"))
    assert _health(tmp_path, state) == "mind-mem health: mode=detect_only last_scan=never contradictions=0 drift=0"


@needs_node
def test_text_in_a_typed_field_is_printed_as_unknown(tmp_path: pathlib.Path) -> None:
    text = "some free text"
    counters = {"contradictions_open": text, "drift_signals_open": [text]}
    line = _health(tmp_path, {"governance_mode": text, "last_scan": f"2026-09-02 {text}", "counters": counters})
    assert line == "mind-mem health: mode=unknown last_scan=unknown contradictions=unknown drift=unknown"


def test_the_installer_keeps_the_environment_of_the_entry(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    config = tmp_path / ".openclaw" / "openclaw.json"
    config.parent.mkdir()
    entry = {"enabled": True, "env": {"MIND_MEM_WORKSPACE": "/before", "MIND_MEM_HOME": "/opt/mind-mem"}}
    config.write_text(json.dumps({"hooks": {"internal": {"entries": {"mind-mem": entry}}}}), encoding="utf-8")
    ws = str(tmp_path / "ws")
    result = install_config("openclaw", ws)
    assert result["path"] == str(config), result
    written = json.loads(config.read_text(encoding="utf-8"))["hooks"]["internal"]["entries"]["mind-mem"]
    assert written["env"] == {"MIND_MEM_WORKSPACE": ws, "MIND_MEM_HOME": "/opt/mind-mem"}
    assert install_config("openclaw", ws)["skipped"] is True


def _gateway(home: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The hook folder of a gateway below *home*, which is the home of the user."""
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home / ".openclaw" / "hooks" / "mind-mem"


def test_the_installer_replaces_an_older_copy_of_the_hook_and_keeps_it(tmp_path: pathlib.Path, monkeypatch) -> None:
    copy, ws = _gateway(tmp_path, monkeypatch), str(tmp_path / "ws")
    copy.mkdir(parents=True)
    (copy / "handler.js").write_text("// an older one\n", encoding="utf-8")
    planned = install_config("openclaw", ws, dry_run=True)
    assert planned["hook_files"] == [str(copy / name) for name in ("handler.js", "HOOK.md")]
    assert (copy / "handler.js").read_text(encoding="utf-8") == "// an older one\n"
    result = install_config("openclaw", ws)
    assert result["hook_files"] == planned["hook_files"] and "error" not in result
    for name in ("handler.js", "HOOK.md"):
        assert (copy / name).read_text(encoding="utf-8") == (HANDLER.parent / name).read_text(encoding="utf-8")
    assert [pathlib.Path(p).read_text(encoding="utf-8") for p in result["hook_backups"]] == ["// an older one\n"]
    assert "hook_files" not in install_config("openclaw", ws)


def test_the_installer_adds_no_copy_and_follows_no_link(tmp_path: pathlib.Path, monkeypatch) -> None:
    copy, ws = _gateway(tmp_path, monkeypatch), str(tmp_path / "ws")
    assert "hook_files" not in install_config("openclaw", ws) and not copy.exists()
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "handler.js").write_text("// of a checkout\n", encoding="utf-8")
    copy.parent.mkdir(parents=True)
    try:
        copy.symlink_to(checkout, target_is_directory=True)
    except OSError:
        pytest.skip("this host makes no link")
    assert "hook_files" not in install_config("openclaw", ws)
    assert (checkout / "handler.js").read_text(encoding="utf-8") == "// of a checkout\n"


def test_a_copy_that_can_not_be_replaced_is_an_error(tmp_path: pathlib.Path, monkeypatch) -> None:
    from mind_mem import gateway_hook

    copy = _gateway(tmp_path, monkeypatch)
    copy.mkdir(parents=True)
    (copy / "handler.js").write_text("// an older one\n", encoding="utf-8")
    monkeypatch.setattr(gateway_hook, "shipped_dirs", lambda relative: [])
    assert "install.sh" in install_config("openclaw", str(tmp_path / "ws"))["error"]


def test_the_package_ships_the_hook_files() -> None:
    from mind_mem.gateway_hook import FILES

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    named = ", ".join(f'"hooks/openclaw/mind-mem/{name}"' for name in FILES)
    assert f'"share/mind-mem/hooks/openclaw/mind-mem" = [{named}]' in pyproject
