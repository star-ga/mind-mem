# Copyright 2026 STARGA, Inc.
"""``MIND_MEM_CONFIG`` names no usable config: nothing works in silence with every feature switch off.

The switches that protect data (redaction, the tenant key, provenance) read as off with such a variable. A server and a
command refuse the start, ``mind-mem-init`` warns, and ``mm doctor`` reports a failed check.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mind_mem import mm_cli
from mind_mem.init_workspace import init
from mind_mem.v4 import config_variable, feature_flags

STATES = ("missing", "folder", "unreadable", "invalid", "no-object")
FAULTS = dict(zip(STATES, ("does not exist", "is a folder", "cannot be read", "holds no valid JSON", "holds no JSON object")))


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = str(tmp_path / "ws")
    init(root)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", root)
    monkeypatch.delenv("MIND_MEM_CONFIG", raising=False)
    monkeypatch.chdir(root)
    return root


def _set(state: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    named = tmp_path / "named" / "mind-mem.json"
    named.parent.mkdir()
    if state == "folder":
        named.mkdir()
    elif state != "missing":
        named.write_text({"invalid": '{"v4": ', "no-object": "[1]"}.get(state, "{}"), encoding="utf-8")
    if state == "unreadable":
        real = config_variable.read_text

        def refused(path: Any, **kw: Any) -> str:
            if str(path) == str(named):
                raise PermissionError(13, "Permission denied")
            return real(path, **kw)

        monkeypatch.setattr(config_variable, "read_text", refused)
        monkeypatch.setattr(feature_flags, "read_text", refused)
    monkeypatch.setenv("MIND_MEM_CONFIG", str(named))
    return str(named)


def _script(module: str, *argv: str) -> Callable[[pytest.MonkeyPatch], object]:
    def run(monkeypatch: pytest.MonkeyPatch) -> object:
        monkeypatch.setattr(sys, "argv", [module, *argv])
        return sys.modules[module].main() if module in sys.modules else __import__(module, fromlist=["main"]).main()

    return run


#: Each command starts here; none of them may get as far as its work (a server would block the test).
COMMANDS: dict[str, Callable[[pytest.MonkeyPatch], object]] = {
    "mm recall": lambda _m: mm_cli.main(["recall", "x"]),
    "mm serve": lambda _m: mm_cli.main(["serve", "--allow-unauthenticated-localhost"]),
    "mm http-serve": lambda _m: mm_cli.main(["http-serve", "--allow-unauthenticated-localhost"]),
    "mind-mem-recall": _script("mind_mem.recall", "--query", "x"),
    "mind-mem-scan": _script("mind_mem.intel_scan", "."),
    "mind-mem-validate": _script("mind_mem.validate_py", "."),
    "mind-mem-migrate": _script("mind_mem.schema_version", "."),
}


def _stop(*_a: Any, **_k: Any) -> None:
    raise AssertionError("the entry went on with every switch off")


@pytest.fixture
def no_work(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mind_mem.http_transport.build_handler", _stop)
    monkeypatch.setattr(mm_cli, "_cmd_serve", _stop)


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("entry", COMMANDS)
def test_a_command_refuses(
    entry: str, state: str, ws: str, no_work: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    named = _set(state, tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as stopped:
        COMMANDS[entry](monkeypatch)
    err = capsys.readouterr().err
    assert stopped.value.code == 1
    assert err.startswith("ERROR: MIND_MEM_CONFIG names ") and FAULTS[state] in err and repr(named) in err, err
    assert "Traceback" not in err


@pytest.mark.parametrize("state", STATES)
def test_the_mcp_server_refuses(state: str, ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    pytest.importorskip("fastmcp")
    from mind_mem.mcp import server

    monkeypatch.setattr(server.mcp, "run", _stop, raising=False)
    monkeypatch.setattr(sys, "argv", ["mind-mem-mcp"])
    _set(state, tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as stopped:
        server.main()
    out = capsys.readouterr()
    assert stopped.value.code == 1 and FAULTS[state] in out.err
    assert out.out == ""  # stdout is the protocol of the stdio transport


@pytest.mark.parametrize("state", STATES)
def test_the_http_transport_that_code_starts_refuses(
    state: str, ws: str, no_work: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem.http_transport import serve_http

    _set(state, tmp_path, monkeypatch)
    with pytest.raises(config_variable.ConfigVariableError, match=FAULTS[state]):
        serve_http(ws, port=0, allow_unauthenticated_localhost=True)


@pytest.mark.parametrize("state", STATES)
def test_the_rest_application_and_the_grpc_server_refuse(state: str, ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from mind_mem.api import grpc_server
    from mind_mem.api.rest import create_app

    monkeypatch.setattr(grpc_server, "_build_servicer", _stop)
    _set(state, tmp_path, monkeypatch)
    for start in (grpc_server.serve, lambda: create_app(ws)):
        with pytest.raises(config_variable.ConfigVariableError, match=FAULTS[state]):
            start()


def _doctor(capsys: pytest.CaptureFixture[str], *flags: str) -> tuple[int, dict[str, Any]]:
    capsys.readouterr()
    code = mm_cli.main(["doctor", *flags])
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("flags", [(), ("--migrate-recall-log",)], ids=["plain", "migrate"])
@pytest.mark.parametrize("state", STATES)
def test_the_doctor_reports_a_failed_check(
    state: str, flags: tuple[str, ...], ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    named = _set(state, tmp_path, monkeypatch)
    code, report = _doctor(capsys, *flags)
    check = report["config_variable"]
    assert code != 0 and "config_variable" in report["failed_checks"]
    assert (check["ok"], check["variable"]) == (False, "MIND_MEM_CONFIG")
    assert FAULTS[state] in check["error"] and repr(named) in check["error"]


@pytest.mark.parametrize("state", STATES)
def test_the_vocabulary_check_then_runs_on_the_config_of_the_workspace(
    state: str, ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = Path(ws, "mind-mem.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    config |= {"v4": {"vocabulary": {"enabled": True}}, "vocabularies": {"Status": "not a declaration"}}
    path.write_text(json.dumps(config), encoding="utf-8")
    _set(state, tmp_path, monkeypatch)
    _code, report = _doctor(capsys)
    assert report["vocabularies"]["ok"] is False and "vocabularies" in report["failed_checks"]


@pytest.mark.parametrize("value", ["", "usable"])
def test_an_empty_variable_and_a_usable_file_change_nothing(
    value: str, ws: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MIND_MEM_CONFIG", value and str(Path(ws, "mind-mem.json")))
    assert config_variable.problem() == ""
    _code, report = _doctor(capsys)
    assert "config_variable" not in report and "config_variable" not in report.get("failed_checks", [])
    assert mm_cli.main(["recall", "x"]) == 0
    assert "MIND_MEM_CONFIG" not in capsys.readouterr().err


def test_init_warns_and_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem import init_workspace

    target = tmp_path / "new"
    monkeypatch.setenv("MIND_MEM_CONFIG", str(target / "mind-mem.json"))
    assert not init_workspace.main([str(target)])
    assert capsys.readouterr().err.startswith("WARNING: MIND_MEM_CONFIG names ")
    assert config_variable.problem() == ""  # the command made the file that the variable names


def test_a_verb_that_reads_no_switch_still_runs(ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set("missing", tmp_path, monkeypatch)
    assert mm_cli.main(["detect"]) == 0


@pytest.mark.parametrize("state", STATES)
def test_code_that_reads_a_switch_gets_the_warning_and_the_right_error(
    state: str, ws: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: list[str] = []
    monkeypatch.setattr(feature_flags._log, "warning", lambda event, **_kw: said.append(event))
    monkeypatch.setattr(feature_flags, "_last_config_warning", None)
    _set(state, tmp_path, monkeypatch)
    assert feature_flags.is_enabled("lint") is False and feature_flags.is_enabled("lint") is False
    assert said == ["v4_config_unreadable"]
    with pytest.raises(feature_flags.FeatureDisabledError, match="could not be read"):
        feature_flags.require_enabled("lint")
