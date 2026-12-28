# Copyright 2026 STARGA, Inc.
"""A caller over HTTP names only the folders that the operator opened, for the arch tools and for signing. The local client names any."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from mind_mem.audit_context import bind_current_agent
from mind_mem.init_workspace import init
from mind_mem.mcp.infra import anon_http, local_door
from mind_mem.mcp.tools import arch_mind, model


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "ws"
    init(str(root))
    for folder in ("open", "other"):
        (tmp_path / folder / "model").mkdir(parents=True)
        (tmp_path / folder / "model" / "w.bin").write_bytes(b"x" * 64)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    for name in ("MIND_MEM_ARCH_ALLOWLIST", "MIND_MEM_ARCH_ALLOW_ANY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(arch_mind, "_run", lambda args, **_: {"ok": True, "args": args})
    yield root


def _remote(call: Callable[[], Any]) -> Any:
    with bind_current_agent("mind-mem-admin"):
        return call()


def _arch_calls(folder: Path) -> dict[str, Callable[[], Any]]:
    repo, file = str(folder), str(folder / "f.json")
    return {
        "arch_baseline": lambda: arch_mind.arch_baseline(repo, file),
        "arch_delta": lambda: arch_mind.arch_delta(repo, file, file),
        "arch_history": lambda: arch_mind.arch_history(repo),
        "arch_check_rules": lambda: arch_mind.arch_check_rules(repo, file, rules=file),
        "arch_session_start": lambda: arch_mind.arch_session_start(repo, file, "a", "c"),
        "arch_session_end": lambda: arch_mind.arch_session_end(repo, file),
        "arch_metric_explain": lambda: arch_mind.arch_metric_explain("depth_q16", file),
    }


TOOLS = sorted(_arch_calls(Path("x")))


@pytest.mark.parametrize("tool", TOOLS)
def test_an_arch_tool_takes_a_path_of_the_list_only(ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str) -> None:
    monkeypatch.setattr(arch_mind, "_run", lambda args, **_: {"ok": False, "args": args})
    with pytest.raises(arch_mind.ArchMindError, match="MIND_MEM_ARCH_ALLOWLIST"):
        _remote(_arch_calls(tmp_path / "open")[tool])
    monkeypatch.setenv("MIND_MEM_ARCH_ALLOWLIST", os.pathsep.join([str(tmp_path / "open"), str(tmp_path / "none")]))
    assert _remote(_arch_calls(tmp_path / "open")[tool])["args"]
    with pytest.raises(arch_mind.ArchMindError, match="MIND_MEM_ARCH_ALLOWLIST") as caught:
        _remote(_arch_calls(tmp_path / "other")[tool])
    assert str(tmp_path) not in str(caught.value)
    monkeypatch.setenv("MIND_MEM_ARCH_ALLOW_ANY", "true")
    assert _remote(_arch_calls(tmp_path / "other")[tool])["args"]


@pytest.mark.parametrize("argument", [1, 2, 3])
def test_each_path_argument_is_asked(ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argument: int) -> None:
    monkeypatch.setenv("MIND_MEM_ARCH_ALLOWLIST", str(tmp_path / "open"))
    given = [str(tmp_path / ("other" if number == argument else "open") / "f") for number in (1, 2, 3)]
    for call in (lambda: arch_mind.arch_delta(*given), lambda: arch_mind.arch_check_rules(given[0], given[1], rules=given[2])):
        with pytest.raises(arch_mind.ArchMindError, match="MIND_MEM_ARCH_ALLOWLIST"):
            _remote(call)


@pytest.mark.skipif(os.name == "nt", reason="a link needs a right that a test user does not have there")
def test_a_link_leads_to_no_other_folder(ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ARCH_ALLOWLIST", str(tmp_path / "open"))
    (tmp_path / "open" / ".arch-mind").symlink_to(tmp_path / "other")
    with pytest.raises(arch_mind.ArchMindError, match="MIND_MEM_ARCH_ALLOWLIST"):
        _remote(lambda: arch_mind.arch_baseline(str(tmp_path / "open"), str(tmp_path / "open" / "f.json")))


def _opened(ws: Path, folder: Path) -> None:
    path = ws / "mind-mem.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["model_dirs"] = [str(folder)]
    path.write_text(json.dumps(config), encoding="utf-8")


def _sign(checkpoint: Path, **key: str) -> dict[str, Any]:
    return dict(json.loads(model.sign_model_tool(str(checkpoint), **key)))


def test_signing_over_http_takes_a_folder_of_the_operator_only(ws: Path, tmp_path: Path) -> None:
    pytest.importorskip("cryptography")
    good, other = tmp_path / "open", tmp_path / "other"
    refused = _remote(lambda: _sign(good / "model", generate_key_prefix=str(good / "key")))
    assert refused["ok"] is False and "model_dirs" in refused["error"] and str(tmp_path) not in refused["error"]
    _opened(ws, good)
    for checkpoint, prefix in ((other / "model", good / "key"), (good / "model", other / "key")):
        assert "model_dirs" in _remote(lambda c=checkpoint, p=prefix: _sign(c, generate_key_prefix=str(p)))["error"]
    assert sorted(path.name for path in other.rglob("*")) == ["model", "w.bin"] and not list(good.glob("key*"))
    assert _remote(lambda: _sign(good / "model", generate_key_prefix=str(good / "key")))["ok"] is True
    (other / "key.key.json").write_bytes((good / "key.key.json").read_bytes())
    there = _remote(lambda: _sign(good / "model", key_file=str(other / "key.key.json")))["error"]
    absent = _remote(lambda: _sign(good / "model", key_file=str(other / "absent.key.json")))["error"]
    assert there == absent and "model_dirs" in there  # the answer does not say which files are there


def test_the_local_client_names_any_path_as_before(ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("cryptography")
    other = tmp_path / "other"
    assert arch_mind.arch_history(str(other))["ok"]
    assert _sign(other / "model", generate_key_prefix=str(other / "key"))["ok"] is True
    monkeypatch.setattr(local_door, "_local", True)
    assert _remote(lambda: arch_mind.arch_history(str(other)))["ok"]


def test_a_caller_with_no_token_is_one_over_the_network(ws: Path, tmp_path: Path) -> None:
    with anon_http.serving(anonymous=True):
        with pytest.raises(arch_mind.ArchMindError, match="MIND_MEM_ARCH_ALLOWLIST"):
            arch_mind.arch_history(str(tmp_path / "other"))
        assert "model_dirs" in _sign(tmp_path / "other" / "model", generate_key_prefix=str(tmp_path / "other" / "key"))["error"]
