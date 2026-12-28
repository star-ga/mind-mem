# Copyright 2026 STARGA, Inc.
"""``v4.redaction`` at the writer of signals, in a settings file that does not parse, in the cache, the ledger and field names."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mind_mem.init_workspace import init

MAIL = "somebody.made@mail.example"
SIGNAL = {"line": 1, "type": "decision", "text": f"ask {MAIL} for the gauge", "pattern": "p", "confidence": "high", "priority": "P1"}
PLAIN = {**SIGNAL, "text": "we decided to use the frost gauge"}
_opened: list[str] | None = None


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "ws"
    init(str(root))
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return root


def _policy(ws: Path, section: Any) -> None:
    path = ws / "mind-mem.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["v4"] = {**config.get("v4", {}), "redaction": section}
    path.write_text(json.dumps(config), encoding="utf-8")


def _held(ws: Path) -> list[str]:
    return [p.name for p in ws.rglob("*") if p.is_file() and MAIL.encode() in p.read_bytes()]


@pytest.mark.parametrize("mode,landed", [("redact", 2), ("reject", 1), ("nonsense", 0)])
def test_the_writer_of_signals_holds_the_policy_and_says_what_it_left_out(ws: Path, capsys, mode: str, landed: int) -> None:
    from mind_mem.capture import append_signals

    _policy(ws, {"enabled": True, "mode": mode})
    assert append_signals(str(ws), [SIGNAL, PLAIN], "2026-12-28") == landed
    assert _held(ws) == []
    said = capsys.readouterr().err
    assert (f"{2 - landed} signal(s) left out" in said) is (landed < 2) and MAIL not in said


def test_with_no_policy_the_signals_land_as_they_are(ws: Path) -> None:
    from mind_mem.capture import append_signals

    assert append_signals(str(ws), [SIGNAL, PLAIN], "2026-12-28") == 2 and _held(ws)


def _broken(ws: Path, how: str) -> None:
    path = ws / "mind-mem.json"
    text = path.read_text(encoding="utf-8")
    forms = {"a comma too many": text.rstrip()[:-1] + ",}", "cut": text[: len(text) // 2], "empty": "", "a list": "[]"}
    if how == "v4 is a list":
        forms[how] = json.dumps({**json.loads(text), "v4": []})
    if how == "not readable":
        path.chmod(0)
        return
    path.write_text(forms[how], encoding="utf-8")


@pytest.mark.parametrize("how", ["a comma too many", "cut", "empty", "a list", "v4 is a list", "not readable"])
def test_settings_that_nobody_can_read_are_a_malformed_policy(ws: Path, how: str) -> None:
    from mind_mem.mcp.tools.graph import propose_edge
    from mind_mem.mcp.tools.recall import recall
    from mind_mem.mcp.tools.signal import observe_signal

    if how == "not readable" and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("this user reads every file")
    before = (ws / "mind-mem.json").read_text(encoding="utf-8")
    _broken(ws, how)
    calls = [
        lambda: observe_signal("s", "the frost gauge note", "the frost gauge note now"),
        lambda: propose_edge("a", "cites", "b", "D-1"),
    ]
    for call in calls:
        assert "compliance_config_invalid" in call()
    assert "compliance_config_invalid" not in recall("frost gauge")  # a look goes on
    (ws / "mind-mem.json").chmod(0o600)
    (ws / "mind-mem.json").write_text(before, encoding="utf-8")  # the repair is an editor
    for call in calls:
        assert "compliance_config_invalid" not in call()


def test_no_settings_file_is_no_policy_and_a_mark_at_the_start_is_read(ws: Path) -> None:
    from mind_mem.compliance.redaction import MODE_REJECT, resolve_mode

    _policy(ws, {"enabled": True, "mode": "reject"})
    path = ws / "mind-mem.json"
    path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert resolve_mode(str(ws)) == MODE_REJECT
    path.unlink()
    assert resolve_mode(str(ws)) == "off"


def test_the_names_of_a_compliance_pass_stay_out_of_the_ledger(ws: Path) -> None:
    from mind_mem import mm_cli

    _policy(ws, {"enabled": True, "mode": "redact"})
    assert mm_cli.main(["compliance", "redact", "--text", "a plain note", "--target", MAIL]) == 2
    assert _held(ws) == []
    assert mm_cli.main(["compliance", "redact", "--text", f"ask {MAIL}", "--target", "note"]) == 0


def test_a_finding_in_a_field_name_is_refused_and_no_two_fields_share_a_place(ws: Path) -> None:
    from mind_mem.compliance.text_screen import TextRefused, TextScreen

    _policy(ws, {"enabled": True, "mode": "redact"})
    screen = TextScreen(str(ws))
    with pytest.raises(TextRefused) as caught:
        screen.structure({"event": {MAIL: "x"}}, target="t")
    assert MAIL not in str(caught.value)
    clean = screen.structure({"a.b": "plain", "a": {"b": f"ask {MAIL}"}}, target="t")
    assert clean["a.b"] == "plain" and MAIL not in json.dumps(clean)


@pytest.mark.parametrize("section,on", [({"enabled": True}, True), ({"enabled": True, "mode": "flag"}, True), (True, True), (None, False)])
def test_with_a_policy_on_no_answer_goes_into_the_cache(ws: Path, section: Any, on: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.mcp.tools import recall as tool

    _policy(ws, section)
    asked: list[str] = []
    monkeypatch.setattr(tool, "_corpus_stamp", lambda *a: asked.append("cache"))  # asked only when the cache is on
    tool.recall("frost gauge")
    assert (asked == []) is on


def _hook(event: str, args: tuple[Any, ...]) -> None:
    # open() with an opener tells of one file two times: from the opener there is no mode.
    if event != "open" or _opened is None or args[1] is None:
        return
    if isinstance(args[0], (str, os.PathLike)) and os.fspath(args[0]).endswith(".md"):
        _opened.append(os.path.basename(os.fspath(args[0])))


@pytest.fixture(scope="module", autouse=True)
def _watch() -> Iterator[None]:
    sys.addaudithook(_hook)
    yield


@pytest.mark.parametrize("keys", [False, True], ids=["never a key", "a key folder"])
def test_a_storing_call_looks_at_the_corpus_files_once_and_only_where_a_key_was(ws: Path, keys: bool) -> None:
    global _opened
    from mind_mem.mcp.tools.graph import propose_edge
    from mind_mem.mcp.tools.signal import observe_signal

    for number in range(40):
        (ws / "decisions" / f"n{number}.md").write_text(f"[D-20260101-{number:03d}]\nStatus: active\nStatement: note\n", encoding="utf-8")
    if keys:
        (ws / ".mind-mem-keys").mkdir()
    calls = [
        lambda: observe_signal("s", "the frost gauge note", "the frost gauge note now"),
        lambda: propose_edge("a", "cites", "b", "D-1"),
    ]
    for call in calls:
        call()
        _opened = []
        try:
            call()
            seen = [name for name in _opened if name.startswith("n")]
        finally:
            _opened = None
        assert len(seen) == (40 if keys else 0)


@pytest.mark.parametrize("how", ["a comma too many", "cut", "not readable"])
def test_a_question_reaches_no_file_when_the_settings_do_not_parse_and_the_workspace_is_an_argument(
    ws: Path, how: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mind_mem.compliance.door_screen import policy_is_on
    from mind_mem.recall import recall

    (ws / "decisions" / "note.md").write_text(
        "[D-20260101-001]\nDate: 2026-01-01\nStatus: active\nStatement: the frost gauge\n", encoding="utf-8"
    )
    monkeypatch.delenv("MIND_MEM_WORKSPACE")
    assert policy_is_on({}, str(ws)) is False, "the control"
    _policy(ws, {"enabled": True, "mode": "reject"})
    if how == "not readable" and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("this user reads each file")
    _broken(ws, how)
    assert recall(str(ws), f"frost gauge {MAIL}", limit=5), "a search is answered"
    assert policy_is_on({}, str(ws)) is True
    (ws / "mind-mem.json").chmod(0o600)
    assert _held(ws) == []


def test_a_read_that_fails_one_time_is_no_malformed_policy_the_next_time(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.compliance.text_screen import TextRefused, TextScreen
    from mind_mem.v4 import feature_flags

    real = feature_flags.settings_text
    (ws / "mind-mem.json").touch()

    def no_handle(_path: Any) -> str:
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(feature_flags, "settings_text", no_handle)
    with pytest.raises(TextRefused):
        TextScreen(str(ws))
    monkeypatch.setattr(feature_flags, "settings_text", real)
    assert TextScreen(str(ws)).is_off


@pytest.mark.parametrize("mode", ["redact", "reject", "flag"])
def test_one_scan_leaves_one_entry_in_the_audit_ledger(ws: Path, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.capture import append_signals
    from mind_mem.compliance import text_screen

    entries: list[str] = []
    real = text_screen.record_redaction
    monkeypatch.setattr(text_screen, "record_redaction", lambda *a, **k: entries.append(k["target"]) or real(*a, **k))
    _policy(ws, {"enabled": True, "mode": mode})
    append_signals(str(ws), [SIGNAL, PLAIN, {**PLAIN, "text": "we decided to keep the lamp"}], "2026-12-28")
    assert entries == ["signals"]


@pytest.mark.parametrize("asked", [["gate", "list"], ["skill", "list"], ["bind", "--rebind"]])
def test_a_command_that_looks_or_repairs_goes_on_under_a_malformed_policy(ws: Path, asked: list[str], capsys) -> None:
    from mind_mem import mm_cli

    _policy(ws, {"enabled": "perhaps"})
    mm_cli.main(asked)
    assert "compliance_config_invalid" not in "".join(capsys.readouterr())


def test_a_drawn_request_id_is_no_card_number(ws: Path) -> None:
    from mind_mem.compliance.door_screen import _RANDOM_ID

    assert _RANDOM_ID.fullmatch("4111111a-1111-4111-8111-111111111111") and not _RANDOM_ID.fullmatch("4111 1111 1111 1111")
