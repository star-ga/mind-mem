# Copyright 2026 STARGA, Inc.
"""``v4.redaction`` knows each credential shape and holds at each door that lands text without a proposal."""

from __future__ import annotations

import http.client
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from _slow_peer import free_port

from mind_mem.init_workspace import init

_RUN = "Zq8" + "Lk9Vt4Xw7Yb1Nc6" + "Hj2Rm5Td3Pf"  # invented, no credential
SHAPES = {
    "password": "password=Invented-Pass-55555",
    "db-password": "DB_PASSWORD=Invented-Pass-55555",
    "api-key": f"api_key={_RUN}",
    "bearer": f"Authorization: Bearer {_RUN}",
    "secret": f"client_secret: {_RUN}",
    "url": "postgres://me:Invented9@db.example/x",
    "github-fine": "github_pat_" + _RUN * 2,
    "gitlab": "glpat-" + _RUN,
    "npm": "npm_" + _RUN + _RUN[:10],
    "xai": "xai-" + _RUN,
    "stripe": "sk_live_" + _RUN,
    "sendgrid": f"SG.{_RUN}.{_RUN}",
    "age": "AGE-SECRET-KEY-1" + "QZ3" * 19,
    "aws": f"aws_secret_access_key = {_RUN}/{_RUN}",
    "own-token": f"export MIND_MEM_TOKENS={_RUN},{_RUN}|exp=17",
    "own-key": "mmk_live_" + "ab12" * 16,
    "anthropic": "sk-" + "ant-" + _RUN,
    "web-token": f"eyJ{_RUN}.{_RUN}.{_RUN}",
}


def _values(shape: str) -> list[str]:
    """What must not be found on disk: the parts of *shape* that are the credential."""
    return [part for part in ("Invented-Pass-55555", "Invented9", _RUN, "QZ3QZ3", "ab12ab12") if part in shape]


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = tmp_path / "ws"
    init(str(root))
    for name in ("MIND_MEM_TOKEN", "MIND_MEM_TOKENS", "MIND_MEM_ADMIN_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(root))
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    return str(root)


def _policy(ws: str, mode: str, **more: Any) -> None:
    path = Path(ws) / "mind-mem.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["v4"] = {**config.get("v4", {}), "redaction": {"enabled": True, "mode": mode, **more}, "ingest_serve": {"enabled": True}}
    config["v4"]["entity_observations"] = {"enabled": True}
    path.write_text(json.dumps(config), encoding="utf-8")


def _on_disk(ws: str, values: list[str]) -> list[str]:
    """The files of the workspace that hold one of *values*."""
    needles = [value.encode() for value in values]
    return [p.name for p in Path(ws).rglob("*") if p.is_file() and any(needle in p.read_bytes() for needle in needles)]


# -- the doors: each stores one text and says "stored" or "refused" -------


def _message(ws: str, text: str) -> str:
    from mind_mem.agent_messaging import send_message

    try:
        send_message(ws, text, to="bot", subject="note")
    except ValueError as exc:
        return f"refused: {exc}"
    return "stored"


def _inbox(ws: str, text: str) -> str:
    from mind_mem.inbox import process_file

    folder = Path(ws).parent / "drop"
    folder.mkdir(exist_ok=True)
    (folder / "note.txt").write_text(text, encoding="utf-8")
    result = process_file(ws, str(folder / "note.txt"), processed_dir=str(folder / "ok"), failed_dir=str(folder / "bad"))
    return "stored" if result.ok else f"refused: {result.error}"


def _truth_page(ws: str, text: str) -> str:
    from mind_mem.mcp.tools.kernels import compiled_truth_add_evidence

    answer = json.loads(compiled_truth_add_evidence("PRJ-door", text))
    return f"refused: {answer['error']}" if "error" in answer else "stored"


def _tool_output(ws: str, text: str) -> str:
    from mind_mem.tool_output import ToolOutputStore

    try:
        ToolOutputStore().store_and_summarize(text, source="a tool", exit_code=0)
    except ValueError as exc:
        return f"refused: {exc}"
    return "stored"


def _observation(ws: str, text: str) -> str:
    from mind_mem.mcp.tools.graph import entity_add_observation

    answer = json.loads(entity_add_observation("harbour", text))
    return f"refused: {answer['error']}" if "error" in answer else "stored"


def _event(ws: str, text: str) -> str:
    from mind_mem.ingestion_pipeline import write_events

    outcome = write_events(ws, [{"text": text, "source": "test"}])
    return "stored" if outcome.written else f"refused: {outcome.rejected[0]}"


def _import(ws: str, text: str) -> str:
    from mind_mem.importers import ImporterError
    from mind_mem.importers.engine import run_import

    notes = Path(ws).parent / "notes"
    notes.mkdir(exist_ok=True)
    (notes / "a.md").write_text(f"# note\n\n{text}\n", encoding="utf-8")
    try:
        run_import(ws, "markdown", str(notes))
    except ImporterError as exc:
        return f"refused: {exc}"
    return "stored"


DOORS: dict[str, Callable[[str, str], str]] = {
    "message": _message,
    "inbox": _inbox,
    "truth-page": _truth_page,
    "tool-output": _tool_output,
    "observation": _observation,
    "event": _event,
    "import": _import,
}


@pytest.fixture(params=DOORS.values(), ids=DOORS.keys())
def door(request: pytest.FixtureRequest) -> Callable[[str, str], str]:
    return request.param  # type: ignore[no-any-return]


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
def test_the_detectors_and_the_capture_filter_know_each_shape(shape: str) -> None:
    from mind_mem.compliance.detectors import scan_text
    from mind_mem.compliance.redaction import MODE_REDACT, redact
    from mind_mem.secret_text import privacy_filter

    text = f"note {shape} end"
    assert any(found.category == "secret" for found in scan_text(text))
    for cleaned in (privacy_filter(text), redact(text, mode=MODE_REDACT).text):
        assert [value for value in _values(shape) if value in cleaned] == []
        assert cleaned.startswith("note ") and cleaned.endswith(" end")


@pytest.mark.parametrize(
    "text",
    [
        "token: rotate-every-30-days",
        "we chose token: jwt-rs256-rotation",
        "tokens: 2026-12-26T10:00",
        "max_tokens=8192",
        "secret: /run/secrets/database1/password",
        "bearer 2 of 3 tokens",
        "api_key: https://docs.example/a1",
        "password policy: at least 12 signs",
    ],
)
def test_prose_about_credentials_is_none(text: str) -> None:
    from mind_mem.compliance.detectors import scan_text
    from mind_mem.secret_text import privacy_filter

    assert privacy_filter(text) == text and scan_text(text) == []


def test_reject_refuses_each_door_and_stores_nothing(ws: str, door: Callable[[str, str], str]) -> None:
    _policy(ws, "reject")
    answer = door(ws, f"the harbour note {SHAPES['api-key']} end")
    assert answer.startswith("refused:") and "redaction_refused" in answer
    assert "v4.redaction.mode" in answer and _RUN not in answer  # the way out, and never the value
    assert _on_disk(ws, [_RUN]) == []
    assert door(ws, "the harbour note is plain") == "stored"  # control: the policy is about findings


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
def test_reject_refuses_each_shape_at_one_door(ws: str, shape: str) -> None:
    _policy(ws, "reject")
    assert _message(ws, f"the harbour note {shape} end").startswith("refused:")
    assert _on_disk(ws, _values(shape)) == []


def test_redact_stores_each_door_without_the_value(ws: str, door: Callable[[str, str], str]) -> None:
    _policy(ws, "redact")
    assert door(ws, f"the harbour note {SHAPES['api-key']} end") == "stored"
    assert _on_disk(ws, [_RUN]) == []
    assert _on_disk(ws, ["[REDACTED:secret_value]"])


def test_no_policy_stores_each_door_as_written(ws: str, door: Callable[[str, str], str]) -> None:
    _policy(ws, "reject")
    config = Path(ws) / "mind-mem.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    del data["v4"]["redaction"]
    config.write_text(json.dumps(data), encoding="utf-8")
    assert door(ws, f"the harbour note {SHAPES['api-key']} end") == "stored"
    masks = door is _tool_output  # the output of a program is masked with no policy too
    assert _on_disk(ws, ["[REDACTED"] if masks else [_RUN])  # also the positive control of the search
    assert not masks or _on_disk(ws, [_RUN]) == []


def test_a_policy_that_does_not_parse_refuses(ws: str, door: Callable[[str, str], str]) -> None:
    _policy(ws, "nonsense")
    assert "compliance_config_invalid" in door(ws, "the harbour note is plain")


def test_a_name_is_refused_and_never_rewritten(ws: str) -> None:
    from mind_mem.agent_messaging import send_message

    _policy(ws, "redact")
    with pytest.raises(ValueError, match="From holds a finding"):
        send_message(ws, "plain", to="bot", sender=SHAPES["gitlab"])
    assert _on_disk(ws, [_RUN]) == []


def test_the_webhook_refuses_before_its_log(ws: str) -> None:
    from mind_mem.ingestion_pipeline import default_wal_path, open_ingest_door

    _policy(ws, "reject")
    port = free_port()
    door = open_ingest_door(ws, port=port, wal_path=default_wal_path(ws))
    try:
        answers = []
        for text in (f"note {SHAPES['api-key']}", "a plain note"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            conn.request("POST", "/ingest", body=json.dumps({"text": "x", "deep": [{"note": text}]}))
            reply = conn.getresponse()
            answers.append((reply.status, json.loads(reply.read())))
            conn.close()
    finally:
        door.stop()
    assert answers[0][0] == 422 and "v4.redaction.mode" in answers[0][1]["reason"]
    assert answers[1] == (202, {"accepted": True})
    assert _on_disk(ws, [_RUN]) == []


def test_tool_run_keeps_the_status_of_the_command(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    from mind_mem import mm_cli

    _policy(ws, "reject")
    code = f"print('{SHAPES['api-key']}'); raise SystemExit(3)"
    assert mm_cli.main(["tool-run", "--", sys.executable, "-c", code]) == 3
    err = capsys.readouterr().err
    assert "not stored" in err and _RUN not in err


def test_a_clean_text_leaves_one_entry_and_the_default_leaves_none(ws: str) -> None:
    from mind_mem.audit_chain import AuditChain

    def entries() -> int:
        return sum(1 for entry in AuditChain(ws).entries() if entry.target == "message")

    assert _message(ws, "plain") == "stored" and entries() == 0
    _policy(ws, "flag")
    assert _message(ws, "plain again") == "stored" and entries() == 1
