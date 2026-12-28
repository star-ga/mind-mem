# Copyright 2026 STARGA, Inc.
"""The doors of the walk that are no tool, route or verb: gRPC, the console programs, the hooks, request headers, file contents.

Each drive makes one call that lands with a made credential in one place, and gives ``(place, credential)`` after it.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import re
import socket
import sys
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parents[1]
Planted = Iterator[tuple[str, str]]
HEADERS = ("X-MindMem-Actor", "X-MindMem-Purpose", "X-MindMem-Request-Id")


def _quietly(call: Callable[[], Any]) -> None:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), contextlib.suppress(Exception, SystemExit):
        call()


def _daily_log(ws: str, text: str) -> None:
    folder = Path(ws, "memory")
    folder.mkdir(exist_ok=True)
    (folder / f"{date.today().isoformat()}.md").write_text(f"- We decided to use {text} for the frost gauge.\n", encoding="utf-8")


def _program(module: str, *argv: str) -> None:
    import importlib

    main = importlib.import_module(module).main
    old, sys.argv = sys.argv, [module, *argv]
    try:
        _quietly(main)
    finally:
        sys.argv = old


def _capture(ws: str, text: str) -> None:
    _daily_log(ws, text)
    _program("mind_mem.capture", ws)
    Path(ws, "memory", f"{date.today().isoformat()}.md").unlink()  # the log is the file of the user: only what was made of it counts


def _signals(ws: str, text: str) -> None:
    from mind_mem.capture import append_signals

    signal = {"line": 1, "type": "decision", "text": f"we use {text} now", "pattern": "p", "confidence": "high", "priority": "P1"}
    _quietly(lambda: append_signals(ws, [signal], date.today().isoformat()))


def _import(ws: str, text: str) -> None:
    from mind_mem.importers.engine import run_import

    folder = Path(ws).parent / "notes"
    folder.mkdir(exist_ok=True)
    (folder / "a.md").write_text(f"# note\n\n{text}\n", encoding="utf-8")
    _quietly(lambda: run_import(ws, "markdown", str(folder)))
    (folder / "a.md").unlink()


def _inbox(ws: str, text: str) -> None:
    from mind_mem.inbox import process_file

    folder = Path(ws).parent.parent.parent / "drop"  # the file of the user is not looked at
    folder.mkdir(exist_ok=True)
    (folder / "note.txt").write_text(text, encoding="utf-8")
    _quietly(lambda: process_file(ws, str(folder / "note.txt"), processed_dir=str(folder / "ok"), failed_dir=str(folder / "bad")))


def _question(ws: str, text: str) -> None:
    _program("mind_mem.recall", "--query", f"frost telemetry {text}", "--workspace", ws)


def _grpc(operation: str) -> Callable[[str, str], None]:
    def ask(ws: str, text: str) -> None:
        from mind_mem.api.grpc_server import GovernanceRequest, RecallRequest, handle_governance, handle_recall

        if operation == "recall":
            _quietly(lambda: handle_recall(RecallRequest(query=f"frost telemetry {text}", limit=5)))
            return
        args = {"block_type": "decision", "statement": f"Use {text} here", "rationale": "measured in the review"}
        _quietly(lambda: handle_governance(GovernanceRequest(operation=operation, args=args)))

    return ask


def _header(name: str) -> Callable[[str, str], None]:
    def ask(ws: str, text: str) -> None:
        from _storing_doors import ADMIN

        from mind_mem.http_transport import serve_http
        from mind_mem.protection import AUTH_HEADER

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
        _thread, stop = serve_http(workspace=ws, port=port, host="127.0.0.1")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            conn.request("DELETE", "/memories/D-20260101-002", headers={AUTH_HEADER: ADMIN, name: text})
            conn.getresponse().read()
            conn.close()
        finally:
            stop()

    return ask


#: The doors with a drive of their own.
DRIVES: dict[str, Callable[[str, str], None]] = {
    "program:mind-mem-capture": _capture,
    "program:mind-mem-recall": _question,
    "content:the signals of every reader of logs and transcripts": _signals,
    "content:a file of mm import": _import,
    "content:a file of the inbox": _inbox,
    "grpc:recall": _grpc("recall"),
    "grpc:propose": _grpc("propose"),
    **{f"header:{name}": _header(name) for name in HEADERS},
}


def doors() -> list[str]:
    """Every door of these registers, read from the files that declare them."""
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    source = (ROOT / "src" / "mind_mem" / "api" / "grpc_server.py").read_text(encoding="utf-8")
    operations = re.findall(r'^        "(\w+)": \("mind_mem\.', source, re.MULTILINE)
    hooks = [path.name for path in (ROOT / "hooks").iterdir() if path.suffix in (".sh", ".json")]
    found = {f"program:{name}" for name in scripts if name != "mm"} | {f"grpc:{name}" for name in (*operations, "recall")}
    return sorted(found | {f"hook:{name}" for name in hooks} | set(DRIVES))


def drive(door: str, ws: str, plant: Callable[[str, str], tuple[str, str]], forms: list[str]) -> Planted:
    if door in DRIVES:
        for form in forms:
            made, text = plant(door, form)
            DRIVES[door](ws, text)
            yield "text", made
