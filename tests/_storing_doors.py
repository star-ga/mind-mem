# Copyright 2026 STARGA, Inc.
"""Every door of the package, found from its own register, and a drive that puts one made credential into each text argument.

A door is named ``mcp:<tool>``, ``http:<route>``, ``rest:<method> <path>`` or ``mm:<verb>``. :func:`all_doors` reads the
running registers, so a new door is found with no line here. :func:`stored_by` calls one door once for each text argument
and each form of the credential, and looks at every file after each call.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gzip
import hashlib
import inspect
import io
import json
import os
import re
import socket
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import _storing_programs
from _reply_sweep import _argument
from test_acl_user_scope_read_only import D1, _probe_args

ADMIN = "an-admin-token-of-the-walk-0123456789"

#: Verbs that run until they are stopped. Their text arguments are an address or a folder to watch.
SERVERS = frozenset({"serve", "http-serve", "view", "daemon", "inbox-watch", "ingest-serve"})
#: Verbs that ask a service of the network before they do anything: they are not started here.
ONLINE = frozenset({"self-update", "install-model"})


def credential(door: str, argument: str, form: str) -> str:
    """A made credential of its own for each argument, so that a find names the argument."""
    word = hashlib.sha256(f"{door}|{argument}|{form}".encode()).hexdigest()[:26]
    return f"{word}@mail.example" if form == "a mail address" else f"glpat-{word}"


FORMS = {"alone": "{}", "in a sentence": "the frost telemetry note {} ends here", "a mail address": "ask {} for the frost telemetry"}


def leaf_verbs() -> dict[str, argparse.ArgumentParser]:
    from mind_mem.mm_cli import build_parser

    def walk(parser: argparse.ArgumentParser, path: str) -> Iterator[tuple[str, argparse.ArgumentParser]]:
        subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        if not subs:
            yield path, parser
        for sub in subs:
            for name, child in sub.choices.items():
                yield from walk(child, f"{path} {name}".strip())

    return dict(walk(build_parser(), ""))


def tools() -> dict[str, dict[str, Any]]:
    from mind_mem.mcp.server import mcp

    return {tool.name: tool.parameters for tool in asyncio.run(mcp.list_tools())}


def rest_routes() -> dict[str, Any]:
    from fastapi.routing import APIRoute

    from mind_mem.api.rest import create_app

    app = create_app(os.environ["MIND_MEM_WORKSPACE"])
    return {f"{method} {route.path}": route for route in app.routes if isinstance(route, APIRoute) for method in sorted(route.methods)}


def all_doors() -> list[str]:
    from mind_mem.http_transport import ROUTES

    return [
        *(f"mcp:{name}" for name in tools()),
        *(f"http:{route.name}" for route in ROUTES),
        *(f"rest:{name}" for name in rest_routes()),
        *(f"mm:{name}" for name in leaf_verbs()),
        *_storing_programs.doors(),
    ]


# -- the drive of one door --------------------------------------------------


def _shaped(schema: dict[str, Any], text: str) -> Any:
    kinds = [schema.get("type"), *(part.get("type") for part in schema.get("anyOf", []))]
    if "string" in kinds:
        return text
    if "array" in kinds:
        return [text]
    return {"note": text} if "object" in kinds or kinds == [None] else None


#: Arguments that make a call land, for the tools whose schema alone does not say them.
_LANDING: dict[str, dict[str, Any]] = {
    "propose_update": {"block_type": "decision", "statement": "Use the harbour gauge", "rationale": "measured in the review"},
    "staged_change": {"phase": "propose", "block_type": "decision", "statement": "Use the gauge", "rationale": "measured in the review"},
    "delete_memory_item": {"block_id": D1, "rationale": "a reason for the walk"},
    "anchor_root": {"chain": "local", "tx_hash": "00"},
    "observe_signal": {"previous_query": "the frost telemetry note ends here", "new_query": "the frost telemetry note ends here now"},
}


def _staged(ws: str, number: int) -> str:
    from mind_mem.mcp.tools.governance import propose_update

    raw = propose_update(block_type="task", statement=f"Read the gauge of quay {number}", rationale="measured in the review")
    return str(json.loads(raw).get("proposal_id", "P-20261221-001"))


#: ``(argument, credential)`` of the call that a drive just made.
Planted = Iterator[tuple[str, str]]


def _drive_tool(name: str, ws: str, ext: str) -> Planted:
    from mind_mem.mcp.infra import rate_limit
    from mind_mem.mcp.server import mcp

    schema = tools()[name]
    fields = schema.get("properties", {})
    base = _probe_args(ext).get(name) or {key: _argument(key, fields[key]) for key in schema.get("required", [])}
    base |= _LANDING.get(name, {})
    for argument, found in fields.items():
        for form, frame in FORMS.items():
            made = credential(f"mcp:{name}", argument, form)
            value = _shaped(found, frame.format(made))
            if name == "ontology_load" and argument == "spec":
                value = json.dumps({"version": made, "types": {"THING": {"name": "THING", "required": ["a"]}}})
            if value is None:
                continue
            rate_limit._rate_limiters.clear()
            if name == "vault_sync" and argument != "relative_path":
                base["relative_path"] = f"{made}.md".replace("glpat-", "n-")  # an existing note is not written over
            if name == "reject_proposal":
                base["proposal_id"] = _staged(ws, len(argument + form))
            with contextlib.suppress(Exception):  # an answer or a refusal: only the disk is asked here
                asyncio.run(mcp.call_tool(name, {**base, argument: value}))
            yield argument, made


_BODY = {"block_id": D1, "agent_id": "peer-1", "query": "frost", "topic": "frost", "strategy": "last_writer_wins", "confirm": "yes"}


def _drive_http(name: str, ws: str, ext: str) -> Planted:
    import http.client

    from mind_mem.http_transport import ROUTES, serve_http
    from mind_mem.protection import AUTH_HEADER

    route = next(route for route in ROUTES if route.name == name)
    arguments = set(re.findall(r"(?:body|params|payload)\.get\(\s*\"(\w+)\"", inspect.getsource(inspect.unwrap(route.handler))))
    if route.takes == "tail":
        arguments = {"tail"}
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    _thread, stop = serve_http(workspace=ws, port=port, host="127.0.0.1")
    try:
        for argument in sorted(arguments):
            for form, frame in FORMS.items():
                made = credential(f"http:{name}", argument, form)
                text = frame.format(made)
                path = route.path + (text.replace(" ", "%20") if argument == "tail" else "")
                body = json.dumps({**_BODY, argument: text}) if route.takes == "body" else None
                if route.takes == "params":
                    path += f"?{argument}={text.replace(' ', '%20')}"
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
                conn.request(route.method, path, body=body, headers={AUTH_HEADER: ADMIN})
                conn.getresponse().read()
                conn.close()
                yield argument, made
    finally:
        stop()


_REST = {"block_type": "decision", "statement": "Use the harbour gauge", "rationale": "measured in review", "query": "frost"}
_REST |= {"proposal_id": "P-20261221-001", "receipt_ts": "20260101-000000", "reason": "a reason for it", "agent_id": "helper"}


def _drive_rest(name: str, ws: str, ext: str) -> Planted:
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app
    from mind_mem.mcp.infra import rate_limit

    method, path = name.split(" ", 1)
    route = rest_routes()[name]
    fields = {key for param in route.dependant.body_params for key in getattr(param.field_info.annotation, "model_fields", {})}
    asked = {param.name for param in route.dependant.query_params}
    places = set(re.findall(r"{(\w+)}", path))
    client = TestClient(create_app(ws))
    for argument in sorted(fields | asked | places):
        for form, frame in FORMS.items():
            rate_limit._rate_limiters.clear()
            made = credential(f"rest:{name}", argument, form)
            text = frame.format(made)
            for value in (text, [text]):
                url = path.format(**{place: text if place == argument else "k-1" for place in places})
                body = {**{key: _REST[key] for key in fields if key in _REST}, argument: value} if fields else None
                query = {argument: text} if argument in asked else None
                with contextlib.suppress(Exception):
                    client.request(method, url, json=body, params=query, headers={"Authorization": f"Bearer {ADMIN}"})
                yield argument, made


def _verb_defaults(ws: str, ext: str) -> dict[str, str]:
    note = os.path.join(ext, "note.md")
    Path(note).write_text("# note\n\na plain line\n", encoding="utf-8")
    values = {"workspace": ws, "vault_root": os.path.join(ext, "vault"), "relative_path": "n.md", "path": note, "src": D1, "dst": D1}
    values |= {"block_id": D1, "query": "frost", "text": "a plain note", "to": "bot", "id": D1, "entity": "alpha", "handle": "absent"}
    values |= {"key": "limits.note", "value": "plain", "body": "plain body", "title": "a title", "type": "note", "predicate": "related_to"}
    values |= {"reason": "a reason for the walk", "actor": "walker", "dsn": "postgres://u@127.0.0.1:9/x", "endpoint": "http://127.0.0.1:9"}
    values |= {"command": sys.executable, "client": "claude", "agent": "generic", "snapshot": "20260101-000000", "entry": "absent"}
    return values


def _drive_verb(name: str, ws: str, ext: str) -> Planted:
    from mind_mem import mm_cli

    if name.split()[0] in SERVERS | ONLINE:
        return
    defaults = _verb_defaults(ws, ext)
    actions = [a for a in leaf_verbs()[name]._actions if a.dest != "help" and a.nargs != 0]
    texts = [a for a in actions if a.type not in (int, float) and not a.choices]
    for planted in texts:
        for form, frame in FORMS.items():
            made = credential(f"mm:{name}", planted.dest, form)
            text = frame.format(made)
            argv, last = name.split(), []
            for action in actions:
                if action.dest == "relative_path":
                    defaults["relative_path"] = f"{made}.md".replace("glpat-", "n-")
                value = text if action is planted else str(action.choices and next(iter(action.choices)) or defaults.get(action.dest, "1"))
                if action.option_strings and (action is planted or action.required or action.dest in ("workspace", "body", "id", "reason")):
                    argv += [action.option_strings[-1], value]
                elif not action.option_strings:
                    last += [value] if action.dest != "command" else ["--", sys.executable, "-c", "print('a line')", text]
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), contextlib.suppress(Exception, SystemExit):
                mm_cli.main(argv + last)
            yield planted.dest, made


def _bytes(path: Path) -> bytes:
    try:
        data = path.read_bytes()
        return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    except FileNotFoundError:  # the write-ahead file of a database goes when its last reader closes
        return b""


def stored_by(door: str, ws: str, ext: str, *folders: str) -> dict[str, list[str]]:
    """``argument -> files``: where the credential of each argument of *door* was found, below *folders*, right after its call."""
    kind, name = door.split(":", 1)
    drive = {"mcp": _drive_tool, "http": _drive_http, "rest": _drive_rest, "mm": _drive_verb}.get(kind)
    held: dict[str, list[str]] = {}
    if kind == "mm" and name == "config set":  # the settings are changed only when their binding is in order
        from mind_mem import mm_cli

        _storing_programs._quietly(lambda: mm_cli.main(["bind", "--workspace", ws, "--rebind"]))

    def plant(at: str, form: str) -> tuple[str, str]:
        made = credential(at, "text", form)
        return made, FORMS[form].format(made)

    for argument, made in drive(name, ws, ext) if drive else _storing_programs.drive(door, ws, plant, list(FORMS)):
        files = [path for folder in folders for path in Path(folder).rglob("*") if path.is_file() and not path.is_symlink()]
        if where := sorted(path.name for path in files if made.encode() in _bytes(path)):
            held[argument] = sorted({*held.get(argument, []), *where})
    return held
