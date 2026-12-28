# Copyright 2026 STARGA, Inc.
"""The calls and the checks of the entry sweep (see ``tests/test_encrypted_start_entry_sweep.py``).

Each call runs one entry on a copy of a template workspace (sealed, or its plain twin with the same selection) and
returns what the run-time pins saw: the opens of a corpus file (with the first ``src/mind_mem`` frame of each), the
frames that built the plain store, the frames that took a reader of the seam, and whether the entry reached store work.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any

import _header_reads
from _f6_entries import GRPC_CALLS, HTTP_ARG, RESOURCE_ARG, REST_BODY, mcp_resources, mcp_tools
from _f6_order import SharedStarts, share_starts, src_name
from _f6_sites import watched
from test_encrypted_start_refuses_doors import ADMIN, CAUSES, CODES, GOOD, SHORT, TARGET, _as_admin

import mind_mem
from mind_mem.storage.refusal import StoreRefused, refusal_body
from mind_mem.workspace_registry import register

SRC = os.path.realpath(os.path.dirname(mind_mem.__file__))
TS = "20261201-000000"
SELECTION = ("backend:short-passphrase", "passphrase:short-passphrase", "backend:no-passphrase")
_SEAM_FILES = ("storage/corpus_files.py", "storage/__init__.py")
#: PASS files make no choice of a file: the reader frame of an open is the innermost src frame outside them.
#: ``block_create.py`` is one: it reads only the path that its caller gives, with the reader that its caller gives.
#: ``file_share.py`` is one: it opens the path of its caller and waits for a replace of it.
PASS_FILES = ("block_parser.py", "encryption.py", "block_create.py", "file_share.py")
_PIN: dict[str, Any] = {"watch": set(), "index": "", "opens": [], "built": [], "readers": [], "kdf": 0, "stores": [], "events": []}


def _first_src_frame(skip: int = 2, past: tuple[str, ...] = ()) -> str:
    """``file:function`` of the innermost frame under ``src/mind_mem`` (outside the files *past*)."""
    frame = sys._getframe(skip)
    while frame is not None:
        name = src_name(os.path.realpath(frame.f_code.co_filename), SRC)
        if name and name not in past:
            return f"{name}:{frame.f_code.co_name}"
        frame = frame.f_back
    return "<outside src>"


def _audit(event: str, args: tuple) -> None:
    if event != "open" or not _PIN["watch"] or not isinstance(args[0], (str, bytes)):
        return
    path = os.path.realpath(os.fsdecode(args[0]))
    if _header_reads.in_header_read():  # the one exception, held by _header_reads.check
        _header_reads.note_open(path, args[2] if len(args) > 2 else None)
    elif path in _PIN["watch"]:
        frame = _first_src_frame(past=PASS_FILES)  # the reader frame (the frame rule)
        _PIN["opens"].append((path, frame))
        _PIN["events"].append(("open", path, frame))
    elif path == _PIN["index"]:
        _PIN["opens"].append((path, "<index>"))


sys.addaudithook(_audit)  # inert while the watch set is empty


def _install_wrappers() -> None:
    import weakref

    import mind_mem.encryption as encryption
    import mind_mem.storage as storage
    from mind_mem.block_store import MarkdownBlockStore
    from mind_mem.block_store_encrypted import EncryptedBlockStore

    if getattr(MarkdownBlockStore.__init__, "_f6_pin", False):
        return
    real_init, real_store = MarkdownBlockStore.__init__, storage.corpus_store
    real_kdf, real_enc, real_local = encryption._pbkdf2, EncryptedBlockStore.__init__, storage._local_store

    def init(self, *a, **kw):
        if _PIN["watch"]:
            _PIN["built"].append(_first_src_frame())
            _PIN["stores"].append(weakref.ref(self))
        real_init(self, *a, **kw)

    def enc_init(self, *a, **kw):
        if _PIN["watch"]:
            _PIN["stores"].append(weakref.ref(self))
        real_enc(self, *a, **kw)

    def kdf(*a, **kw):  # one key derivation: 600,000 rounds of PBKDF2
        if _PIN["watch"]:
            _PIN["kdf"] += 1
        return real_kdf(*a, **kw)

    encryption._pbkdf2 = kdf
    EncryptedBlockStore.__init__ = enc_init  # type: ignore[method-assign]

    def corpus_store(*a, **kw):  # every reader of the seam starts here (a late-bound import at each call)
        if _PIN["watch"]:
            _PIN["readers"].append(_first_src_frame(past=_SEAM_FILES))
        return real_store(*a, **kw)

    def local_store(workspace, backend, *, root=None):  # every start of a local store (the seam and the factory)
        if _PIN["watch"]:
            _PIN["events"].append(("start", os.path.realpath(root or workspace), _first_src_frame(past=_SEAM_FILES)))
        return real_local(workspace, backend, root=root)

    storage._local_store = local_store

    def shared(root):
        if _PIN["watch"]:
            _PIN["events"].append(("shared", os.path.realpath(root), _first_src_frame(past=_SEAM_FILES)))

    share_starts(shared)
    init._f6_pin = True  # type: ignore[attr-defined]
    MarkdownBlockStore.__init__ = init  # type: ignore[method-assign]
    storage.corpus_store = corpus_store


@contextlib.contextmanager
def pinned(ws: str, watch: set[str] | None = None):
    """Record the run-time pins for one in-process call on *ws* (*watch*: the files whose opens count; default the set)."""
    _install_wrappers()
    from mind_mem.sqlite_index import _db_path

    files = watched(ws) if watch is None else watch
    _PIN.update(watch=files, index=os.path.realpath(_db_path(ws)), opens=[], built=[], readers=[], kdf=0, stores=[], events=[])
    seen: dict[str, Any] = {}
    _header_reads.restart()
    try:
        yield seen
    finally:
        seen.update(opens=list(_PIN["opens"]), built=list(_PIN["built"]), readers=list(_PIN["readers"]), kdf=_PIN["kdf"])
        seen["events"] = list(_PIN["events"])
        seen["stores"] = list(_PIN["stores"])  # weak references: the caller collects, then each must be dead
        _PIN["watch"] = set()
    _header_reads.check()


def everything(ws: str) -> set[str]:
    """Every file under the workspace root (the watch of an entry that must open no file there)."""
    return {os.path.realpath(os.path.join(root, name)) for root, _dirs, names in os.walk(ws) for name in names}


def snapshot(ws: str) -> dict[str, tuple[str, int, int]]:
    """Every file under the workspace (corpus and derived files): digest, inode, mtime."""
    out = {}
    for root, _dirs, names in os.walk(ws):
        for name in names:
            path = os.path.join(root, name)
            st = os.lstat(path)
            with open(path, "rb") as fh:
                out[os.path.relpath(path, ws)] = (hashlib.sha256(fh.read()).hexdigest(), st.st_ino, st.st_mtime_ns)
    return out


def copy(template: dict[str, str], state: str, tmp_path, mp, case: str | None) -> str:
    """A copy of the template (``sealed`` or its ``unsealed`` twin) with the case's cause in place; None is the good passphrase."""
    ws = str(tmp_path / "ws")
    shutil.copytree(template["ws" if state == "sealed" else "plain"], ws, symlinks=True)
    register(ws)  # a workspace of the user, also as the current folder
    for name, value in (("MIND_MEM_SCOPE", "admin"), ("MIND_MEM_ADMIN_TOKEN", ADMIN), ("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)):
        mp.setenv(name, value)
    mp.setenv("MIND_MEM_WORKSPACE", ws)
    if case is not None:
        CAUSES[case.split(":")[1]](ws, mp)
    _header_reads.begin(case.split(":")[1] if case else None, ws)
    return ws


def fill(value: Any, ws: str, staged: str) -> Any:
    if isinstance(value, str):
        return value.replace("$WS", ws).replace("$STAGED", staged).replace("$TS", TS)
    if isinstance(value, dict):
        return {k: fill(v, ws, staged) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, ws, staged) for v in value]
    return value


def call_mcp(name: str, kwargs: dict[str, Any], ws: str, staged: str) -> str:
    import mind_mem.mcp.infra.rate_limit as rate_limit

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    with _as_admin(ws), contextlib.redirect_stdout(io.StringIO()):
        try:
            return str(mcp_tools()[name](**fill(kwargs, ws, staged)))
        except Exception as exc:  # noqa: BLE001 - recorded, then judged
            return f"EXC {type(exc).__name__}: {exc}"


def call_rest(entry: str, body: dict[str, Any] | None, ws: str, staged: str) -> str:
    from fastapi.testclient import TestClient

    from mind_mem.api.rest import create_app

    method, path = entry.split(" ", 1)
    url = re.sub(r"\{[^}]*\}", TARGET, path)
    payload = fill(REST_BODY.get(path, {}) if body is None else body, ws, staged)
    with TestClient(create_app(ws), raise_server_exceptions=False) as client:
        response = client.request(method, url, json=payload, headers={"Authorization": f"Bearer {ADMIN}"})
    return json.dumps({"status": response.status_code, "body": response.text[:2000]})


def call_http(name: str, ws: str, staged: str) -> str:
    from mind_mem import http_transport

    route = next(r for r in http_transport.ROUTES if r.handler.__name__ == name)
    arg = {"workspace": None, "params": {}}.get(route.takes, HTTP_ARG.get(name, {}))
    args = (ws,) if arg is None else (ws, fill(arg, ws, staged))
    kwargs = {"actor": "alice"} if "actor" in inspect.signature(route.handler).parameters else {}
    try:
        status, body = route.handler(*args, **kwargs)
        return json.dumps({"status": status, "body": json.dumps(body, default=str)[:2000]})
    except Exception as exc:  # noqa: BLE001
        return f"EXC {type(exc).__name__}: {exc}"


def call_resource(uri: str, ws: str, staged: str) -> str:
    """Read one MCP resource through its registered function (the wrapper with the ACL and the door)."""
    with _as_admin(ws), contextlib.redirect_stdout(io.StringIO()):
        try:
            return str(mcp_resources()[uri](**RESOURCE_ARG.get(uri, {})))
        except Exception as exc:  # noqa: BLE001 - recorded, then judged
            return f"EXC {type(exc).__name__}: {exc}"


def call_grpc(entry: str, ws: str, staged: str) -> str:
    """Call one gRPC handler with its request; the answer is the payload (or the error) of the response."""
    from mind_mem.api import grpc_server

    handler, request = GRPC_CALLS[entry]
    fn = getattr(grpc_server, handler)
    with _as_admin(ws), contextlib.redirect_stdout(io.StringIO()):
        try:
            if handler == "handle_health":
                return json.dumps(fn().__dict__)
            kind = grpc_server.RecallRequest if handler == "handle_recall" else grpc_server.GovernanceRequest
            got = fn(kind(**fill(request, ws, staged)))
            return str(getattr(got, "error", None) or got.payload)
        except Exception as exc:  # noqa: BLE001 - recorded, then judged
            return f"EXC {type(exc).__name__}: {exc}"


_CHILD = (
    "import importlib, json, os, runpy, sys\n"
    + "".join(map(inspect.getsource, (src_name, SharedStarts, share_starts)))
    + """
src = os.environ.pop("F6_SRC")
watch = set(json.load(open(os.environ.pop("F6_WATCH"), encoding="utf-8")))
index = os.environ.pop("F6_INDEX")
out = os.environ.pop("F6_OUT")
rec = {"opens": [], "built": [], "readers": [], "kdf": 0, "events": []}
HEADER_RULEPASS = ("block_parser.py", "encryption.py", "block_create.py", "file_share.py")
SEAM = ("storage/corpus_files.py", "storage/__init__.py")
def frame(past=()):
    f = sys._getframe(2)
    while f is not None:
        name = src_name(os.path.realpath(f.f_code.co_filename), src)
        if name and name not in past:
            return name + ":" + f.f_code.co_name
        f = f.f_back
    return "<outside src>"
def hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = os.path.realpath(os.fsdecode(args[0]))
        if in_header_read(sys._getframe(1)):
            rec["headers"].append([p, args[2] if len(args) > 2 else None])
        elif p in watch:
            rec["opens"].append([p, frame(PASS)])
            rec["events"].append(["open", p, frame(PASS)])
        elif p == index:
            rec["opens"].append([p, "<index>"])
sys.addaudithook(hook)
import atexit
atexit.register(lambda: open(out, "w", encoding="utf-8").write(json.dumps(rec)))
from mind_mem.block_store import MarkdownBlockStore
_init = MarkdownBlockStore.__init__
def init(self, *a, **kw):
    rec["built"].append(frame())
    _init(self, *a, **kw)
MarkdownBlockStore.__init__ = init
import mind_mem.storage as storage
_store = storage.corpus_store
def corpus_store(*a, **kw):
    rec["readers"].append(frame(SEAM))
    return _store(*a, **kw)
storage.corpus_store = corpus_store
_local = storage._local_store
def local_store(workspace, backend, *, root=None):
    rec["events"].append(["start", os.path.realpath(root or workspace), frame(SEAM)])
    return _local(workspace, backend, root=root)
storage._local_store = local_store
share_starts(lambda root: rec["events"].append(["shared", os.path.realpath(root), frame(SEAM)]))
import mind_mem.encryption as encryption
_kdf = encryption._pbkdf2
def kdf(*a, **kw):
    rec["kdf"] += 1
    return _kdf(*a, **kw)
encryption._pbkdf2 = kdf
kind, target = sys.argv[1], sys.argv[2]
sys.argv = [target, *sys.argv[3:]]
if kind == "module":
    runpy.run_module(target, run_name="__main__", alter_sys=True)
else:
    module, func = target.split(":")
    sys.exit(getattr(importlib.import_module(module), func)())
"""
)
_CHILD = _CHILD.replace("HEADER_RULE", _header_reads.CHILD.lstrip("\n"))


def call_child(
    kind: str,
    target: str,
    argv: list[str],
    ws: str,
    tmp_path,
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    watch: set[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run one CLI entry in a child; *cwd* is its current folder (default: the workspace), and the environment is the caller's."""
    from mind_mem.sqlite_index import _db_path

    watch_file, out_file = tmp_path / "watch.json", tmp_path / "pins.json"
    watch_file.write_text(json.dumps(sorted(watched(ws) if watch is None else watch)), encoding="utf-8")
    env = dict(
        os.environ, **(env or {}), F6_SRC=SRC, F6_WATCH=str(watch_file), F6_OUT=str(out_file), F6_INDEX=os.path.realpath(_db_path(ws))
    )
    proc = subprocess.run(  # noqa: S603 — this interpreter, a fixed script, a registered entry
        [sys.executable, "-c", _CHILD, kind, target, *argv],
        cwd=cwd or ws,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,  # under the per-test limit of CI: an entry that waits fails its own test, not the whole session
        stdin=subprocess.DEVNULL,
    )
    none = {"opens": [["<no record>", "<no record>"]], "built": [], "readers": []}
    pins = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else none
    pins["opens"] = [tuple(o) for o in pins["opens"]]
    _header_reads.check(pins.get("headers", []), pins.get("reads", []), pins.get("walks", 0))
    return json.dumps({"rc": proc.returncode, "out": proc.stdout[-3000:], "err": proc.stderr[-3000:]}), pins


def refusal_of(kind: str, answer: str, cause: str, ws: str | None = None) -> str | None:
    """None when *answer* is the refusal of its door with the cause code *cause*, else why not."""
    if "codec can't decode" in answer or "UnicodeDecodeError" in answer:
        return "a decode error, not the refusal"
    if kind in ("mcp", "resource", "grpc"):
        try:
            body = json.loads(answer)
        except ValueError:
            return "not a JSON envelope"
        right = isinstance(body, dict) and body.get("code") == "encrypted_store_refused" and body.get("cause") == cause
        return None if right else "no refusal body"
    if kind in ("rest", "http"):
        try:
            got = json.loads(answer)
            body = json.loads(got["body"])
        except (ValueError, KeyError, TypeError):
            return "not a JSON answer"
        exact = refusal_body(StoreRefused("", cause=cause, workspace=ws or "")) | ({"ok": False} if kind == "http" and "ok" in body else {})
        ok = got["status"] == 500 and isinstance(body, dict) and (body == exact if ws else body.get("cause") == cause)
        return None if ok else f"status {got.get('status')} without the refusal body"
    return cli_refusal(answer, cause, ws)


def cli_refusal(answer: str, cause: str, ws: str | None) -> str | None:
    """None when a CLI answer is its door's refusal: a non-zero exit, an ``ERROR:`` line with the cause and the workspace, no traceback."""
    got = json.loads(answer)
    if got["rc"] == 0:
        return "exit status 0"
    if "Traceback (most recent call last)" in got["err"]:
        return "a traceback, not the refusal of the door"
    if got["out"].strip():  # the door refuses before the body: no banner, path or partial answer goes out first
        return f"output on stdout before the refusal: {got['out'].strip()[:120]!r}"
    lines = [line for line in got["err"].splitlines() if line.startswith("ERROR:") and f"cause: {cause}" in line]
    if not lines:
        return "no ERROR: line with the cause on stderr"
    return None if ws is None or any(ws in line for line in lines) else "the ERROR: line names another workspace"


def no_leak(answer: str, ws: str, token: str) -> str | None:
    if GOOD in answer or SHORT in answer:
        return "a passphrase in the answer"
    return "the planted token in the answer" if token in answer else None


def cause_code(case: str) -> str:
    return CODES[case.split(":")[1]]
