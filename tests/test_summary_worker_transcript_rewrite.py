# Copyright 2026 STARGA, Inc.
"""The summary worker creates a transcript whole and never writes over one.

``test_one_transcript_summarised_by_two_processes_is_written_once`` runs two
workers on ONE transcript path. Dedup in ``write_summary`` compares content
hashes, so the test only means "one transcript" while every state of the file
that a concurrent summariser can hash is the same content. The worker writes
the bytes to a temp file in the same folder and links it to the transcript
path: the path appears with all its bytes or not at all, and ``os.link``
refuses a path that exists. Only FileExistsError is ignored.

The structural test reads the worker source: every call is on a short allow
list, the transcript path reaches only ``os.link`` (as the link name), the
temp folder and ``write_summary``, and the one except clause catches
FileExistsError. The behaviour tests run the worker on transcripts that exist
(at i = 0 and i = 1, writes = 2, in one process and in a warm worker process),
on a missing one, on a missing folder and on a link that fails.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import io
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import _write_workers
import pytest
from _write_workers import summary_transcript_bytes, summary_worker

from mind_mem.init_workspace import init
from mind_mem.transcript_capture import transcript_digest

# Every call the worker may make. Anything else (open, io.FileIO, pathlib,
# subprocess, os.truncate, os.replace, os.rename, an alias) can write the transcript.
_WORKER_CALLS = frozenset(
    {
        "os.path.join",
        "os.path.dirname",
        "tempfile.mkstemp",
        "os.fdopen",
        "handle.write",
        "os.link",
        "os.unlink",
        "range",
        "out.append",
        "write_summary",
        "summary_transcript_bytes",
    }
)
_WORKER_IMPORTS = {("os", None), ("tempfile", None), ("mind_mem.session_summarizer", "write_summary")}
_BYTES_CALLS = frozenset({"<expr>.encode"})
_MODULE_IMPORTS = frozenset({"__future__", "typing"})
_OLD_NS = 1_000_000_000_000_000_000  # 2001-09-09: any write sets a later mtime
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return "<expr>"


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    [node] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return node


def _calls(node: ast.AST, name: str | None = None) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and (name is None or _dotted(n.func) == name)]


def _bindings(func: ast.FunctionDef, name: str) -> list[str]:
    """Dumps of the values bound to *name* in *func* (a tuple target binds the whole value)."""
    values: list[str] = []
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and any(name in {n.id for n in ast.walk(t) if isinstance(n, ast.Name)} for t in node.targets):
            values.append(ast.dump(node.value))
        elif isinstance(node, ast.withitem) and isinstance(node.optional_vars, ast.Name) and node.optional_vars.id == name:
            values.append(ast.dump(node.context_expr))
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr, ast.For)) and _dotted(node.target) == name:
            values.append("rebound")
    return values


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def test_the_worker_creates_a_transcript_only_by_linking_a_whole_temp_file() -> None:
    tree = ast.parse(inspect.getsource(_write_workers))
    module_imports = {n.module for n in tree.body if isinstance(n, ast.ImportFrom)}
    module_imports |= {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    assert module_imports <= _MODULE_IMPORTS, ("a module import can bind a writer the worker calls", module_imports)
    worker = _function(tree, "summary_worker")
    imports = {(a.name, None) for n in ast.walk(worker) if isinstance(n, ast.Import) for a in n.names if a.asname is None}
    imports |= {(n.module, a.name) for n in ast.walk(worker) if isinstance(n, ast.ImportFrom) for a in n.names if a.asname is None}
    imported = [n for n in ast.walk(worker) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert imports == _WORKER_IMPORTS and sum(len(n.names) for n in imported) == 3, imports
    assert not [n for n in ast.walk(worker) if isinstance(n, (ast.Global, ast.Nonlocal, ast.Lambda))], "the worker keeps state"
    calls = {_dotted(c.func) for c in _calls(worker)}
    assert calls <= _WORKER_CALLS, ("the worker makes a call that can write the transcript", calls - _WORKER_CALLS)
    assert {_dotted(c.func) for c in _calls(_function(tree, "summary_transcript_bytes"))} <= _BYTES_CALLS

    [mkstemp] = _calls(worker, "tempfile.mkstemp")
    assert [ast.dump(k) for k in mkstemp.keywords if k.arg == "dir"] == [
        ast.dump(ast.keyword(arg="dir", value=ast.parse("os.path.dirname(path)", mode="eval").body))
    ], "the temp file is made in the transcript's folder"
    assert _bindings(worker, "fd") == _bindings(worker, "temp") == [ast.dump(mkstemp)]
    [fdopen] = _calls(worker, "os.fdopen")
    assert _dotted(fdopen.args[0]) == "fd" and _bindings(worker, "handle") == [ast.dump(fdopen)]
    [link] = _calls(worker, "os.link")
    assert [_dotted(a) for a in link.args] == ["temp", "path"] and not link.keywords, "the link names the transcript"
    assert [ast.dump(_calls(worker, "os.unlink")[0])] == [ast.dump(ast.parse("os.unlink(temp)", mode="eval").body)]

    parents = _parents(worker)
    uses = [parents[n] for n in ast.walk(worker) if isinstance(n, ast.Name) and n.id == "path" and isinstance(n.ctx, ast.Load)]
    users = sorted(_dotted(u.func) for u in uses if isinstance(u, ast.Call))
    assert len(uses) == len(users) and users == ["os.link", "os.path.dirname", "write_summary"], (
        "the transcript path reaches a call that can open it for writing",
        users,
    )
    assert len(_bindings(worker, "path")) == 1
    handlers = [n for n in ast.walk(worker) if isinstance(n, ast.ExceptHandler)]
    assert [ast.dump(h.type) if h.type else None for h in handlers] == [ast.dump(ast.Name("FileExistsError", ast.Load()))]
    assert [type(s) for s in handlers[0].body] == [ast.Pass], "only a transcript that exists is left alone"


def _state(path: str) -> tuple[bytes, int, int, int]:
    st = os.stat(path)
    with open(path, "rb") as handle:
        return handle.read(), st.st_dev, st.st_ino, st.st_mtime_ns


def _day_text(workspace: str) -> str:
    folder = os.path.join(workspace, "summaries", "daily")
    if not os.path.isdir(folder):
        return ""
    return "".join(open(os.path.join(folder, n), encoding="utf-8").read() for n in sorted(os.listdir(folder)))


def _workspace(tmp_path, existing: tuple[int, ...] = ()) -> tuple[str, dict[str, tuple[bytes, int, int, int]]]:
    workspace = str(tmp_path / "ws")
    os.makedirs(os.path.join(workspace, "transcripts"))
    init(workspace)
    before = {}
    for i in existing:
        transcript = os.path.join(workspace, "transcripts", f"t-same-{i}.jsonl")
        with open(transcript, "xb") as handle:
            handle.write(f"bytes another process wrote at {i} and may be hashing\n".encode())
        os.utime(transcript, ns=(_OLD_NS, _OLD_NS))
        before[transcript] = _state(transcript)
    return workspace, before


def _check_untouched(workspace: str, before: dict[str, tuple[bytes, int, int, int]], when: str) -> None:
    for transcript, state in before.items():
        assert _state(transcript) == state, f"{when} wrote over {os.path.basename(transcript)}"
    assert sorted(os.listdir(os.path.join(workspace, "transcripts"))) == sorted(map(os.path.basename, before)), "a temp file stayed"


def test_existing_transcripts_keep_their_bytes_in_one_process(tmp_path) -> None:
    workspace, before = _workspace(tmp_path, existing=(0, 1))
    first = summary_worker((workspace, "same", 2))
    _check_untouched(workspace, before, "the first call")
    second = summary_worker((workspace, "same", 2))
    _check_untouched(workspace, before, "the second call in one process")
    assert all(first) and second == [None, None], (first, second)


def test_existing_transcripts_keep_their_bytes_in_a_warm_worker_process(tmp_path) -> None:
    workspace, before = _workspace(tmp_path, existing=(0, 1))
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        first = pool.submit(summary_worker, (workspace, "same", 2)).result()
        _check_untouched(workspace, before, "the first call")
        second = pool.submit(summary_worker, (workspace, "same", 2)).result()
    _check_untouched(workspace, before, "a later call in a warm process")
    assert all(first) and second == [None, None], (first, second)


def test_a_created_transcript_is_whole_and_its_digest_is_recorded(tmp_path) -> None:
    workspace, _ = _workspace(tmp_path)
    assert all(summary_worker((workspace, "new", 2)))
    hashes = re.findall(r"^TranscriptHash: (\w+)$", _day_text(workspace), re.M)
    for i in range(2):
        data = summary_transcript_bytes("new", i)
        with open(os.path.join(workspace, "transcripts", f"t-new-{i}.jsonl"), "rb") as handle:
            assert handle.read() == data
        assert hashes[i] == transcript_digest(data), "the summary records a digest of other bytes than the created ones"
    assert len(hashes) == 2


def test_the_transcript_path_appears_with_all_its_bytes_and_is_never_opened_for_writing(tmp_path, monkeypatch) -> None:
    workspace, before = _workspace(tmp_path, existing=(1,))
    targets = {os.path.join(workspace, "transcripts", f"t-same-{i}.jsonl") for i in range(2)}
    writes: list[tuple[str, object]] = []
    linked: list[tuple[str, bool, bytes]] = []
    real_open, real_os_open, real_link = builtins.open, os.open, os.link

    def spy_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if not isinstance(file, int) and os.path.abspath(os.fsdecode(file)) in targets and set(mode) & set("wax+"):
            writes.append((os.fsdecode(file), mode))
        return real_open(file, mode, *args, **kwargs)

    def spy_os_open(file: Any, flags: int, *args: Any, **kwargs: Any) -> Any:
        if os.path.abspath(os.fsdecode(file)) in targets and flags & _WRITE_FLAGS:
            writes.append((os.fsdecode(file), flags))
        return real_os_open(file, flags, *args, **kwargs)

    def spy_link(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        with real_open(src, "rb") as handle:
            linked.append((os.fsdecode(dst), os.path.exists(dst), handle.read()))
        return real_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    monkeypatch.setattr(os, "open", spy_os_open)
    monkeypatch.setattr(os, "link", spy_link)
    summary_worker((workspace, "same", 2))
    assert writes == [], ("the worker opened a transcript for writing", writes)
    assert [(os.path.basename(d), e, b) for d, e, b in linked] == [
        ("t-same-0.jsonl", False, summary_transcript_bytes("same", 0)),
        ("t-same-1.jsonl", True, summary_transcript_bytes("same", 1)),
    ], "the link must carry the whole bytes and only a missing transcript is created"
    monkeypatch.undo()
    [(existing, state)] = before.items()
    assert _state(existing) == state, "the worker wrote over an existing transcript"


def test_a_missing_transcripts_folder_raises(tmp_path) -> None:
    workspace = str(tmp_path / "ws")
    init(workspace)
    with pytest.raises(FileNotFoundError):
        summary_worker((workspace, "none", 1))
    assert "SESS-" not in _day_text(workspace)


def test_a_failed_link_raises_and_leaves_no_temp_file(tmp_path, monkeypatch) -> None:
    workspace, _ = _workspace(tmp_path)

    def refuse(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        raise PermissionError(1, "link refused", dst)

    monkeypatch.setattr(os, "link", refuse)
    with pytest.raises(PermissionError):
        summary_worker((workspace, "refused", 1))
    assert os.listdir(os.path.join(workspace, "transcripts")) == [], "a temp file or a transcript stayed"
    assert "SESS-" not in _day_text(workspace)
