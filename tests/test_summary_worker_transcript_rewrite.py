# Copyright 2026 STARGA, Inc.
"""The summary worker never writes over a transcript another process may hash.

``test_one_transcript_summarised_by_two_processes_is_written_once`` runs two
workers on ONE transcript path. Dedup in ``write_summary`` compares content
hashes, so the test only means "one transcript" while every state of the file
that a concurrent summariser can hash is the same content. The test creates
that transcript before any worker starts, and the worker only creates a
transcript with ``O_EXCL``: it never truncates, rewrites or replaces one.

Two checks hold that rule. The structural test reads the worker source: every
call in it is on a short allow list, and the one open for writing is
``O_WRONLY | O_CREAT | O_EXCL``. The behaviour test runs the worker on a
transcript that exists, twice in one process and twice in one warm worker
process, and the file keeps its bytes, its inode and its mtime.
"""

from __future__ import annotations

import ast
import inspect
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor

import _write_workers
from _write_workers import summary_transcript_bytes, summary_worker

from mind_mem.init_workspace import init

# Every call the worker may make. Anything else (open, io.FileIO, pathlib,
# subprocess, os.truncate, seek, flush, an alias) can write the transcript.
_WORKER_CALLS = frozenset(
    {
        "os.path.join",
        "os.open",
        "os.fdopen",
        "getattr",
        "range",
        "handle.write",
        "out.append",
        "write_summary",
        "summary_transcript_bytes",
    }
)
_BYTES_CALLS = frozenset({"<expr>.encode"})
_MODULE_IMPORTS = frozenset({"__future__", "typing"})
_REQUIRED_FLAGS = {"O_WRONLY", "O_CREAT", "O_EXCL"}
_FORBIDDEN_FLAGS = {"O_TRUNC", "O_APPEND", "O_RDWR"}
_OLD_NS = 1_000_000_000_000_000_000  # 2001-09-09: any write sets a later mtime


def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return "<expr>"


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    [node] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return node


def _calls(node: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def _flag_names(node: ast.expr) -> set[str]:
    return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute) and n.attr.startswith("O_")} | {
        n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("O_")
    }


def _bindings(func: ast.FunctionDef, name: str) -> list[ast.expr]:
    """The values bound to *name* in *func*: assignments and ``with ... as name``."""
    values: list[ast.expr] = []
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            values.append(node.value)
        elif isinstance(node, ast.withitem) and isinstance(node.optional_vars, ast.Name) and node.optional_vars.id == name:
            values.append(node.context_expr)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr)) and _dotted(node.target) == name:
            values.append(ast.Constant(value="rebound"))
    return values


def test_the_worker_opens_a_transcript_for_writing_only_with_o_excl() -> None:
    tree = ast.parse(inspect.getsource(_write_workers))
    module_imports = {n.module for n in tree.body if isinstance(n, ast.ImportFrom)}
    module_imports |= {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    assert module_imports <= _MODULE_IMPORTS, ("a module import can bind a writer the worker calls", module_imports)

    worker = _function(tree, "summary_worker")
    assert not [n for n in ast.walk(worker) if isinstance(n, (ast.Global, ast.Nonlocal))], "the worker keeps state"
    calls = [_dotted(c.func) for c in _calls(worker)]
    assert set(calls) <= _WORKER_CALLS, ("the worker makes a call that can write the transcript", set(calls) - _WORKER_CALLS)
    data_calls = {_dotted(c.func) for c in _calls(_function(tree, "summary_transcript_bytes"))}
    assert data_calls <= _BYTES_CALLS, data_calls

    [os_open] = [c for c in _calls(worker) if _dotted(c.func) == "os.open"]
    assert not os_open.keywords, "os.open takes no dir_fd or other keyword here"
    flags = _flag_names(os_open.args[1])
    assert _REQUIRED_FLAGS <= flags and not flags & _FORBIDDEN_FLAGS, flags
    assert [ast.dump(v) for v in _bindings(worker, "fd")] == [ast.dump(os_open)], "fd is only the O_EXCL descriptor"
    [fdopen] = [c for c in _calls(worker) if _dotted(c.func) == "os.fdopen"]
    assert _dotted(fdopen.args[0]) == "fd", "os.fdopen wraps only the O_EXCL descriptor"
    assert [ast.dump(v) for v in _bindings(worker, "handle")] == [ast.dump(fdopen)]


def _state(path: str) -> tuple[bytes, int, int, int]:
    st = os.stat(path)
    with open(path, "rb") as handle:
        return handle.read(), st.st_dev, st.st_ino, st.st_mtime_ns


def _blocks(workspace: str) -> list[str]:
    folder = os.path.join(workspace, "summaries", "daily")
    text = "".join(open(os.path.join(folder, name), encoding="utf-8").read() for name in sorted(os.listdir(folder)))
    return re.findall(r"^\[SESS-\d{8}-\d{3}\]", text, re.M)


def _workspace_with_transcript(tmp_path) -> tuple[str, str, tuple[bytes, int, int, int]]:
    workspace = str(tmp_path / "ws")
    os.makedirs(os.path.join(workspace, "transcripts"))
    init(workspace)
    transcript = os.path.join(workspace, "transcripts", "t-same-0.jsonl")
    with open(transcript, "xb") as handle:
        handle.write(b"bytes another process wrote and may be hashing\n")
    os.utime(transcript, ns=(_OLD_NS, _OLD_NS))
    return workspace, transcript, _state(transcript)


def test_an_existing_transcript_keeps_its_bytes_in_one_process(tmp_path) -> None:
    workspace, transcript, before = _workspace_with_transcript(tmp_path)
    first = summary_worker((workspace, "same", 1))
    assert _state(transcript) == before, "the first call wrote over an existing transcript"
    second = summary_worker((workspace, "same", 1))
    assert _state(transcript) == before, "the second call in one process wrote over an existing transcript"
    assert first[0] is not None and second == [None], (first, second)
    assert len(_blocks(workspace)) == 1


def test_an_existing_transcript_keeps_its_bytes_in_a_warm_worker_process(tmp_path) -> None:
    workspace, transcript, before = _workspace_with_transcript(tmp_path)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        first = pool.submit(summary_worker, (workspace, "same", 1)).result()
        assert _state(transcript) == before, "the first call wrote over an existing transcript"
        second = pool.submit(summary_worker, (workspace, "same", 1)).result()
    assert _state(transcript) == before, "a later call in a warm process wrote over an existing transcript"
    assert first[0] is not None and second == [None], (first, second)
    assert len(_blocks(workspace)) == 1


def test_the_worker_creates_a_missing_transcript_with_its_bytes(tmp_path) -> None:
    workspace = str(tmp_path / "ws")
    os.makedirs(os.path.join(workspace, "transcripts"))
    init(workspace)
    [sess_id] = summary_worker((workspace, "new", 1))
    with open(os.path.join(workspace, "transcripts", "t-new-0.jsonl"), "rb") as handle:
        assert handle.read() == summary_transcript_bytes("new", 0)
    assert sess_id is not None and len(_blocks(workspace)) == 1
