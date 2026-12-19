# Copyright 2026 STARGA, Inc.
"""A recall releases the file descriptors that it opens.

With the cyclic garbage collector off, a store that a recall opens and never
closes keeps its descriptors until the process ends. Each cell runs many
recalls in one process and counts, for each file under the workspace, the
descriptors open after the first 10 calls and after the last one: the two
counts must be equal. The control puts the leak back (the close removed) and
must show the growth, and the replies of both runs must be equal.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import sys
import types
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from mind_mem import recall_call_stores, sqlite_index
from mind_mem._recall_core import recall
from mind_mem.init_workspace import init
from mind_mem.mcp.infra.workspace import use_workspace

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts descriptors through /proc/self/fd")

CALLS = 200


def _workspace(tmp_path: Path, backend: str | None = None, name: str = "ws") -> str:
    ws = tmp_path / name
    init(str(ws))
    with open(ws / "decisions" / "DECISIONS.md", "a", encoding="utf-8") as f:
        for i in range(30):
            f.write(f"[D-20261201-{i:03d}]\nType: Decision\nStatement: plan number {i} about the harbour\nStatus: active\n\n")
    if backend is not None:
        config = json.loads((ws / "mind-mem.json").read_text(encoding="utf-8"))
        config.setdefault("recall", {})["backend"] = backend
        (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
        sqlite_index.build_index(str(ws), incremental=False)
    return str(ws)


def _open_under(root: str) -> Counter[str]:
    out: Counter[str] = Counter()
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):
            target = os.readlink(f"/proc/self/fd/{fd}")
            if target.startswith(root.rstrip(os.sep) + os.sep):
                out[os.path.relpath(target, root)] += 1
    return out


@contextlib.contextmanager
def _collector_off() -> Iterator[None]:
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()


def _run(root: str, call: Callable[[int], Any], calls: int = CALLS) -> tuple[Counter[str], Counter[str], list[str]]:
    replies = []
    with _collector_off():
        for i in range(calls):
            replies.append(json.dumps(call(i), sort_keys=True, default=str))
            if i == 9:
                first = _open_under(root)
        last = _open_under(root)
    return first, last, replies


def _core(ws: str) -> Callable[[int], Any]:
    return lambda i: [(h.get("_id"), h.get("score")) for h in recall(ws, f"harbour plan {i % 7}", limit=5)]


def _mcp(ws: str, monkeypatch: pytest.MonkeyPatch) -> Callable[[int], Any]:
    from mind_mem.mcp.tools.recall import _recall_impl

    monkeypatch.setenv("MIND_MEM_WORKSPACE", ws)

    def call(i: int) -> Any:
        with use_workspace(ws):
            reply = json.loads(_recall_impl(f"harbour plan {i}"))
        hits = reply.get("results", reply) if isinstance(reply, dict) else reply
        return [h.get("_id") for h in hits]

    return call


def _leak(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control: each close that this row adds, taken out again."""
    monkeypatch.setattr(recall_call_stores, "close_with_call", lambda store: store)
    no_close = types.SimpleNamespace(**{k: getattr(contextlib, k) for k in dir(contextlib) if not k.startswith("__")})
    no_close.closing = contextlib.nullcontext
    monkeypatch.setattr(sqlite_index, "contextlib", no_close)


@pytest.mark.parametrize("backend", [None, "sqlite", "hybrid"], ids=["scan", "indexed", "hybrid"])
def test_core_recall_leaves_no_descriptor_open(tmp_path: Path, backend: str | None) -> None:
    ws = _workspace(tmp_path, backend)
    first, last, _ = _run(ws, _core(ws))
    assert last == first


@pytest.mark.parametrize("backend", [None, "sqlite", "hybrid"], ids=["scan", "indexed", "hybrid"])
def test_mcp_recall_leaves_no_descriptor_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str | None) -> None:
    ws = _workspace(tmp_path, backend)
    first, last, _ = _run(ws, _mcp(ws, monkeypatch))
    assert last == first


_CONTROL = """
import json, resource, sys
import pytest
import test_recall_releases_descriptors as t
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
room = hard if hard != resource.RLIM_INFINITY else 4096
resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(room, 4096)), hard))
calls = t.CALLS if min(room, 4096) >= 2048 else 60  # the leaking run holds about 6 descriptors a call
ws = sys.argv[1]
closed = t._run(ws, t._core(ws), calls)
with pytest.MonkeyPatch.context() as m:
    t._leak(m)
    leaked = t._run(ws, t._core(ws), calls)
print(json.dumps([[dict(closed[0]), dict(closed[1]), closed[2]], [dict(leaked[0]), dict(leaked[1]), leaked[2]]]))
"""


def test_control_with_the_close_removed_grows_and_replies_are_equal(tmp_path: Path) -> None:
    """Run in a child process: the leaking run holds about 1,200 descriptors, which a full suite in one process cannot spare."""
    import subprocess

    ws = _workspace(tmp_path)
    here = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(here.parent / "src"), str(here)]))
    out = subprocess.run([sys.executable, "-c", _CONTROL, ws], capture_output=True, text=True, encoding="utf-8", env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    (first, last, closed), (first_leak, last_leak, leaked) = json.loads(out.stdout.strip().splitlines()[-1])
    assert last == first
    grown = {k for k in last_leak if last_leak[k] > first_leak.get(k, 0)}
    assert ".mind-mem/block_meta.db" in grown and ".mind-mem-index/recall.db" in grown, (first_leak, last_leak)
    assert leaked == closed


def test_an_error_inside_a_recall_leaves_no_descriptor_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem import _recall_core

    ws = _workspace(tmp_path)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("injected inside a recall")

    monkeypatch.setattr(_recall_core, "_apply_post_filters", boom)

    def call(i: int) -> str:
        with pytest.raises(RuntimeError, match="injected"):
            recall(ws, "harbour plan", limit=5)
        return "raised"

    first, last, _ = _run(ws, call, calls=60)
    assert last == first


def test_more_workspaces_than_the_cache_holds_stay_at_the_bound(tmp_path: Path) -> None:
    bound = sqlite_index._CONN_MANAGER_CACHE_MAX
    spaces = [_workspace(tmp_path, "sqlite", name=f"ws{n}") for n in range(bound + 6)]
    with _collector_off():
        for _ in range(3):
            for ws in spaces:
                recall(ws, "harbour plan", limit=5)
        holding = [ws for ws in spaces if _open_under(ws)]
    assert len(holding) <= bound, len(holding)
    assert not any(_open_under(ws) for ws in spaces[:6])  # the least recently used ones were closed on eviction


def test_the_close_adds_no_file_read_and_no_clock_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    ws = _workspace(tmp_path)
    recall(ws, "harbour plan", limit=5)

    def measure() -> tuple[list[str], int]:
        opened: list[str] = []
        clocks = Counter[str]()
        real = {name: getattr(time, name) for name in ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns")}

        def hook(event: str, args: tuple[Any, ...]) -> None:
            if active and event == "open" and isinstance(args[0], str) and args[0].startswith(ws):
                opened.append(os.path.relpath(args[0], ws))

        with monkeypatch.context() as m:
            for name, fn in real.items():
                m.setattr(time, name, lambda fn=fn, name=name: (clocks.update([name]), fn())[1])
            sys.addaudithook(hook)
            active.append(True)
            try:
                recall(ws, "harbour plan", limit=5)
            finally:
                active.pop()
        return sorted(opened), sum(clocks.values())

    active: list[bool] = []
    closed = measure()
    with monkeypatch.context() as m:
        _leak(m)
        leaked = measure()
    assert closed == leaked


_GARBAGE = b"not a sqlite file" * 400


def test_a_corrupt_block_metadata_store_leaves_no_descriptor_open(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    store = Path(ws) / ".mind-mem" / "block_meta.db"
    store.parent.mkdir(exist_ok=True)
    store.write_bytes(_GARBAGE)
    first, last, replies = _run(ws, _core(ws))
    assert last == first
    assert all(json.loads(r) for r in replies)  # the reply is still served


def test_a_corrupt_index_on_the_hybrid_leg_leaves_no_descriptor_open(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, "hybrid")
    index = Path(ws) / ".mind-mem-index"
    for name in ("recall.db-wal", "recall.db-shm"):
        (index / name).unlink(missing_ok=True)
    (index / "recall.db").write_bytes(_GARBAGE)
    first, last, replies = _run(ws, _core(ws), calls=100)
    assert last == first
    assert all(json.loads(r) for r in replies)


def test_recall_keeps_its_public_signature() -> None:
    import inspect

    params = list(inspect.signature(recall).parameters)
    assert recall.__name__ == "recall" and params[:3] == ["workspace", "query", "limit"], params
