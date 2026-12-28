# Copyright 2026 STARGA, Inc.
"""Recall stage trace: every hook is load-bearing, costs nothing unbound, and adds no line of its own.

The hook-removal mutants copy the package, delete one hook from the copy and
run the trace in a subprocess against it, so the mutant is the real source
with one call taken out. Two traces built in separate processes with
different hash seeds are the positive control.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _stage_trace_fixture import BUILDER_PATH, ROOT, keep_env

from mind_mem.stage_trace import STAGES

pytestmark = pytest.mark.timeout(600)

SRC = ROOT / "src" / "mind_mem"
WORKER = ROOT / "tests" / "_stage_trace_worker.py"

# (file, hook text, the same text with the hook taken out, lexical leg, what goes missing)
HOOKS: tuple[tuple[str, str, str, str, str], ...] = (
    ("sqlite_index.py", 'stage_trace.seen("normalise", _match_terms, "fts5")', "_match_terms", "fts5", "normalise"),
    ("_recall_core.py", 'stage_trace.seen("normalise", query_tokens, "scan")', "query_tokens", "scan", "normalise"),
    ("hybrid_recall.py", "stage_trace.carry(bind_current(self._bm25_search))", "bind_current(self._bm25_search)", "fts5", "normalise"),
    ("hybrid_recall.py", 'stage_trace.seen("retrieve.bm25", bm25_results)', "bm25_results", "fts5", "retrieve.bm25"),
    ("hybrid_recall.py", 'stage_trace.seen("retrieve.vector", vec_results)', "vec_results", "fts5", "retrieve.vector"),
    (
        "hybrid_recall.py",
        'stage_trace.seen("admit.bm25", self._admit(bm25_results, workspace, leg=Leg.BM25, overrides=_live))',
        "self._admit(bm25_results, workspace, leg=Leg.BM25, overrides=_live)",
        "fts5",
        "admit.bm25",
    ),
    (
        "hybrid_recall.py",
        'stage_trace.seen("admit.vector", self._admit(vec_results, workspace, leg=Leg.VECTOR, overrides=_live))',
        "self._admit(vec_results, workspace, leg=Leg.VECTOR, overrides=_live)",
        "fts5",
        "admit.vector",
    ),
    ("hybrid_recall.py", 'stage_trace.seen("fuse", fused)', "fused", "fts5", "fuse"),
    ("hybrid_recall.py", 'stage_trace.seen("rerank", result)', "result", "fts5", "rerank"),
)
FAN_OUT = ("hybrid_recall.py", "stage_trace.fan_out(queries)", "len(queries)")
SERVICE = ("_recall_core.py", "stage_trace.service(llm_url)", "llm_url")

# Each shared file, and the lines that name the trace outside of a hook: the import, and in the CLI the registration.
SHARED: dict[str, tuple[str, ...]] = {
    "_recall_core.py": ("from . import stage_trace",),
    "hybrid_recall.py": ("from . import stage_trace, vector_inertness",),
    "sqlite_index.py": ("from . import stage_trace",),
    "mm_cli.py": (
        "from mind_mem.mm_cli_stage_trace import add_stage_trace_parser  # trace-run, trace-diff (recall stage trace)",
        "for _register in (add_review_parser, add_seal_parser, add_integrity_parser, add_mm_commands, add_stage_trace_parser):",
    ),
}


def _run(pkg_root: Path, tmp: Path, mode: str, lexical: str, expansion: bool = False, seed: str = "0") -> dict:
    env = keep_env()
    env["PYTHONPATH"] = str(pkg_root)
    env["PYTHONHASHSEED"] = seed
    out = tmp / f"run-{mode}-{lexical}-{int(expansion)}-{seed}-{pkg_root.name}"
    out.mkdir()
    proc = subprocess.run(
        [sys.executable, str(WORKER), mode, lexical, "1" if expansion else "0", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(out),
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.split("@@RESULT@@")[-1])


def _mutant(tmp: Path, edits: list[tuple[str, str, str]]) -> Path:
    root = tmp / "pkg"
    shutil.copytree(SRC, root / "mind_mem", ignore=shutil.ignore_patterns("__pycache__"))
    for name, old, new in edits:
        path = root / "mind_mem" / name
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1, (name, old)
        path.write_text(text.replace(old, new), encoding="utf-8")
    return root


@pytest.mark.parametrize("hook", HOOKS, ids=[f"{h[0]}:{h[4]}" for h in HOOKS])
def test_removing_a_hook_loses_its_stage(hook: tuple[str, str, str, str, str], tmp_path: Path) -> None:
    name, old, new, lexical, lost = hook
    result = _run(_mutant(tmp_path, [(name, old, new)]), tmp_path, "trace", lexical)
    for qid, (status, _reason, seen) in result.items():
        assert lost not in seen, (qid, seen)
        assert seen == [s for s in STAGES if s != lost], (qid, seen)


def test_removing_the_fan_out_hook_loses_the_fan_out_mark(tmp_path: Path) -> None:
    live = _run(SRC.parent, tmp_path, "trace", "fts5", expansion=True)
    assert {(s, r) for s, r, _ in live.values()} == {("unverified", "fan-out not traced")}, live
    mutant = _run(_mutant(tmp_path, [FAN_OUT]), tmp_path, "trace", "fts5", expansion=True)
    # Without the mark, a fanned query records the final stage alone and is never "fan-out not
    # traced"; the vector-stage rule still keeps it from reading as ok, under another reason.
    assert "fan-out not traced" not in {r for _s, r, _ in mutant.values()}
    assert {tuple(st) for _s, _r, st in mutant.values()} == {("final",)}, mutant


@pytest.mark.parametrize("lexical", ["fts5", "scan"])
def test_unbound_recall_output_is_identical_to_the_pipeline_with_no_hooks(lexical: str, tmp_path: Path) -> None:
    base = _mutant(tmp_path, [(n, o, w) for n, o, w, *_ in HOOKS] + [FAN_OUT, SERVICE])
    assert all("stage_trace." not in (base / "mind_mem" / n).read_text(encoding="utf-8") for n in SHARED)
    assert _run(SRC.parent, tmp_path, "serve", lexical) == _run(base, tmp_path, "serve", lexical)


@pytest.mark.parametrize("lexical", ["fts5", "scan"])
def test_two_processes_with_different_hash_seeds_trace_equal(lexical: str, tmp_path: Path) -> None:
    traces = []
    for seed in ("1", "2"):
        out = tmp_path / f"seed{seed}"
        out.mkdir()
        env = keep_env()
        env["PYTHONHASHSEED"] = seed
        subprocess.run([sys.executable, str(BUILDER_PATH), "--out", str(out), "--lexical", lexical], check=True, env=env, timeout=120)
        env["MIND_MEM_WORKSPACE"] = str(out / "workspace")
        run = subprocess.run(
            [sys.executable, "-m", "mind_mem.mm_cli", "trace-run", "--queries", str(out / "queries.json"), "--out", str(out / "t.json")],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=300,
        )
        assert run.returncode == 0 and "recall stage trace written" in run.stdout, run.stderr[-2000:]
        traces.append(out / "t.json")
    diff = subprocess.run(
        [sys.executable, "-m", "mind_mem.mm_cli", "trace-diff", str(traces[0]), str(traces[1])],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=keep_env(),
        timeout=120,
    )
    assert diff.returncode == 0, diff.stdout
    assert diff.stdout.startswith("equal: 10 queries, 80 stages compared")
    doc = json.loads(traces[0].read_text(encoding="utf-8"))
    assert doc["lexical"] == lexical and {q["status"] for q in doc["queries"]} == {"ok"}
    assert [p["probe"] for p in doc["probes"]] == (["probe.log", "probe.cosine"] if lexical == "scan" else ["probe.cosine"])


def _lines_of_the_trace(name: str, text: str) -> list[str]:
    """The lines of *text* that name the trace once each hook is taken out; a hook that takes a line of its own is an error."""
    for path, old, new, *_ in (*HOOKS, FAN_OUT, SERVICE):
        if path == name:
            assert text.count(old) == 1 and "\n" not in old, (name, old)
            before = text
            text = text.replace(old, new)
            (line,) = [n for o, n in zip(before.splitlines(), text.splitlines()) if o != n]
            assert line.strip() not in ("", new), f"{name}: the hook {old!r} takes a line of its own"
    return [line.strip() for line in text.splitlines() if "stage_trace" in line]


@pytest.mark.parametrize("name", sorted(SHARED))
def test_no_shared_file_grows_for_a_hook(name: str) -> None:
    """A hook is a call inside of a line that was there: the trace adds the listed lines to a shared file and no other."""
    assert tuple(_lines_of_the_trace(name, (SRC / name).read_text(encoding="utf-8"))) == SHARED[name]


def test_control_a_line_that_the_trace_adds_is_red() -> None:
    text = (SRC / "hybrid_recall.py").read_text(encoding="utf-8")
    place = "            _live = live_statuses(workspace)\n"
    assert text.count(place) == 1
    more = text.replace(place, place + "            stage_trace.fan_out([])\n")
    assert tuple(_lines_of_the_trace("hybrid_recall.py", more)) != SHARED["hybrid_recall.py"]
    hook = 'stage_trace.seen("fuse", fused)'
    alone = text.replace(hook, "fused").replace(place, f"{place}            {hook}\n")
    with pytest.raises(AssertionError, match="a line of its own"):
        _lines_of_the_trace("hybrid_recall.py", alone)
