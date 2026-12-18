# Copyright 2026 STARGA, Inc.
"""The guard of each row of ``NO_ENTRY_PATH`` that a flag, a corpus state or the caller's view guards.

The sweep runs each entry with one argument set on one template and one MCP
caller (a token bound to a principal that cannot read every namespace), so it
does not reach these rows. Here each row gets its guard: with the guard on, the
named entry reaches the row on the plain twin (measured by the same hook as the
sweep), and with the guard off it does not. With the guard on, the entry refuses
each cause case on the sealed workspace and on its plain twin: 0 opens of a
file of the set, every file under the workspace equal, the refusal of its door
with the cause, and no passphrase or planted token in the answer.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest
from _f6_lists import NO_ENTRY_PATH
from _f6_sites import NAMESPACE_FILE, TOKEN, build
from _f6_sweep import call_child, cause_code, copy, fill, no_leak, pinned, refusal_of, snapshot
from test_encrypted_start_entry_sweep import ENTRIES, _rows_of
from test_encrypted_start_refuses_doors import CASES, GOOD, _as_admin

import mind_mem
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager

#: Two active decisions whose constraint signatures contradict: the scan has a finding to propose a fix for.
_CONTRADICTION = "".join(
    f"\n[D-20261202-00{n}]\nDate: 2026-12-02\nStatus: active\nStatement: We {verb} JWT.\nConstraintSignatures:\n"
    f"- id: CS-00{n}\n  domain: engineering\n  subject: auth\n  modality: {modality}\n  predicate: use\n  object: JWT\n"
    for n, verb, modality in ((1, "must use", "must"), (2, "must not use", "must_not"))
)


def _config(**values: object) -> Callable[[str], None]:
    """A guard that sets dotted keys of ``mind-mem.json``."""

    def apply(ws: str) -> None:
        path = os.path.join(ws, "mind-mem.json")
        with open(path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        for dotted, value in values.items():
            node = cfg
            *parents, leaf = dotted.split("__")
            for key in parents:
                node = node.setdefault(key, {})
            node[leaf] = value
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh)

    return apply


def _findings_in_propose_mode(ws: str) -> None:
    with open(os.path.join(ws, "decisions", "DECISIONS.md"), "a", encoding="utf-8") as fh:
        fh.write(_CONTRADICTION)
    with open(os.path.join(ws, "memory", "intel-state.json"), "w", encoding="utf-8") as fh:
        json.dump({"governance_mode": "propose", "counters": {}}, fh)


def _none(_ws: str) -> None:
    return None


#: row -> (entry, the guard put on the workspace, the MCP caller is unbound). The reason of each row names the same guard.
GUARDED: dict[str, tuple[str, Callable[[str], None], bool]] = {
    "lint.py:lint": ("sub:mm lint", _config(v4__lint__enabled=True), False),
    "intel_scan.py:_generate_proposals": ("module:mind_mem.intel_scan", _findings_in_propose_mode, False),
    "mcp/tools/memory_ops.py:index_stats": ("mcp:index_stats", _none, True),
    "mcp/tools/memory_ops.py:memory_health": ("mcp:memory_health", _none, True),
    "mrs.py:collect_corpus_counts": ("mcp:memory_health", _config(mrs__enabled=True), True),
}


@pytest.fixture(scope="module")
def bases(tmp_path_factory):
    built: dict[str, dict[str, str]] = {}

    def get(mode: str) -> dict[str, str]:
        if mode not in built:
            built[mode] = build(str(tmp_path_factory.mktemp(f"f6-guard-{mode}")), mode)
        return built[mode]

    return get


@pytest.fixture(scope="module")
def guarded(bases, tmp_path_factory):
    """(mode, row, on) -> a template whose plain twin has the guard (when *on*) and whose sealed copy is sealed after it."""
    made: dict[tuple[str, str, bool], dict[str, str]] = {}

    def get(mode: str, row: str, on: bool = True) -> dict[str, str]:
        key = (mode, row, on)
        if key not in made:
            base = bases(mode)
            root = tmp_path_factory.mktemp("f6-guarded")
            plain, ws = str(root / "plain"), str(root / "ws")
            shutil.copytree(base["plain"], plain, symlinks=True)
            if on:
                GUARDED[row][1](plain)
            shutil.copytree(plain, ws, symlinks=True)
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
                assert encrypt_workspace(ws)["failed"] == 0
                EncryptionManager(ws, GOOD).encrypt_file(os.path.join(ws, NAMESPACE_FILE))
            made[key] = {"ws": ws, "plain": plain, "staged": base["staged"], "mode": mode}
        return made[key]

    return get


@contextlib.contextmanager
def _as_unbound(ws: str):
    """A stdio MCP call: no token, so the caller is unbound and its view is the whole workspace."""
    from mind_mem.mcp.infra.workspace import use_workspace

    with patch("mind_mem.mcp.infra.acl.get_access_token", return_value=None), use_workspace(ws):
        yield


def _call(row: str, ws: str, staged: str, tmp_path, unbound: bool) -> tuple[str, dict]:
    entry = GUARDED[row][0]
    kind, target, args = ENTRIES[entry]
    if kind != "mcp":
        return call_child(kind, target, [fill(a, ws, staged) for a in args], ws, tmp_path)
    from _f6_entries import mcp_tools

    import mind_mem.mcp.infra.rate_limit as rate_limit

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    caller = _as_unbound(ws) if unbound else _as_admin(ws)
    with pinned(ws) as seen, caller, contextlib.redirect_stdout(io.StringIO()):
        try:
            answer = str(mcp_tools()[target](**fill(args, ws, staged)))
        except Exception as exc:  # noqa: BLE001 - recorded, then judged
            answer = f"EXC {type(exc).__name__}: {exc}"
    return answer, seen


def test_each_guarded_row_is_a_row_with_no_entry_path_whose_reason_names_this_test() -> None:
    for row in GUARDED:
        assert row in NO_ENTRY_PATH, row
        assert "test_encrypted_start_no_entry_guards" in NO_ENTRY_PATH[row][1], row


@pytest.mark.parametrize("row", sorted(GUARDED))
def test_with_its_guard_on_the_entry_reaches_the_row_and_with_it_off_it_does_not(guarded, tmp_path, monkeypatch, row) -> None:
    _entry, _guard, unbound = GUARDED[row]
    monkeypatch.setenv("HOME", str(tmp_path))  # no file of the host HOME (transcripts, client configs) reaches a child
    reached = {}
    for on in (True, False):
        template = guarded("backend", row, on)
        ws = copy(template, "unsealed", tmp_path / str(on), monkeypatch, None)
        answer, seen = _call(row, ws, template["staged"], tmp_path / str(on), unbound and on)
        reached[on] = row in _rows_of(seen)
        assert reached[on] is on, f"{row} with the guard {'on' if on else 'off'}: reached={reached[on]} -> {answer[:300]}"


@pytest.mark.parametrize("state", ["sealed", "unsealed"])
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("row", sorted(GUARDED))
def test_with_its_guard_on_the_entry_refuses_each_case_and_touches_nothing(guarded, tmp_path, monkeypatch, row, case, state) -> None:
    entry, _guard, unbound = GUARDED[row]
    monkeypatch.setenv("HOME", str(tmp_path))
    template = guarded(case.split(":")[0], row)
    (tmp_path / "run").mkdir()
    ws = copy(template, state, tmp_path / "run", monkeypatch, case)
    before = snapshot(ws)
    answer, seen = _call(row, ws, template["staged"], tmp_path, unbound)
    assert seen["opens"] == [], f"{entry} opened {sorted({f for _p, f in seen['opens']})[:5]} -> {answer[:300]}"
    assert snapshot(ws) == before, f"{entry} changed a file under the workspace -> {answer[:300]}"
    assert no_leak(answer, ws, TOKEN) is None, f"{entry}: {no_leak(answer, ws, TOKEN)}"
    door = "mcp" if entry.startswith("mcp:") else "cli"
    why = refusal_of(door, answer, cause_code(case), ws)
    assert why is None, f"{entry}: {why} -> {answer[:400]}"


def test_each_caller_of_read_direct_source_passes_the_reader_that_its_walk_started() -> None:
    """The guard of the row ``memory_ops.py:_read_direct_source``: it starts a reader of its own only when it gets none."""
    src = Path(mind_mem.__file__).resolve().parent
    calls = []
    for path in sorted(src.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                f = node.func
                if (f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")) == "_read_direct_source":
                    calls.append((path.name, node.lineno, len(node.args) >= 3 or any(k.arg == "read" for k in node.keywords)))
    assert len(calls) == 2, f"the callers changed; search again and name the guard: {calls}"
    assert all(passes for _f, _n, passes in calls), f"a caller passes no reader: {calls}"
