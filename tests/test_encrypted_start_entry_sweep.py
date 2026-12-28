# Copyright 2026 STARGA, Inc.
"""The entry sweep: every registered entry refuses a failed encrypted start, and reads only through the seam.

The entries come from their registries (see ``tests/_f6_entries.py``): each MCP
tool and each of its argument sets, each REST route, each HTTP transport route,
each console script, each ``python -m`` module, and each subcommand of each
argparse program (taken from the parser object). Each in-process entry runs
every cause case (4 with the ``encrypted`` backend, 3 with the passphrase alone);
each CLI entry runs the three selection cases, and one subcommand of each
program runs all seven: with all seven on each CLI entry the measured series
time of the sweep is 30.8 minutes on the build node, above the 30-minute rule.
Each case runs on the sealed workspace and on its plain
twin with the same selection. Each call must open no corpus file (namespace
roots too), change no file under the workspace (corpus and derived files), build
no plain store outside the factory, answer with the refusal of its door and the
cause code (or be on the list of answers without the store), and answer with no
passphrase and no planted token. With the good passphrase, every open of a
corpus file is in a store, the seam or a row of the table (run-time pin). On the
plain twin every entry reaches store work, or is on a measured list.
"""

from __future__ import annotations

import json
import ntpath
import os
import posixpath
from collections import Counter

import _header_reads
import pytest
from _f6_entries import (
    GRPC_CALLS,
    MCP_ARG_SETS,
    MODULE_ARGV,
    NOT_CALLED,
    PROGRAMS,
    REST_ARG_SETS,
    SUB_ARGV,
    SUB_NOT_CALLED,
    console_scripts,
    main_modules,
    mcp_kwargs,
    mcp_resources,
    mcp_tools,
    parser_of,
    rest_routes,
    sub_argv,
    subcommands,
)
from _f6_lists import ANSWERS_WITHOUT_STORE, NO_ENTRY_PATH, NO_STORE_WORK, READER_ROWS
from _f6_order import pin_problems, src_name
from _f6_sites import TOKEN, build
from _f6_sweep import (
    SELECTION,
    call_child,
    call_grpc,
    call_http,
    call_mcp,
    call_resource,
    call_rest,
    cause_code,
    copy,
    fill,
    no_leak,
    pinned,
    refusal_of,
    snapshot,
)
from test_encrypted_start_refuses_doors import CASES

_PROGRAM_TARGETS = {target for _kind, target, _way in PROGRAMS.values()}
#: One subcommand of each program runs all seven cause cases.
_FULL_CAUSES = frozenset(
    {"sub:mm recall", "sub:sqlite_index build", "sub:backup_restore export", "sub:bench.ab_cli selfcheck"}
    | {"sub:baseline_snapshot freeze", "sub:compiled_truth load"}
)
#: The doors that answer over the network (a body with the code and the cause); every other door is a CLI.
NETWORK = ("mcp", "rest", "http", "resource", "grpc")
PINNED_AUDIT = "sub:mm audit-pinned"


def _entries() -> dict[str, tuple]:
    """entry id -> how to call it."""
    from mind_mem import http_transport

    out: dict[str, tuple] = {}
    for name, fn in sorted(mcp_tools().items()):
        for i, kwargs in enumerate([mcp_kwargs(name, fn), *MCP_ARG_SETS.get(name, [])]):
            out[f"mcp:{name}" + (f"#{i}" if i else "")] = ("mcp", name, kwargs)
    for method, path in rest_routes():
        for i, body in enumerate([None, *REST_ARG_SETS.get(path, [])] if method == "POST" else [None]):
            out[f"rest:{method} {path}" + (f"#{i}" if i else "")] = ("rest", f"{method} {path}", body)
    for route in http_transport.ROUTES:
        out[f"http:{route.handler.__name__}"] = ("http", route.handler.__name__)
    for uri in sorted(mcp_resources()):
        out[f"resource:{uri}"] = ("resource", uri)
    for entry in GRPC_CALLS:
        out[entry] = ("grpc", entry)
    for name, target in sorted(console_scripts().items()):
        if target not in _PROGRAM_TARGETS:
            out[f"script:{name}"] = ("script", target, MODULE_ARGV.get(target.split(":", 1)[0], []))
    for module in main_modules():
        if module not in _PROGRAM_TARGETS:
            out[f"module:{module}"] = ("module", module, MODULE_ARGV.get(module, []))
    for prog, (kind, target, way) in PROGRAMS.items():
        subs = subcommands(prog, parser_of(way))
        parents = {p.rsplit(" ", 1)[0] for p, _s in subs}
        for path, sub in subs:
            if path not in parents:
                out[f"sub:{path}"] = (kind, target, sub_argv(path, sub))
    out["sub:sqlite_index build --full"] = ("module", "mind_mem.sqlite_index", SUB_ARGV["sqlite_index build --full"])
    out["sub:mm graph-backfill --list-pending"] = ("script", "mind_mem.mm_cli:main", ["graph-backfill", "--list-pending"])
    return out


ENTRIES = _entries()
_SKIP = {**NOT_CALLED, **{f"sub:{k}": v for k, v in SUB_NOT_CALLED.items()}}


def _cases(entry: str) -> list[str]:
    if ENTRIES[entry][0] in NETWORK or entry in _FULL_CAUSES:
        return list(CASES)
    return list(SELECTION)


PARAMS = [(e, c, s) for e in ENTRIES for c, s in _header_reads.refusal_cases(_cases(e))]


@pytest.fixture(scope="module")
def templates(tmp_path_factory):
    built: dict[str, dict[str, str]] = {}

    def get(mode: str) -> dict[str, str]:
        if mode not in built:
            built[mode] = build(str(tmp_path_factory.mktemp(f"f6-sweep-{mode}")), mode)
        return built[mode]

    return get


def run(entry: str, ws: str, staged: str, tmp_path, watch: set[str] | None = None) -> tuple[str, dict]:
    spec = ENTRIES[entry]
    kind = spec[0]
    if kind in NETWORK:
        with pinned(ws, watch) as seen:
            if kind == "mcp":
                answer = call_mcp(spec[1], spec[2], ws, staged)
            elif kind == "rest":
                answer = call_rest(spec[1], spec[2], ws, staged)
            elif kind == "resource":
                answer = call_resource(spec[1], ws, staged)
            elif kind == "grpc":
                answer = call_grpc(spec[1], ws, staged)
            else:
                answer = call_http(spec[1], ws, staged)
        return answer, seen
    return call_child(kind, spec[1], [fill(a, ws, staged) for a in spec[2]], ws, tmp_path, watch=watch)


def _door(entry: str) -> str:
    kind = ENTRIES[entry][0]
    return kind if kind in NETWORK else "cli"


@pytest.mark.parametrize(("entry", "case", "state"), PARAMS)
def test_each_entry_refuses_each_case_and_touches_nothing(templates, tmp_path, monkeypatch, entry, case, state) -> None:
    if entry in _SKIP:
        pytest.skip(f"not called: {_SKIP[entry]}")
    template = templates(case.split(":")[0])
    ws = copy(template, state, tmp_path, monkeypatch, case)
    before = snapshot(ws)
    answer, seen = run(entry, ws, template["staged"], tmp_path)
    assert seen["opens"] == [], f"{entry} opened {sorted({f for _p, f in seen['opens']})[:5]} -> {answer[:300]}"
    assert snapshot(ws) == before, f"{entry} changed a file under the workspace -> {answer[:300]}"
    assert not [f for f in seen["built"] if not f.startswith(("storage/__init__.py", "block_store_encrypted.py"))], seen["built"]
    assert no_leak(answer, ws, TOKEN) is None, f"{entry}: {no_leak(answer, ws, TOKEN)}"
    if entry == PINNED_AUDIT:
        response = json.loads(answer)
        assert response["rc"] == 0 and "audit-pinned: no models pinned" in response["out"], answer
        assert seen["built"] == seen["readers"] == seen["events"] == [] and seen["kdf"] == 0
    elif entry not in ANSWERS_WITHOUT_STORE:
        why = refusal_of(_door(entry), answer, cause_code(case), ws)
        assert why is None, f"{entry}: {why} -> {answer[:400]}"
        if _door(entry) != "cli":  # a network answer names no path of the workspace or its key folder
            assert ws not in answer and os.path.dirname(ws) not in answer, f"{entry}: a path in the answer -> {answer[:400]}"


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_with_the_good_passphrase_each_corpus_open_is_a_store_the_seam_or_a_row(templates, tmp_path, monkeypatch, entry) -> None:
    """The run-time pin: the first src frame of each corpus open, and each frame that builds the plain store."""
    if entry in _SKIP:
        pytest.skip(f"not called: {_SKIP[entry]}")
    template = templates("backend")
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    _answer, seen = run(entry, ws, template["staged"], tmp_path)
    problems = pin_problems(seen)
    _record_pin(entry, problems)
    assert problems == [], f"{entry}: {problems}"
    assert not [f for f in seen["built"] if not f.startswith(("storage/__init__.py", "block_store_encrypted.py"))], seen["built"]


def _record_pin(entry: str, problems: list[str]) -> None:
    path = os.environ.get("F6_RECORD_PIN")
    if path:  # the measurement of the frame and order rules
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("".join(f"{entry}\t{p}\n" for p in problems))


#: The rows that the plain-twin run of each entry reached, by entry: filled by the per-entry test, read by the union test.
_REACHED: dict[str, set[str]] = {}
REACH = [e for e in ENTRIES if e not in _SKIP]


def _reach(entry: str, template: dict, tmp_path, monkeypatch) -> tuple[bool, set[str]]:
    """One run of *entry* on the plain twin with the good passphrase: whether it did store work, and the rows it reached.

    The host HOME holds no file that an entry reads (transcripts, client configs): HOME is an empty folder of the run.
    """
    ws = copy(template, "unsealed", tmp_path, monkeypatch, None)  # plaintext files and a store that starts
    if _door(entry) == "cli":
        kind, target, argv = ENTRIES[entry]
        env = {"MIND_MEM_WORKSPACE": ws}
        seen = call_child(kind, target, [fill(a, ws, template["staged"]) for a in argv], ws, tmp_path, env=env)[1]
    else:
        seen = run(entry, ws, template["staged"], tmp_path)[1]
    return bool(seen["opens"] or seen["built"] or seen.get("readers")), _rows_of(seen)


@pytest.mark.parametrize("entry", REACH)
def test_on_the_plain_twin_each_entry_reaches_store_work(templates, tmp_path, monkeypatch, entry) -> None:
    reached, _REACHED[entry] = _reach(entry, templates("backend"), tmp_path, monkeypatch)
    if entry == PINNED_AUDIT:
        assert not reached and not _REACHED[entry], "the audit started the store or reached a reader"
    else:
        assert reached or entry.split("#")[0] in NO_STORE_WORK, f"{entry} did no store work on the plain twin and is not on the list"


def test_the_union_of_the_plain_twin_runs_runs_each_reader_row(templates, tmp_path_factory) -> None:
    """The rows of every entry's run above, in this session; an entry with no record (a selected run) runs here."""
    rows: Counter[str] = Counter()
    for entry in REACH:
        if entry not in _REACHED:
            with pytest.MonkeyPatch.context() as mp:
                _REACHED[entry] = _reach(entry, templates("backend"), tmp_path_factory.mktemp("reach"), mp)[1]
        rows.update(_REACHED[entry])
    if os.environ.get("F6_RECORD_REACH"):
        with open(os.environ["F6_RECORD_REACH"], "w", encoding="utf-8") as fh:
            fh.write("\n".join(sorted(rows)))
    missing = sorted(r for r in READER_ROWS if r not in rows and r not in NO_ENTRY_PATH)
    assert missing == [], f"reader rows that no entry reaches and that are not listed: {missing}"
    stale = sorted(r for r in NO_ENTRY_PATH if r in rows)
    assert stale == [], f"rows listed as having no entry path that an entry reaches: {stale}"


def _rows_of(seen: dict) -> set[str]:
    """The rows a run reached: each frame that started the seam, and the reader frame of each corpus open."""
    return {
        *seen.get("readers", []),
        *(f for _p, f in seen["opens"]),
        *(e[2] for e in seen.get("events", []) if e[0] in ("start", "shared")),
    }


@pytest.mark.parametrize(("paths", "src"), [(posixpath, "/r/src/mind_mem"), (ntpath, "C:\\r\\src\\mind_mem")])
def test_a_frame_name_has_the_spelling_of_the_rows_on_every_system(paths, src) -> None:
    assert src_name(paths.join(src, "mcp", "tools", "governance.py"), src, paths) == "mcp/tools/governance.py"
    assert src_name(paths.join(src + "_other", "governance.py"), src, paths) == ""


def test_the_lists_name_only_registered_entries_and_the_registries_are_full() -> None:
    names = {e.split("#")[0] for e in ENTRIES}
    assert set(NOT_CALLED) <= names and {f"sub:{k}" for k in SUB_NOT_CALLED} <= names
    assert set(ANSWERS_WITHOUT_STORE) <= set(ENTRIES) and set(NO_STORE_WORK) <= names
    assert sum(e.startswith("sub:mm ") for e in ENTRIES) > 80, "the mm parser looks truncated"
    assert len(ENTRIES) > 290, "a registry looks truncated; the sweep would be vacuous"


@pytest.mark.parametrize(
    "entry",
    ["mcp:recall", "rest:POST /v1/recall", "http:_handle_query", "sub:mm recall", "sub:sqlite_index build", "module:mind_mem.intel_scan"],
)
def test_control_with_the_good_passphrase_a_reading_entry_opens_the_corpus(templates, tmp_path, monkeypatch, entry) -> None:
    template = templates("backend")
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    _answer, seen = run(entry, ws, template["staged"], tmp_path)
    assert seen["opens"], f"{entry} opened no corpus file with the good passphrase -> {_answer[:300]}"


def test_control_a_reader_with_no_start_planted_in_a_swept_entry_is_red(templates, tmp_path, monkeypatch) -> None:
    """A planted raw open of SIGNALS.md with no start in the recent window of propose_update is seen by the sweep."""
    import mind_mem.mcp.tools.governance as governance

    def planted(ws: str, *, now=None):
        with open(os.path.join(ws, "intelligence", "SIGNALS.md"), "rb") as fh:
            fh.read(1)
        return []

    import mind_mem.mcp.infra.workspace as door

    monkeypatch.setattr(governance, "_recent_statements", planted)
    monkeypatch.setattr(door, "_door_refusal", lambda tool_name, roots=(): None)  # and no door start in front of it
    template = templates("backend")
    ws = copy(template, "sealed", tmp_path, monkeypatch, "backend:short-passphrase")
    _answer, seen = run("mcp:propose_update#1", ws, template["staged"], tmp_path)
    assert [f for _p, f in seen["opens"]] == ["mcp/tools/governance.py:propose_update"]  # the first src frame: the caller of the plant


def _plant(name: str, read_ws: str) -> object:
    """A function whose frame is in ``mcp/tools/governance.py`` (compiled with that file name) that parses a corpus file with no start."""
    from _f6_sweep import SRC

    code = f"def {name}(ws, *, now=None):\n    from mind_mem.block_parser import parse_file\n"
    code += f"    parse_file(ws + '/{read_ws}')\n    return []\n"
    scope: dict = {}
    exec(compile(code, os.path.join(SRC, "mcp", "tools", "governance.py"), "exec"), scope)  # noqa: S102 - a fixed test plant
    return scope[name]


@pytest.mark.parametrize(
    ("name", "rule"), [("_recent_statements", "order: mcp/tools/governance.py:_recent_statements"), ("f6_planted", "frame: ")]
)
def test_control_a_parsed_read_with_no_start_of_its_own_behind_the_door_is_red(templates, tmp_path, monkeypatch, name, rule) -> None:
    """With the good passphrase: a row with its start removed (order rule), and a reader that is no row (frame rule)."""
    import mind_mem.mcp.tools.governance as governance

    monkeypatch.setattr(governance, "_recent_statements", _plant(name, "intelligence/SIGNALS.md"))
    template = templates("backend")
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    _answer, seen = run("mcp:propose_update#1", ws, template["staged"], tmp_path)
    assert any(p.startswith(rule) for p in pin_problems(seen)), pin_problems(seen)
