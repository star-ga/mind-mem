# Copyright 2026 STARGA, Inc.
"""The sweep's programs reach every ``add_parser`` call site in the package: no subcommand can hide from the sweep.

While the sweep builds each program parser (``_f6_entries.PROGRAMS``), a wrapper
records the call site (file, line) of each ``add_parser`` call. That set equals
the AST set of ``add_parser(`` call sites under ``src/mind_mem``. A call site no
parser build reaches fails, and every leaf subcommand has an argv in the sweep.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys

from _f6_entries import PROGRAMS, ROOT_DESTS, SRC, parser_of, sub_argv, subcommands
from _f6_lists import ANSWERS_WITHOUT_STORE


def _ast_sites() -> set[tuple[str, int]]:
    sites = set()
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_parser":
                sites.add((str(path.relative_to(SRC)), node.lineno))
    return sites


def _reached_sites(monkeypatch) -> set[tuple[str, int]]:
    seen: set[tuple[str, int]] = set()
    real = argparse._SubParsersAction.add_parser

    def add_parser(self, *a, **kw):
        frame = sys._getframe(1)
        path = os.path.realpath(frame.f_code.co_filename)
        if path.startswith(str(SRC) + os.sep):
            seen.add((os.path.relpath(path, SRC), frame.f_lineno))
        return real(self, *a, **kw)

    monkeypatch.setattr(argparse._SubParsersAction, "add_parser", add_parser)
    for _kind, _target, way in PROGRAMS.values():
        parser_of(way)
    return seen


def test_every_add_parser_call_site_is_reached_by_a_program_of_the_sweep(monkeypatch) -> None:
    ast_sites = _ast_sites()
    reached = _reached_sites(monkeypatch)
    assert len(ast_sites) > 100, "the AST walk looks truncated"
    missing = sorted(s for s in ast_sites if s not in reached and (s[0], s[1] + 1) not in reached)  # a call over two lines
    assert missing == [], f"add_parser call sites that no program of the sweep reaches: {missing}"


def test_every_leaf_has_an_argv_and_no_list_key_is_a_program_with_subcommands() -> None:
    leaves = []
    for prog, (_kind, _target, way) in PROGRAMS.items():
        subs = subcommands(prog, parser_of(way))
        parents = {p.rsplit(" ", 1)[0] for p, _s in subs}
        leaves += [(p, s) for p, s in subs if p not in parents]
        assert f"sub:{prog}" not in ANSWERS_WITHOUT_STORE
    assert all(sub_argv(p, s) for p, s in leaves)
    for key in ANSWERS_WITHOUT_STORE:  # a key is a leaf, never a program that has subcommands
        program = key.split(":", 1)[1].split(" ")[0] if key.startswith("sub:") else None
        assert program is None or f"sub:{program}" not in ANSWERS_WITHOUT_STORE


#: Folder arguments that name no workspace: dest -> what the folder is.
OTHER_FOLDERS = {
    "out_dir": "the output folder of mm index",
    "directory": "the drop folder of mm inbox-watch",
    "sync_dirs": "folder names inside the vault of mm vault scan",
    "repo": "a code repository of the benchmark",
    "workdir": "the scratch folder of the benchmark",
    "dir": "the chunk folder of mm sync export and import: content-addressed chunk files, not a corpus folder",
    "vault": "the Markdown notes folder that mm inline reads for relation lines; the workspace is the root of the call",
}


def test_every_folder_argument_is_a_root_of_the_sweep_or_has_a_reason() -> None:
    words = {"workspace", "ws", "vault", "repo", "root", "folder", "dir", "dirs", "directory", "workdir"}
    found = set()
    for prog, (_kind, _target, way) in PROGRAMS.items():
        parser = parser_of(way)
        for sub in [parser, *(s for _p, s in subcommands(prog, parser))]:
            args = [a for a in sub._actions if not isinstance(a, argparse._SubParsersAction)]
            found |= {a.dest for a in args if words & set(a.dest.lower().split("_"))}
    assert found == {*ROOT_DESTS, *OTHER_FOLDERS}


def test_control_a_program_left_out_of_the_registry_is_red(monkeypatch) -> None:
    import _f6_entries

    monkeypatch.delitem(_f6_entries.PROGRAMS, "compiled_truth")
    reached = _reached_sites(monkeypatch)
    assert any(path == "compiled_truth.py" for path, _line in _ast_sites() - reached)
