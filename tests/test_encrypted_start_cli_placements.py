# Copyright 2026 STARGA, Inc.
"""Where a CLI entry finds its workspace: each placement of the current folder and ``MIND_MEM_WORKSPACE`` refuses a failed start.

The roots of an entry come from its parser object, an optional root argument
too: an argument whose value is the workspace (``$WS`` in its argv). In P1 and
P2 the first and only store start is the one of the target, so a door that
starts another folder is red, also when its body refuses later. Placements,
each on a copy of the template:

* P1 FOREIGN: the current folder is a new empty folder, ``MIND_MEM_WORKSPACE``
  is unset, and only the root argument names the workspace. An entry with no
  root argument has no workspace there: it makes no key folder in the foreign
  folder and opens no file of the template.
* P2 DECOY: the current folder and the variable name a second workspace that
  starts well; the target has a damaged salt and is named by the root argument.
  The answer names the cause ``salt_damaged`` and the target.
* P3: the foreign folder, and the variable names the workspace.
* P4: the current folder is the workspace, and the variable is unset. An
  optional root argument is left out here in one more run: its default is the
  current folder.
* P5: the root argument names a good workspace, and the current folder holds
  a corpus folder with a damaged salt: it is not a root, so it does not refuse
  and gets no key material.

Each refusal is a non-zero exit, an ``ERROR:`` line with the cause and the
workspace, and no traceback; and the call opens no corpus file, changes no file
under the workspace, and answers with no passphrase and no planted token.
"""

from __future__ import annotations

import os
import shutil

import pytest
from _f6_entries import PROGRAMS, optional_root, parser_of, subcommands
from _f6_lists import ANSWERS_WITHOUT_STORE
from _f6_sites import TOKEN, build
from _f6_sweep import call_child, cli_refusal, copy, fill, no_leak, snapshot
from test_encrypted_start_entry_sweep import _FULL_CAUSES, _SKIP, ENTRIES

CASE = "backend:short-passphrase"
_CLI = {e: spec for e, spec in ENTRIES.items() if spec[0] in ("script", "module") and e not in _SKIP}
#: Entries with a root argument: their argv names the workspace.
ROOTED = sorted(e for e, spec in _CLI.items() if "$WS" in spec[2])
#: Entries with no root argument: the environment or the current folder only.
ENV_ONLY = sorted(e for e in _CLI if e not in ROOTED)
#: Entries whose root argument is optional: entry -> the end of its argv that names the workspace.
OPTIONAL_ROOT = {
    f"sub:{path}": tail
    for prog, (_kind, _target, way) in PROGRAMS.items()
    for path, sub in subcommands(prog, parser_of(way))
    if (tail := optional_root(sub))
}
#: Every program main, and one subcommand of each program.
MAINS = sorted(e for e in _CLI if not e.startswith("sub:")) + sorted(_FULL_CAUSES)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return build(str(tmp_path_factory.mktemp("f6-placements")), "backend")


def _argv(entry: str, ws: str, staged: str) -> list[str]:
    return [fill(a, ws, staged) for a in ENTRIES[entry][2]]


def _run(entry: str, ws: str, staged: str, tmp_path, cwd: str) -> tuple[str, dict]:
    kind, target, _argv_spec = ENTRIES[entry]
    return call_child(kind, target, _argv(entry, ws, staged), ws, tmp_path, cwd=cwd)


def _assert_only_the_target_started(entry: str, ws: str, seen: dict) -> None:
    starts = [root for kind, root, _frame in seen["events"] if kind == "start"]
    assert entry in ANSWERS_WITHOUT_STORE or starts == [os.path.realpath(ws)], f"{entry} started {starts}"


def _assert_refused(entry: str, ws: str, answer: str, seen: dict, before: dict, cause: str) -> None:
    opens = [f for p, f in seen["opens"] if f != "<index>"]
    assert opens == [], f"{entry} opened {sorted(set(opens))[:5]} -> {answer[:300]}"
    assert snapshot(ws) == before, f"{entry} changed a file under the workspace -> {answer[:300]}"
    assert no_leak(answer, ws, TOKEN) is None, f"{entry}: {no_leak(answer, ws, TOKEN)}"
    if entry in ANSWERS_WITHOUT_STORE:
        return  # an entry of the list: 0 opens, equal bytes and no token are its proof
    why = cli_refusal(answer, cause, os.path.realpath(ws))
    assert why is None, f"{entry}: {why} -> {answer[:400]}"


def _foreign(tmp_path) -> str:
    away = tmp_path / "away"
    away.mkdir()
    return str(away)


@pytest.mark.parametrize("state", ["sealed", "unsealed"])
@pytest.mark.parametrize("entry", ROOTED)
def test_p1_foreign_folder_the_root_argument_alone_names_the_workspace(template, tmp_path, monkeypatch, entry, state) -> None:
    ws = copy(template, state, tmp_path, monkeypatch, CASE)
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    away = _foreign(tmp_path)
    before = snapshot(ws)
    answer, seen = _run(entry, ws, template["staged"], tmp_path, away)
    _assert_refused(entry, ws, answer, seen, before, "passphrase_too_short")
    _assert_only_the_target_started(entry, ws, seen)
    assert not os.path.exists(os.path.join(away, ".mind-mem-keys")), f"{entry} made a key folder in the foreign folder"


@pytest.mark.parametrize("entry", ENV_ONLY)
def test_p1_an_entry_with_no_root_argument_has_no_workspace_in_a_foreign_folder(template, tmp_path, monkeypatch, entry) -> None:
    ws = copy(template, "unsealed", tmp_path, monkeypatch, CASE)
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    away = _foreign(tmp_path)
    before = snapshot(ws)
    answer, seen = _run(entry, ws, template["staged"], tmp_path, away)
    assert [f for _p, f in seen["opens"] if f != "<index>"] == [], f"{entry} opened a file of the template -> {answer[:300]}"
    assert snapshot(ws) == before
    assert not os.path.exists(os.path.join(away, ".mind-mem-keys")), f"{entry} made a key folder in the foreign folder"
    assert no_leak(answer, ws, TOKEN) is None


@pytest.mark.parametrize("entry", ROOTED)
def test_p2_decoy_a_good_workspace_in_the_folder_and_the_variable_does_not_hide_the_target(template, tmp_path, monkeypatch, entry) -> None:
    target = copy(template, "unsealed", tmp_path, monkeypatch, "backend:damaged-salt")
    decoy = str(tmp_path / "decoy")
    shutil.copytree(template["ws"], decoy, symlinks=True)  # sealed under the good passphrase: it starts well
    monkeypatch.setenv("MIND_MEM_WORKSPACE", decoy)
    before = snapshot(target)
    answer, seen = _run(entry, target, template["staged"], tmp_path, decoy)
    _assert_refused(entry, target, answer, seen, before, "salt_damaged")
    _assert_only_the_target_started(entry, target, seen)


@pytest.mark.parametrize("entry", MAINS)
def test_p3_foreign_folder_and_the_variable_names_the_workspace(template, tmp_path, monkeypatch, entry) -> None:
    ws = copy(template, "unsealed", tmp_path, monkeypatch, CASE)
    before = snapshot(ws)
    answer, seen = _run(entry, ws, template["staged"], tmp_path, _foreign(tmp_path))
    if entry in ROOTED or entry in _ENV_RESOLVED:
        _assert_refused(entry, ws, answer, seen, before, "passphrase_too_short")
    else:
        assert [f for _p, f in seen["opens"] if f != "<index>"] == [] and snapshot(ws) == before, answer[:300]


@pytest.mark.parametrize("entry", MAINS)
def test_p4_the_workspace_is_the_current_folder_and_the_variable_is_unset(template, tmp_path, monkeypatch, entry) -> None:
    ws = copy(template, "unsealed", tmp_path, monkeypatch, CASE)
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    before = snapshot(ws)
    answer, seen = _run(entry, ws, template["staged"], tmp_path, ws)
    _assert_refused(entry, ws, answer, seen, before, "passphrase_too_short")


@pytest.mark.parametrize("entry", sorted(OPTIONAL_ROOT))
def test_p4_an_optional_root_argument_that_is_left_out_is_the_current_folder(template, tmp_path, monkeypatch, entry) -> None:
    ws = copy(template, "unsealed", tmp_path, monkeypatch, CASE)
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    before = snapshot(ws)
    kind, target, argv = ENTRIES[entry]
    bare = argv[: -len(OPTIONAL_ROOT[entry])]
    assert "$WS" not in bare
    answer, seen = call_child(kind, target, [fill(a, ws, template["staged"]) for a in bare], ws, tmp_path, cwd=ws)
    _assert_refused(entry, ws, answer, seen, before, "passphrase_too_short")
    _assert_only_the_target_started(entry, ws, seen)


@pytest.mark.parametrize("entry", ROOTED)
def test_p5_a_corpus_folder_with_a_damaged_salt_as_the_current_folder_is_not_a_root(template, tmp_path, monkeypatch, entry) -> None:
    """The root argument names a good workspace: the current folder holds a corpus folder and a damaged salt, and is not started."""
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    here = tmp_path / "here"
    (here / "intelligence").mkdir(parents=True)
    (here / ".mind-mem-keys").mkdir()
    (here / ".mind-mem-keys" / "salt").write_bytes(b"torn")
    answer, _seen = _run(entry, ws, template["staged"], tmp_path, str(here))
    assert "salt_damaged" not in answer, f"{entry} started the current folder -> {answer[:400]}"
    assert os.listdir(here / ".mind-mem-keys") == ["salt"], f"{entry} wrote key material in the current folder"  # a backup may land there
    assert (here / ".mind-mem-keys" / "salt").read_bytes() == b"torn", f"{entry} changed the key folder of the current folder"


#: Entries with no root argument whose program reads ``MIND_MEM_WORKSPACE`` (measured): P3 refuses for them too.
_ENV_RESOLVED: frozenset[str] = frozenset()


def test_the_placement_lists_are_not_vacuous() -> None:
    assert len(ROOTED) > 60, f"only {len(ROOTED)} CLI entries with a root argument: the registry looks truncated"
    assert len(OPTIONAL_ROOT) >= 12 and set(OPTIONAL_ROOT) <= set(ROOTED), sorted(OPTIONAL_ROOT)
    assert "sub:mm vault scan" in ROOTED and "module:mind_mem.accountability_dashboard" in ROOTED
