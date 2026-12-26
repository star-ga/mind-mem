# Copyright 2026 STARGA, Inc.
"""The rule for a folder that nobody named reads a corpus file the way the parser reads it.

Whatever the parser gives as a block, in whatever byte form and behind whatever link, makes the folder
one that holds memory.
"""

from __future__ import annotations

import os
import pathlib
import threading

import pytest

from mind_mem import mm_cli, workspace_registry
from mind_mem.block_parser import parse_file

HEAD = "[D-20260101-001]"
BLOCK = f"{HEAD}\nStatement: alpha uses the harmless marker line\nStatus: active\nDate: 2026-01-01\n"
BOM = b"\xef\xbb\xbf"

FORMS = {
    "plain": BLOCK.encode(),
    "byte order mark": BOM + BLOCK.encode(),
    "mark and CRLF": BOM + BLOCK.replace("\n", "\r\n").encode(),
    "CR line ends": BLOCK.replace("\n", "\r").encode(),
    "mark and CR": BOM + BLOCK.replace("\n", "\r").encode(),
    "two marks": BOM + BOM + BLOCK.encode(),
    "bytes that are no UTF-8 before": b"\xff\xfe junk\n" + BLOCK.encode(),
    "NUL before the header": b"\x00" + BLOCK.encode(),
    "blank before the header": b" " + BLOCK.encode(),
    "UTF-16": BLOCK.encode("utf-16"),
    "UTF-16 big end": BOM[:0] + b"\xfe\xff" + BLOCK.encode("utf-16-be"),
    "UTF-32": BLOCK.encode("utf-32"),
}


@pytest.fixture
def folder(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """An empty folder that nobody named; it is the current folder."""
    monkeypatch.delenv("MIND_MEM_WORKSPACE", raising=False)
    monkeypatch.setenv("MIND_MEM_WORKSPACE_REGISTRY", str(tmp_path / "home" / "workspaces"))
    monkeypatch.setenv("MIND_MEM_NO_AUTO_UPDATE", "1")
    given = tmp_path / "given"
    given.mkdir()
    monkeypatch.chdir(given)
    return given


def _put(folder: pathlib.Path, name: str, data: bytes) -> pathlib.Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("form", FORMS)
def test_the_rule_counts_every_file_that_the_parser_gives_a_block_of(folder: pathlib.Path, form: str) -> None:
    path = _put(folder, "decisions/DECISIONS.md", FORMS[form])
    parsed = bool(parse_file(str(path)))
    assert workspace_registry.holds_memory(str(folder)) is parsed


def test_the_forms_hold_both_sides_of_the_rule(folder: pathlib.Path) -> None:
    given = {form: bool(parse_file(str(_put(folder, "decisions/DECISIONS.md", data)))) for form, data in FORMS.items()}
    assert given["plain"] and given["byte order mark"] and given["CR line ends"] and not given["two marks"] and not given["UTF-16"]


@pytest.mark.parametrize("form", ["byte order mark", "mark and CRLF", "mark and CR"])
def test_a_marked_corpus_file_is_refused_by_the_command_line(folder: pathlib.Path, form: str, capsys) -> None:
    _put(folder, "decisions/DECISIONS.md", FORMS[form])
    try:
        status = mm_cli.main(["recall", "alpha"])
    except SystemExit as stop:
        status = int(stop.code or 0)
    said = capsys.readouterr()
    assert status != 0 and "harmless marker" not in said.out + said.err and "mm trust" in said.err


@pytest.mark.parametrize("name", ["decisions/DECISIONS.MD", "decisions/Decisions.Md"])
def test_the_case_of_the_suffix_changes_nothing(folder: pathlib.Path, name: str) -> None:
    """A file system that does not tell the cases apart opens such a file under the name that recall asks for."""
    _put(folder, name, BLOCK.encode())
    assert workspace_registry.holds_memory(str(folder))


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt", reason="needs symbolic links")
@pytest.mark.parametrize("link", ["decisions", "decisions/DECISIONS.md", "agents/a", "entities/compiled"])
def test_a_link_to_memory_counts(folder: pathlib.Path, tmp_path: pathlib.Path, link: str) -> None:
    target = tmp_path / "elsewhere"
    if link.endswith(".md"):
        real = _put(target, "DECISIONS.md", BLOCK.encode())
    else:
        sub = {"agents/a": "decisions/DECISIONS.md", "entities/compiled": "PRJ-alpha.md"}.get(link, "DECISIONS.md")
        _put(target, sub, BLOCK.encode())
        real = target
    (folder / link).parent.mkdir(parents=True, exist_ok=True)
    (folder / link).symlink_to(real)
    assert workspace_registry.holds_memory(str(folder))


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt", reason="needs symbolic links")
def test_links_that_go_round_end(folder: pathlib.Path) -> None:
    (folder / "memory" / "a").mkdir(parents=True)
    (folder / "memory" / "a" / "up").symlink_to(folder / "memory")
    (folder / "memory" / "a" / "again").symlink_to(folder / "memory" / "a")
    assert not workspace_registry.holds_memory(str(folder))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO")
def test_a_corpus_name_that_is_no_regular_file_counts_and_does_not_block(folder: pathlib.Path) -> None:
    (folder / "decisions").mkdir()
    os.mkfifo(folder / "decisions" / "DECISIONS.md")
    seen: list[bool] = []
    worker = threading.Thread(target=lambda: seen.append(workspace_registry.holds_memory(str(folder))), daemon=True)
    worker.start()
    worker.join(10)
    assert seen == [True]
