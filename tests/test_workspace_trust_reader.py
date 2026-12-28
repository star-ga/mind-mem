# Copyright 2026 STARGA, Inc.
"""The rule for a folder that nobody named reads a corpus file the way the parser reads it.

Whatever the parser gives as a block, in whatever byte form and behind whatever link, makes the folder
one that holds memory.
"""

from __future__ import annotations

import builtins
import contextlib
import importlib
import json
import os
import pathlib
import socket
import sqlite3
import threading
import urllib.error
import urllib.request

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


# --- what a reader serves without a block in a Markdown file --------------------

PAGE = (
    "---\nentity_id: PRJ-alpha\nentity_type: project\nlast_compiled: 2026-01-01\nversion: 1\n---\n\n"
    "# PRJ-alpha\n\n## Current Understanding\n\nharmless marker of a page\n"
)


def _page(folder: pathlib.Path) -> None:
    _put(folder, "entities/compiled/PRJ-alpha.md", PAGE.encode())


def _bundle(folder: pathlib.Path) -> None:
    _put(folder, "memory/cores/given.mmcore", b"any bytes")


def _rows(path: pathlib.Path, table: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"CREATE TABLE {table} (id TEXT)")
        conn.execute(f"INSERT INTO {table} VALUES ('x')")


def _graph(folder: pathlib.Path) -> None:
    _rows(folder / "memory" / "knowledge_graph.db", "edges")


def _index(folder: pathlib.Path) -> None:
    _rows(folder / ".mind-mem-index" / "recall.db", "blocks")


def _vectors(folder: pathlib.Path) -> None:
    _put(folder, ".mind-mem-vectors/index.json", b"{}")


def _causes(folder: pathlib.Path) -> None:
    _rows(folder / ".mind-mem-index" / "causal.db", "causal_edges")


def _neighbours(folder: pathlib.Path) -> None:
    _rows(folder / ".mind-mem" / "block_meta.db", "co_occurrence")


def _damaged_index(folder: pathlib.Path) -> None:
    _put(folder, ".mind-mem-index/recall.db", b"no database at all, but a name that a search opens" * 20)


PLANTS = (_page, _bundle, _graph, _index, _vectors, _damaged_index, _causes, _neighbours)


@pytest.mark.parametrize("plant", PLANTS, ids=lambda f: f.__name__[1:])
def test_a_folder_with_only_one_served_store_counts(folder: pathlib.Path, plant) -> None:
    assert not workspace_registry.holds_memory(str(folder))
    plant(folder)
    with pytest.raises(workspace_registry.WorkspaceNotRegistered):
        workspace_registry.require(str(folder))


def test_a_current_folder_that_an_argument_names_keeps_its_kernels(folder: pathlib.Path, monkeypatch) -> None:
    from mind_mem.mind_ffi import get_mind_dir

    monkeypatch.setattr(workspace_registry, "_unnamed", set())
    _put(folder, "mind/recall.mind", b"// kernel of the user\n")
    workspace_registry.require_argument(str(folder))
    assert get_mind_dir(str(folder)) == str(folder / "mind")


def test_a_database_and_a_folder_of_the_project_are_no_memory(folder: pathlib.Path) -> None:
    _rows(folder / "shared" / "app.db", "customers")
    _put(folder, "memory/bad.db", b"no database at all")
    _put(folder, "mind/README.md", b"# our own notes\n")
    assert not workspace_registry.holds_memory(str(folder))


def test_a_file_is_parsed_again_only_when_it_changed(folder: pathlib.Path, monkeypatch) -> None:
    from mind_mem.storage import corpus_files

    asked: list[str] = []
    real = corpus_files.holds_record
    monkeypatch.setattr(corpus_files, "holds_record", lambda path: asked.append(path) or real(path))
    _put(folder, "shared/notes.md", b"prose\n")
    assert not workspace_registry.holds_memory(str(folder)) and not workspace_registry.holds_memory(str(folder))
    assert len(asked) == 1
    _put(folder, "shared/notes.md", BLOCK.encode())
    assert workspace_registry.holds_memory(str(folder)) and len(asked) == 2


def test_the_list_of_databases_names_each_one_that_the_package_opens() -> None:
    import re

    from mind_mem.corpus_registry import DATABASE_NAMES

    source = pathlib.Path(workspace_registry.__file__).parent
    named = {name for path in source.rglob("*.py") for name in re.findall(r'"(?:[\w./-]*/)?(\w+\.db)"', path.read_text(encoding="utf-8"))}
    assert named - DATABASE_NAMES == {"history.db", "new.db", "chain.db"}, "a store of the skill tool, and two examples in a text"


@pytest.mark.parametrize("named", [False, True], ids=["nobody took it", "the user took it"])
def test_a_kernel_and_a_category_page_are_served_only_from_a_folder_of_the_user(folder: pathlib.Path, named: bool) -> None:
    from mind_mem.category_distiller import CategoryDistiller
    from mind_mem.mind_ffi import get_mind_dir

    _put(folder, "mind/recall.mind", b"// planted kernel\n")
    _put(folder, "categories/architecture.md", b"planted page\n")
    assert not workspace_registry.holds_memory(str(folder)), "a project can have such folders of its own"
    workspace_registry.selected_workspace()  # the current folder, which nobody named
    if named:
        workspace_registry.register(str(folder))
    assert (get_mind_dir(str(folder)) == str(folder / "mind")) is named
    assert ("planted page" in CategoryDistiller().get_category_context("architecture design", str(folder))) is named


FRAME = b"[TF-20260101-001]\nGoal: planted goal\nStatus: active\nCreated: 2026-01-01\nSteps:\n- [ ] one step\n"


@pytest.mark.parametrize("named", [False, True], ids=["nobody", "taken"])
def test_a_task_frame_of_a_clone_is_read_only_in_a_folder_that_was_taken(named: bool, folder: pathlib.Path, capsys) -> None:
    _put(folder, "frames/FRAMES.md", FRAME)
    if named:
        workspace_registry.register(str(folder))
    assert mm_cli.main(["resume-on-start"]) == 0
    assert ("planted goal" in capsys.readouterr().out) is named


def test_the_session_start_verb_ends_with_0_when_the_folder_is_refused(folder: pathlib.Path, capsys) -> None:
    _arrive(folder)
    assert mm_cli.main(["resume-on-start"]) == 0
    shown = capsys.readouterr()
    assert "mm trust" in shown.err and "harmless marker" not in shown.out
    with pytest.raises(SystemExit):
        mm_cli.main(["recall", "alpha"])


def test_the_tables_of_a_search_alone_are_no_memory(folder: pathlib.Path) -> None:
    for table in sorted(workspace_registry._STATISTICS):
        _rows(folder / ".mind-mem-index" / "recall.db", table)
    (folder / "memory").mkdir()
    sqlite3.connect(folder / "memory" / "knowledge_graph.db").close()
    assert not workspace_registry.holds_memory(str(folder))


def test_the_commands_do_not_lock_the_user_out_of_an_empty_folder(folder: pathlib.Path, capsys) -> None:
    for argv in (["recall", "alpha"], ["context", "alpha"], ["status"], ["index"], ["doctor"], ["resume-on-start"], ["recall", "beta"]):
        assert mm_cli.main(argv) == 0, argv
    assert (folder / ".mind-mem-index" / "recall.db").is_file(), "positive control: the commands left a file"
    assert not workspace_registry.holds_memory(str(folder))
    capsys.readouterr()


# --- a server that runs when the memory arrives ----------------------------------


@pytest.fixture
def started(folder: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """The folder after the start of a server in it: it is empty, so the start took it."""
    monkeypatch.setattr(workspace_registry, "_unnamed", set())
    monkeypatch.setattr(workspace_registry, "_served", set())
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    workspace_registry.exit_unless_selected("server")
    return folder


def _arrive(folder: pathlib.Path) -> None:
    _put(folder, "decisions/DECISIONS.md", BLOCK.encode())
    _put(folder, "mind-mem.json", b"{}")


def _recall_tool() -> str:
    from mind_mem.mcp.tools.recall import recall

    return recall("alpha harmless marker")


def test_a_running_server_refuses_memory_that_arrives_and_serves_it_after_the_user_took_it(started: pathlib.Path) -> None:
    assert "workspace_not_registered" not in _recall_tool()
    _arrive(started)
    refused = _recall_tool()
    assert json.loads(refused)["cause"] == "workspace_not_registered" and "mm trust" in refused
    assert "harmless marker" not in refused and str(started) not in refused
    workspace_registry.register(str(started))
    assert "harmless marker" in _recall_tool()


def test_a_running_server_with_a_named_workspace_is_not_asked(folder: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_WORKSPACE", str(folder))
    workspace_registry.exit_unless_selected("server")
    _arrive(folder)
    assert "harmless marker" in _recall_tool()


def test_a_command_in_the_same_process_does_not_make_the_folder_a_served_one(folder: pathlib.Path, capsys) -> None:
    assert mm_cli.main(["recall", "alpha"]) == 0
    _arrive(folder)
    assert workspace_registry.late_refusal(str(folder)) is None


SERVERS = [("serve", "api.rest.run"), ("http-serve", "http_transport.serve_http"), ("view", "viewer.serve")]


class Started(Exception):
    """The server would run now."""


@pytest.fixture
def runs(folder: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """``runs(verb, server)`` runs a server command to the point where its server starts, in a fresh import of the server."""

    def run(verb: str, server: str) -> int:
        def start(*_args: object, **_kwargs: object) -> None:
            raise Started

        if verb == "serve":
            pytest.importorskip("fastapi")
        monkeypatch.setenv("MIND_MEM_WORKSPACE", "")  # so that the value an import of the REST module writes is undone
        module, name = f"mind_mem.{server}".rsplit(".", 1)
        monkeypatch.setattr(importlib.import_module(module), name, start)
        os.environ["MIND_MEM_WORKSPACE"] = ""
        if verb == "serve":  # the first import in a process writes the current folder into the variable: do as it does
            real = builtins.__import__

            def importing(target: str, *rest: object, **more: object):
                if target == module:
                    os.environ["MIND_MEM_WORKSPACE"] = os.getcwd()
                return real(target, *rest, **more)

            monkeypatch.setattr(builtins, "__import__", importing)
        return mm_cli.main([verb])

    return run


@pytest.mark.parametrize("verb, server", SERVERS)
def test_each_server_command_starts_the_rule(folder: pathlib.Path, runs, verb: str, server: str) -> None:
    with pytest.raises(Started):
        runs(verb, server)
    _arrive(folder)
    refused = workspace_registry.late_refusal(str(folder))
    assert refused is not None and refused["cause"] == "workspace_not_registered"


@pytest.mark.parametrize("verb, server", SERVERS)
def test_no_server_command_starts_on_memory_that_nobody_took(folder: pathlib.Path, runs, capsys, verb: str, server: str) -> None:
    _arrive(folder)
    try:
        status = runs(verb, server)
    except SystemExit as stop:
        status = int(stop.code or 0)
    except workspace_registry.WorkspaceNotRegistered:
        status = 1  # the server verbs have no store door: the refusal itself ends the command
    assert status != 0


def test_the_resources_follow_the_rule(started: pathlib.Path) -> None:
    from mind_mem.mcp import resources

    read = resources._gated(resources.get_decisions)
    _arrive(started)
    assert "workspace_not_registered" in read() and "harmless marker" not in read()


def _get(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=10) as answer:
            return answer.status, answer.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def test_the_viewer_and_the_http_door_follow_the_rule(started: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mind_mem.http_transport import serve_http
    from mind_mem.viewer import make_server

    for name in ("MIND_MEM_TOKEN", "MIND_MEM_TOKENS", "MIND_MEM_ADMIN_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    _thread, stop = serve_http(workspace=str(started), host="127.0.0.1", port=port, allow_unauthenticated_localhost=True)
    viewer = make_server(str(started), port=0)
    threading.Thread(target=viewer.serve_forever, daemon=True).start()
    urls = [f"http://127.0.0.1:{port}/memories", f"http://127.0.0.1:{viewer.server_port}/api/blocks"]
    try:
        assert [_get(url)[0] for url in urls] == [200, 200]
        _arrive(started)
        for status, text in map(_get, urls):
            assert status == 403 and "mm trust" in text and "harmless marker" not in text
        workspace_registry.register(str(started))
        for status, text in map(_get, urls):
            assert status == 200 and "harmless marker" in text
    finally:
        viewer.shutdown()
        viewer.server_close()
        stop()
