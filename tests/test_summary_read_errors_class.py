# Copyright 2026 STARGA, Inc.
"""Every file read on the summary, capture and bootstrap paths raises its error to the caller.

``READERS`` names each function on those paths that reads a file (open, stat,
listdir, scandir, walk), itself or through another reader. Each case makes one
real read fail (a file or folder that the test user cannot read or search, or a
symbolic link loop) and requires the error at the caller, with no summary block
and no signal block written. The same call with the mode restored succeeds: the
positive control. A reader on these paths that no case drives fails the
inventory test. Only a missing file or folder may read as empty.
"""

from __future__ import annotations

import ast
import inspect
import io
import json
import os
import shutil
import sys
import textwrap
from collections.abc import Callable
from datetime import datetime
from typing import Any

import pytest

from mind_mem import block_create, block_parser, bootstrap_corpus, capture, entity_ingest, session_summarizer, transcript_capture
from mind_mem.init_workspace import init
from mind_mem.transcript_capture import read_transcript

_POSIX_MODES = hasattr(os, "geteuid") and os.geteuid() != 0
needs_modes = pytest.mark.skipif(not _POSIX_MODES, reason="the test user must be refused by a POSIX mode (not root, not Windows)")

#: module -> functions on the three paths that read a file, themselves or through another reader.
READERS: dict[Any, set[str]] = {
    session_summarizer: {"file_hash", "_read_text", "_link", "_link_again", "write_summary", "main"},
    transcript_capture: {"read_transcript", "parse_transcript", "scan_transcript", "find_recent_transcripts", "_walk_error", "main"},
    bootstrap_corpus: {
        "scan_markdown_file",
        "_write_summary_admitted",
        "_phase_transcripts",
        "_phase_logs",
        "_phase_markdown",
        "_phase_entities",
        "run_bootstrap",
        "main",
    },
    capture: {"scan_log", "find_all_logs", "land_signals", "append_signals"},
    entity_ingest: {"load_existing_entities"},
    block_create: {"verify_text_block"},
    block_parser: {"parse_file"},
}
_PATH_MODULES = (session_summarizer, transcript_capture, bootstrap_corpus)
_PRIMITIVES = {"open", "stat", "lstat", "listdir", "scandir", "walk", "getmtime", "getsize", "isfile", "isdir", "exists", "lexists"}
_PRIMITIVES |= {"text_of"}  # the read of a file that may be sealed
_SWALLOWING = {"isfile", "isdir", "exists", "lexists"}  # os.path forms that turn every OSError into False


def _env(root: Any) -> dict[str, str]:
    home, ws = root / "home", str(root / "ws")
    (home / ".claude" / "projects" / "p").mkdir(parents=True)
    (home / "CLAUDE.md").write_text("- We decided to use Postgres for the store.\n", encoding="utf-8")
    init(ws)
    transcript = str(home / ".claude" / "projects" / "p" / "t.jsonl")
    with open(transcript, "w", encoding="utf-8") as handle:
        handle.write("".join(json.dumps({"role": "user", "content": f"We decided to ship Q{k} on friday."}) + "\n" for k in range(4)))
    with open(os.path.join(ws, "memory", f"{datetime.now():%Y-%m-%d}.md"), "w", encoding="utf-8") as handle:
        handle.write("- We decided to keep the daily log.\n")
    return _env_paths(root)


@pytest.fixture(scope="module")
def _template(tmp_path_factory: Any) -> Any:
    """One workspace that a full bootstrap run has filled: a later run lands nothing new."""
    root = tmp_path_factory.mktemp("template")
    env = _env(root)
    patch = pytest.MonkeyPatch()
    patch.setenv("HOME", env["home"])
    patch.setenv("USERPROFILE", env["home"])  # Windows reads the home folder from here
    try:
        bootstrap_corpus.run_bootstrap(env["ws"], out=io.StringIO())
    finally:
        patch.undo()
    assert open(env["day"], encoding="utf-8").read().count("TranscriptHash: ") == 1
    return root


@pytest.fixture
def env(_template: Any, tmp_path: Any, monkeypatch: Any) -> dict[str, str]:
    shutil.copytree(_template, tmp_path / "e", symlinks=True)
    monkeypatch.setenv("HOME", str(tmp_path / "e" / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "e" / "home"))  # Windows reads the home folder from here
    monkeypatch.setattr(bootstrap_corpus, "flag_enabled", lambda *_workspace: True)
    paths = _env_paths(tmp_path / "e")
    held = open(paths["day"], encoding="utf-8").read()
    return {**paths, "block": held[held.index("[SESS-") :].split("\n---\n")[0]}


def _env_paths(root: Any) -> dict[str, str]:
    today = datetime.now().strftime("%Y-%m-%d")
    ws, home = str(root / "ws"), str(root / "home")
    projects = os.path.join(home, ".claude", "projects", "p")
    return {
        "ws": ws,
        "home": home,
        "t": os.path.join(projects, "t.jsonl"),
        "projects": projects,
        "day": os.path.join(ws, "summaries", "daily", f"{today}.md"),
        "daily": os.path.join(ws, "summaries", "daily"),
        "memory": os.path.join(ws, "memory"),
        "log": os.path.join(ws, "memory", f"{today}.md"),
        "md": os.path.join(home, "CLAUDE.md"),
        "entities": os.path.join(ws, "entities"),
        "entity_file": os.path.join(ws, "entities", "projects.md"),
        "intelligence": os.path.join(ws, "intelligence"),
        "signals": os.path.join(ws, "intelligence", "SIGNALS.md"),
    }


def _written(env: dict[str, str]) -> tuple[bytes, ...]:
    """The bytes of every summary day file and of SIGNALS.md: what a write on these paths changes."""
    names = sorted(os.listdir(env["daily"]))
    paths = [os.path.join(env["daily"], n) for n in names] + [os.path.join(env["intelligence"], "SIGNALS.md")]
    return tuple(n.encode() for n in names) + tuple(open(p, "rb").read() for p in paths)


def _argv(monkeypatch: Any, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", *args])


def _hash(env: dict[str, str]) -> str:
    return read_transcript(env["t"])[1]


def _summary(env: dict[str, str], dry: bool, digest: bool = True) -> Any:
    messages, t_hash = read_transcript(env["t"]) if digest else (read_transcript(env["t"])[0], None)
    return session_summarizer.write_summary(env["ws"], env["t"], messages, dry_run=dry, transcript_hash=t_hash)


def _phase(name: str, dry: bool) -> Callable[[dict[str, str], Any], Any]:
    def call(env: dict[str, str], _mp: Any) -> Any:
        kwargs: dict[str, Any] = {"dry_run": dry, "entity_text": [], "out": io.StringIO()}
        if name in ("transcripts", "markdown", "entities"):
            kwargs["today"] = datetime.now().strftime("%Y-%m-%d")
        if name == "transcripts":
            kwargs["max_transcripts"] = 0
        return getattr(bootstrap_corpus, f"_phase_{name}")(env["ws"], **kwargs)

    return call


def _session_cli(*extra: str) -> Callable[[dict[str, str], Any], Any]:
    def call(env: dict[str, str], mp: Any) -> Any:
        _argv(mp, env["ws"], *[env["t"] if a == "T" else a for a in extra])
        return session_summarizer.main()

    return call


def _capture_cli(*extra: str) -> Callable[[dict[str, str], Any], Any]:
    def call(env: dict[str, str], mp: Any) -> Any:
        _argv(mp, env["ws"], "--dry-run", *[env["t"] if a == "T" else a for a in extra])
        return transcript_capture.main()

    return call


def _bootstrap(dry: bool) -> Callable[[dict[str, str], Any], Any]:
    return lambda env, _mp: bootstrap_corpus.run_bootstrap(env["ws"], dry_run=dry, out=io.StringIO())


def _bootstrap_main(env: dict[str, str], mp: Any) -> Any:
    mp.setattr(sys, "stdout", io.StringIO())
    return bootstrap_corpus.main([env["ws"], "--dry-run"])


def _admitted(env: dict[str, str], _mp: Any) -> Any:
    messages, digest = read_transcript(env["t"])
    return bootstrap_corpus._write_summary_admitted(env["ws"], env["t"], messages, digest)


def _verify(env: dict[str, str], _mp: Any) -> Any:
    from mind_mem.block_parser import parse_file

    return block_create.verify_text_block(env["day"], env["block"], read=parse_file)


_SIGNAL = [{"line": 1, "type": "decision", "text": "We decided to land one more signal here.", "confidence": "high", "priority": "P1"}]

#: (target, mode, readers that the failing read passes through, call)
CASES: dict[str, tuple[str, int, set[str], Callable[[dict[str, str], Any], Any]]] = {
    "day-dry": ("day", 0o200, {"_read_text", "write_summary"}, lambda e, _m: _summary(e, True)),
    "day-real": ("day", 0o200, {"_read_text", "write_summary"}, lambda e, _m: _summary(e, False)),
    "daily-dir-dry": ("daily", 0o600, {"_read_text", "write_summary"}, lambda e, _m: _summary(e, True)),
    "day-cli-dry": ("day", 0o200, {"session_summarizer.main"}, _session_cli("--transcript", "T", "--dry-run")),
    "day-cli-real": ("day", 0o200, {"session_summarizer.main"}, _session_cli("--transcript", "T")),
    "day-admitted": ("day", 0o200, {"_write_summary_admitted"}, _admitted),
    "day-phase-dry": ("day", 0o200, {"_phase_transcripts"}, _phase("transcripts", True)),
    "day-phase-real": ("day", 0o200, {"_phase_transcripts"}, _phase("transcripts", False)),
    "day-bootstrap-real": ("day", 0o200, {"run_bootstrap"}, _bootstrap(False)),
    "day-verify": ("day", 0o200, {"verify_text_block", "parse_file"}, _verify),
    "t-file-hash": ("t", 0o000, {"file_hash"}, lambda e, _m: session_summarizer.file_hash(e["t"])),
    "t-summary-no-hash": ("t", 0o000, {"file_hash", "write_summary"}, lambda e, _m: _summary_unread(e)),
    "t-read": ("t", 0o000, {"read_transcript"}, lambda e, _m: read_transcript(e["t"])),
    "t-parse": ("t", 0o000, {"parse_transcript"}, lambda e, _m: transcript_capture.parse_transcript(e["t"])),
    "t-scan": ("t", 0o000, {"scan_transcript"}, lambda e, _m: transcript_capture.scan_transcript(e["t"])),
    "t-capture-cli": ("t", 0o000, {"transcript_capture.main"}, _capture_cli("--transcript", "T")),
    "t-session-cli": ("t", 0o000, {"session_summarizer.main"}, _session_cli("--transcript", "T", "--dry-run")),
    "projects-find": (
        "projects",
        0o000,
        {"find_recent_transcripts", "_walk_error"},
        lambda e, _m: transcript_capture.find_recent_transcripts(),
    ),
    "projects-capture-cli": ("projects", 0o000, {"transcript_capture.main"}, _capture_cli("--scan-recent")),
    "projects-session-cli": ("projects", 0o000, {"session_summarizer.main"}, _session_cli("--scan-recent", "--dry-run")),
    "projects-bootstrap-main": ("projects", 0o000, {"bootstrap_corpus.main"}, _bootstrap_main),
    "memory-find": ("memory", 0o000, {"find_all_logs"}, lambda e, _m: capture.find_all_logs(e["ws"])),
    "memory-phase": ("memory", 0o000, {"_phase_logs"}, _phase("logs", True)),
    "log-scan": ("log", 0o000, {"scan_log"}, lambda e, _m: capture.scan_log(e["log"])),
    "log-phase": ("log", 0o000, {"_phase_logs"}, _phase("logs", False)),
    "md-scan": ("md", 0o000, {"scan_markdown_file"}, lambda e, _m: bootstrap_corpus.scan_markdown_file(e["md"])),
    "md-phase": ("md", 0o000, {"_phase_markdown"}, _phase("markdown", False)),
    "md-bootstrap-dry": ("md", 0o000, {"run_bootstrap"}, _bootstrap(True)),
    "home-dir-md-scan": ("home", 0o600, {"scan_markdown_file"}, lambda e, _m: bootstrap_corpus.scan_markdown_file(e["md"])),
    "home-dir-md-phase": ("home", 0o600, {"_phase_markdown"}, _phase("markdown", True)),
    "entities-load": ("entities", 0o000, {"load_existing_entities"}, lambda e, _m: entity_ingest.load_existing_entities(e["ws"])),
    "entities-phase": ("entities", 0o000, {"_phase_entities"}, _phase("entities", False)),
    "entity-file-load": ("entity_file", 0o000, {"load_existing_entities"}, lambda e, _m: entity_ingest.load_existing_entities(e["ws"])),
    "ws-dir-entities-load": ("ws", 0o600, {"load_existing_entities"}, lambda e, _m: entity_ingest.load_existing_entities(e["ws"])),
    "signals-link": ("signals", 0o200, {"_link"}, lambda e, _m: _linked(e)),
    "signals-link-again": ("signals", 0o200, {"_link_again", "write_summary"}, lambda e, _m: _summary(e, False)),
    "intelligence-append": (
        "intelligence",
        0o600,
        {"append_signals"},
        lambda e, _m: capture.append_signals(e["ws"], [dict(_SIGNAL[0])], "2026-01-02"),
    ),
    "intelligence-land": (
        "intelligence",
        0o600,
        {"land_signals"},
        lambda e, _m: capture.land_signals(e["ws"], [dict(_SIGNAL[0])], "2026-01-02"),
    ),
}


def _linked(env: dict[str, str]) -> None:
    summary = session_summarizer.extract_summary(read_transcript(env["t"])[0])
    session_summarizer._link(env["ws"], "SESS-20260102-001", env["t"], summary, "2026-01-02")


def _summary_unread(env: dict[str, str]) -> Any:
    messages = [{"line": k, "role": "user", "content": f"We decided to ship R{k} on friday."} for k in range(4)]
    return session_summarizer.write_summary(env["ws"], env["t"], messages)


@needs_modes
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_failed_read_reaches_the_caller_and_writes_nothing(case: str, env: dict[str, str], monkeypatch: Any) -> None:
    target, mode, _readers, call = CASES[case]
    path = env[target]
    before = _written(env)
    old = os.stat(path).st_mode & 0o7777
    os.chmod(path, mode)
    try:
        with pytest.raises(PermissionError):
            call(env, monkeypatch)
    finally:
        os.chmod(path, old)
    assert _written(env) == before, "a read failed, and the call still wrote a block"
    call(env, monkeypatch)  # the positive control: the same call with the mode restored


@needs_modes
@pytest.mark.parametrize("dry", [True, False], ids=["dry-run", "real-run"])
def test_an_unreadable_day_file_stops_a_summarised_transcript(dry: bool, env: dict[str, str], monkeypatch: Any) -> None:
    """The day file holds the digest but cannot be read: the run raises, returns no id and adds no block."""
    held = open(env["day"], "rb").read()
    assert _hash(env) in held.decode("utf-8")
    old = os.stat(env["day"]).st_mode & 0o7777
    os.chmod(env["day"], 0o200)
    printed = io.StringIO()
    monkeypatch.setattr(sys, "stdout", printed)
    try:
        with pytest.raises(PermissionError):
            _summary(env, dry)
    finally:
        os.chmod(env["day"], old)
    assert open(env["day"], "rb").read() == held and "Would write" not in printed.getvalue()
    assert _summary(env, dry) is None, "the positive control: a readable day file gives the dedup skip"


@pytest.mark.parametrize("dry", [True, False], ids=["dry-run", "real-run"])
def test_a_day_file_that_is_a_folder_stops_the_summary(dry: bool, env: dict[str, str], monkeypatch: Any) -> None:
    """A folder in place of the day file is not an empty day: the run raises and prints nothing to write."""
    os.rename(env["day"], env["day"] + ".held")
    os.mkdir(env["day"])
    printed = io.StringIO()
    monkeypatch.setattr(sys, "stdout", printed)
    with pytest.raises(PermissionError if sys.platform == "win32" else IsADirectoryError):
        _summary(env, dry)
    assert "Would write" not in printed.getvalue() and os.listdir(env["day"]) == []
    os.rmdir(env["day"])
    os.rename(env["day"] + ".held", env["day"])
    assert _summary(env, dry) is None, "the positive control: the held day file gives the dedup skip"


def test_a_symbolic_link_loop_in_the_transcript_folder_reaches_the_caller(env: dict[str, str]) -> None:
    if sys.platform == "win32":
        pytest.skip("a symbolic link needs a privilege on Windows")
    loop = os.path.join(env["projects"], "loop.jsonl")
    found = transcript_capture.find_recent_transcripts()
    assert [os.path.normcase(os.path.normpath(p)) for p in found] == [os.path.normcase(os.path.normpath(env["t"]))], "the positive control"
    os.symlink(loop, loop)
    with pytest.raises(OSError):
        transcript_capture.find_recent_transcripts()


def _tree(func: Any) -> ast.AST:
    return ast.parse(textwrap.dedent(inspect.getsource(func)))


def _calls(func: Any) -> set[str]:
    """The names a function calls: ``open``, ``os.stat`` as ``stat``, ``read_transcript``."""
    out = set()
    for node in ast.walk(_tree(func)):
        if isinstance(node, ast.Call):
            out.add(node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", ""))
    return out


def test_every_reader_on_the_three_paths_is_driven_by_a_case() -> None:
    """A function of the three path modules that reads a file, or calls a reader, is in READERS and in a case."""
    readers = {name for funcs in READERS.values() for name in funcs} - {"main"}
    found = {"_walk_error"}  # it reads nothing: os.walk hands it each folder that it cannot list
    for module in _PATH_MODULES:
        for name, func in vars(module).items():
            if inspect.isfunction(func) and func.__module__ == module.__name__ and _calls(func) & (_PRIMITIVES | readers):
                found.add(name)
    assert found == set().union(*(READERS[m] for m in _PATH_MODULES))
    driven = set().union(*(case[2] for case in CASES.values()))
    for module, funcs in READERS.items():
        for name in funcs:
            key = f"{module.__name__.rsplit('.', 1)[-1]}.main" if name == "main" else name
            assert key in driven, f"no case drives a failed read through {module.__name__}.{name}"


def test_no_reader_turns_a_read_error_into_a_value() -> None:
    """No reader uses an os.path check that hides an error or catches more than a missing file. The refusal of a text is none."""
    for module, funcs in READERS.items():
        for name in funcs:
            assert not _calls(getattr(module, name)) & _SWALLOWING, f"{name} uses an os.path check that hides errors"
            for node in ast.walk(_tree(getattr(module, name))):
                if isinstance(node, ast.ExceptHandler):
                    caught = ast.unparse(node.type) if node.type is not None else "BaseException"
                    assert caught in {"FileNotFoundError", "json.JSONDecodeError", "FileExistsError", "TextRefused"}, (
                        f"{name} catches {caught}"
                    )


def test_an_empty_day_file_gets_the_header(env: dict[str, str]) -> None:
    """The header test reads the day file text under the lock: an empty file gets the header, a held one does not."""
    open(env["day"], "w", encoding="utf-8").close()
    assert _summary(env, False) and open(env["day"], encoding="utf-8").read().startswith("# Session Summaries")
    with open(env["t"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"role": "user", "content": "We decided to add one more line here."}) + "\n")
    assert _summary(env, False) and open(env["day"], encoding="utf-8").read().count("# Session Summaries") == 1


def test_a_memory_path_that_is_a_file_stops_the_log_scan(tmp_path) -> None:
    """Only a missing ``memory`` folder means no logs: a file in its place is an error the caller sees."""
    (tmp_path / "memory").write_text("not a folder", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        capture.find_all_logs(str(tmp_path))
    (tmp_path / "memory").unlink()
    assert capture.find_all_logs(str(tmp_path)) == []
