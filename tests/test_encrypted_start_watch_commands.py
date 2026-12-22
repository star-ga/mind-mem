# Copyright 2026 STARGA, Inc.
"""``mm inbox-watch``, ``mm daemon`` and ``mm ingest-serve`` on a failed start: one ``ERROR:`` line, and nothing moves.

Each command runs in its one-shot form (``--once``, ``--replay-only``) and in
its long-running form, with work to do: two pending drops, one enabled task,
one record in the write-ahead log. A store that does not start ends each form
at its start with exit status 1, one ``ERROR:`` line on stderr and nothing on
stdout. Every file of the workspace and every pending drop keeps its place and
its bytes. The library calls below the commands raise the refusal before a
file moves, and a refusal in the middle of a run leaves the drop where it is.
"""

from __future__ import annotations

import json
import os
import socket
import time

import pytest
from _f6_sites import build
from _f6_sweep import call_child, cause_code, cli_refusal, copy, snapshot

from mind_mem import daemon, inbox
from mind_mem.block_create import BlockStoreError
from mind_mem.spec_binding import SpecBindingManager
from mind_mem.storage.refusal import StoreRefused

CASES = ("backend:short-passphrase", "backend:no-passphrase", "backend:damaged-salt", "passphrase:short-passphrase")
FORMS: dict[str, list[str]] = {
    "inbox once": ["inbox-watch", "$IN", "--once"],
    "inbox long": ["inbox-watch", "$IN"],
    "daemon once": ["daemon", "--once"],
    "daemon long": ["daemon"],
    "ingest replay": ["ingest-serve", "--replay-only"],
    "ingest long": ["ingest-serve", "--no-wal", "--port", "$PORT"],
}


@pytest.fixture(scope="module")
def templates(tmp_path_factory):
    built: dict[str, dict[str, str]] = {}

    def get(mode: str) -> dict[str, str]:
        if mode not in built:
            built[mode] = build(str(tmp_path_factory.mktemp(f"f6-watch-{mode}")), mode)
            for state in ("ws", "plain"):
                _add_work(built[mode][state])
        return built[mode]

    return get


def _add_work(ws: str) -> None:
    """One enabled task, the ingest door with one record in its log."""
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as fh:
        config = json.load(fh)
    config["daemon"] = {"enabled": True, "dream_cycle": {"auto_interval_seconds": 60, "dry_run": True}}
    config.setdefault("v4", {})["ingest_serve"] = {"enabled": True}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config, fh)
    SpecBindingManager(path).rebind(path)
    with open(os.path.join(ws, "memory", "ingest-wal.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": "an event of the last run", "source": "test"}) + "\n")


def _drops(tmp_path) -> str:
    """An inbox with a drop of an unknown type (it goes to ``_failed`` with no store) that is older than a text drop."""
    folder = tmp_path / "in"
    folder.mkdir()
    for age, name in ((60, "older.xyz"), (30, "note.txt")):
        (folder / name).write_text(f"the drop {name}\n", encoding="utf-8")
        os.utime(folder / name, (time.time() - age,) * 2)
    return str(folder)


def _free_port() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def _run(form: str, ws: str, drops: str, tmp_path) -> tuple[str, dict]:
    values = {"$IN": drops, "$PORT": _free_port()}
    return call_child("script", "mind_mem.mm_cli:main", [values.get(a, a) for a in FORMS[form]], ws, tmp_path)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("form", FORMS)
def test_a_failed_start_ends_the_command_with_one_error_line_and_moves_nothing(templates, tmp_path, monkeypatch, form, case) -> None:
    ws = copy(templates(case.split(":")[0]), "sealed", tmp_path, monkeypatch, case)
    drops = _drops(tmp_path)
    before = snapshot(ws), snapshot(drops)
    answer, seen = _run(form, ws, drops, tmp_path)
    got = json.loads(answer)
    assert cli_refusal(answer, cause_code(case), os.path.realpath(ws)) is None, answer[:600]
    assert (got["rc"], got["out"]) == (1, ""), answer[:600]
    assert sum(line.startswith("ERROR:") for line in got["err"].splitlines()) == 1, got["err"]
    assert (snapshot(ws), snapshot(drops)) == before, "a file moved or changed"
    assert sorted(os.listdir(drops)) == ["note.txt", "older.xyz"], "a staging folder was made"
    assert seen["opens"] == []


@pytest.mark.parametrize("form", ["inbox once", "daemon once", "ingest replay"])
def test_control_with_the_good_passphrase_the_one_shot_form_does_its_work(templates, tmp_path, monkeypatch, form) -> None:
    ws = copy(templates("backend"), "sealed", tmp_path, monkeypatch, None)
    drops = _drops(tmp_path)
    got = json.loads(_run(form, ws, drops, tmp_path)[0])
    done = {"inbox once": "processed 1 ok, 1 failed (of 2)", "daemon once": "[once] dream_cycle: {'ok': True", "ingest replay": '"written"'}
    assert done[form] in got["out"], got


def _failed(templates, tmp_path, monkeypatch) -> tuple[str, str]:
    return copy(templates("backend"), "sealed", tmp_path, monkeypatch, "backend:short-passphrase"), _drops(tmp_path)


def test_process_file_raises_the_refusal_and_the_drop_stays(templates, tmp_path, monkeypatch) -> None:
    ws, drops = _failed(templates, tmp_path, monkeypatch)
    before = snapshot(drops)
    with pytest.raises(StoreRefused) as raised:
        inbox.process_file(ws, os.path.join(drops, "note.txt"), processed_dir=drops + "/_processed", failed_dir=drops + "/_failed")
    assert raised.value.cause == "passphrase_too_short" and snapshot(drops) == before


@pytest.mark.parametrize("call", ["process_once", "start"])
def test_the_watcher_raises_the_refusal_before_the_first_drop_moves(templates, tmp_path, monkeypatch, call) -> None:
    ws, drops = _failed(templates, tmp_path, monkeypatch)
    before = snapshot(drops)
    with pytest.raises(StoreRefused):
        getattr(inbox.InboxWatcher(ws, drops, interval=30.0), call)()
    assert snapshot(drops) == before


def test_a_refusal_in_the_middle_of_the_watch_leaves_the_drops_and_the_next_pass_takes_them(templates, tmp_path, monkeypatch) -> None:
    ws = copy(templates("backend"), "sealed", tmp_path, monkeypatch, None)
    drops = _drops(tmp_path)
    os.remove(os.path.join(drops, "older.xyz"))
    before, calls = snapshot(drops), []

    def refuse_once(workspace: str, path: str) -> str:
        calls.append(snapshot(drops))
        if len(calls) == 1:
            raise StoreRefused("the store refuses", cause="start_failed", workspace=workspace)
        return "INBOX-X"

    monkeypatch.setitem(inbox._HANDLERS, "text", refuse_once)
    results: list[inbox.IngestResult] = []
    watcher = inbox.InboxWatcher(ws, drops, interval=0.5, on_result=results.append)
    watcher.start()
    deadline = time.monotonic() + 30
    while not results and time.monotonic() < deadline:
        time.sleep(0.05)
    watcher.stop()
    assert calls[:2] == [before, before] and [r.ok for r in results] == [True]


def test_an_error_of_one_drop_is_no_refusal_and_still_goes_to_the_failed_folder(templates, tmp_path, monkeypatch) -> None:
    ws = copy(templates("backend"), "sealed", tmp_path, monkeypatch, None)
    drops = _drops(tmp_path)

    def taken(workspace: str, path: str) -> str:
        raise BlockStoreError("the ids are all taken")

    monkeypatch.setitem(inbox._HANDLERS, "text", taken)
    results = inbox.InboxWatcher(ws, drops).process_once()
    assert [r.ok for r in results] == [False, False] and not os.path.exists(os.path.join(drops, "note.txt"))


@pytest.mark.parametrize("once", [True, False])
def test_run_daemon_raises_the_refusal_before_its_banner(templates, tmp_path, monkeypatch, capsys, once) -> None:
    ws, _drops_folder = _failed(templates, tmp_path, monkeypatch)
    monkeypatch.setattr(daemon.Daemon, "start", lambda self, tasks: self.stop())  # with no start in front, the long form would wait
    with pytest.raises(StoreRefused):
        daemon.run_daemon(ws, once=once)
    assert capsys.readouterr().out == ""


def test_run_daemon_once_passes_a_late_refusal_on_and_counts_every_other_error(templates, tmp_path, monkeypatch) -> None:
    ws = copy(templates("backend"), "sealed", tmp_path, monkeypatch, None)

    def runner(error: Exception):
        def run(workspace: str, extras: dict) -> dict:
            raise error

        return run

    monkeypatch.setitem(daemon._TASK_RUNNERS, "dream_cycle", runner(BlockStoreError("one record")))
    assert daemon.run_daemon(ws, once=True) == 1
    refusal = StoreRefused("a sealed file does not open", cause="decrypt_failed", workspace=ws)
    monkeypatch.setitem(daemon._TASK_RUNNERS, "dream_cycle", runner(refusal))
    with pytest.raises(StoreRefused):
        daemon.run_daemon(ws, once=True)
