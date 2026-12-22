# Copyright 2026 STARGA, Inc.
"""Small points of the encrypted start: cells for doors a planted fault passed, and five answers made true.

* A store that starts and then refuses one sealed file: the drop stays, and a one-shot inbox pass
  moves no drop to ``_failed`` before the whole pass is decided.
* ``mm ingest-serve --replay-only`` and the real form of ``mm install`` refuse at their door: the
  body (the replay, the install) is never reached.
* A one-shot inbox pass over a media file and its sidecar refuses before it lists the folder.
* ``mm daemon --once`` exits 1 when a job reports ``failed``, ``error`` or ``timeout``.
* An entry whose reason says that it takes no workspace does not name the workspace in its answer.
* The gRPC recall answer carries the ``error`` text of a refusal or an error body.
"""

from __future__ import annotations

import json
import os
import time

import pytest
from _f6_lists import ANSWER_CLASS, ANSWERS_WITHOUT_STORE
from _f6_sites import build
from _f6_sweep import call_child, copy, fill, snapshot
from test_encrypted_start_entry_sweep import ENTRIES
from test_encrypted_start_watch_commands import _add_work

from mind_mem import daemon, inbox, mm_cli
from mind_mem.storage.refusal import StoreRefused

FAILED = "backend:short-passphrase"
NO_WORKSPACE = sorted(e for e, why in ANSWERS_WITHOUT_STORE.items() if ANSWER_CLASS[e] == 1 and "takes no workspace" in why)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    built = build(str(tmp_path_factory.mktemp("w12")), "backend")
    for state in ("ws", "plain"):
        _add_work(built[state])
    return built


def _folder(tmp_path, *names: str) -> str:
    """An inbox with *names*, the first the oldest."""
    folder = tmp_path / "in"
    folder.mkdir()
    for age, name in zip(range(90, 0, -10), names):
        (folder / name).write_bytes(f"the drop {name}\n".encode())
        os.utime(folder / name, (time.time() - age,) * 2)
    return str(folder)


def _names(folder: str) -> list[str]:
    """The base names of the drops under a staging folder (each pass stages into a folder of its own)."""
    return sorted(n for _r, _d, files in os.walk(folder) for n in files if not n.endswith(".error.txt"))


def _refuse_on(name: str, ws: str, ingested: list[str]):
    """A text handler that ingests every drop but *name*, which it refuses (one sealed file does not open), and ``bad.txt``."""

    def handler(workspace: str, path: str) -> str:
        if os.path.basename(path) == name:
            raise StoreRefused("a sealed file does not open", cause="decrypt_failed", workspace=ws)
        if os.path.basename(path) == "bad.txt":
            raise ValueError("an error of this one drop")
        ingested.append(os.path.basename(path))
        return f"INBOX-{len(ingested)}"

    return handler


# --------------------------------------------------------------------------- a refusal after the start


def test_process_file_with_a_sealed_file_that_does_not_open_raises_and_the_drop_stays(template, tmp_path, monkeypatch) -> None:
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    drops = _folder(tmp_path, "note.txt")
    monkeypatch.setitem(inbox._HANDLERS, "text", _refuse_on("note.txt", ws, []))
    before = snapshot(drops)
    with pytest.raises(StoreRefused) as raised:
        inbox.process_file(ws, os.path.join(drops, "note.txt"), processed_dir=drops + "/_processed", failed_dir=drops + "/_failed")
    assert raised.value.cause == "decrypt_failed" and snapshot(drops) == before
    assert not os.path.exists(os.path.join(drops, "_failed")), "the drop of a refusal went to the failed folder"


@pytest.mark.parametrize("door", ["process_once", "inbox-watch --once"])
def test_a_refusal_in_the_pass_moves_no_drop_of_an_unknown_type_to_failed(template, tmp_path, monkeypatch, door) -> None:
    """The older drop of an unknown type, and a drop that fails, come first; the refusal comes at the text drop after them."""
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    drops = _folder(tmp_path, "older.xyz", "bad.txt", "note.txt")
    monkeypatch.setitem(inbox._HANDLERS, "text", _refuse_on("note.txt", ws, []))
    before = snapshot(drops)
    with pytest.raises(StoreRefused if door == "process_once" else SystemExit):
        inbox.InboxWatcher(ws, drops).process_once() if door == "process_once" else mm_cli.main(["inbox-watch", drops, "--once"])
    assert snapshot(drops) == before, "a drop moved before the pass was decided"


def test_a_drop_ingested_before_the_refusal_is_moved_and_the_rest_stays(template, tmp_path, monkeypatch) -> None:
    """Its block is written, so it is moved at once: taking it again would write a second block."""
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    drops = _folder(tmp_path, "first.txt", "older.xyz", "sealed.txt")
    ingested: list[str] = []
    monkeypatch.setitem(inbox._HANDLERS, "text", _refuse_on("sealed.txt", ws, ingested))
    with pytest.raises(StoreRefused):
        inbox.InboxWatcher(ws, drops).process_once()
    assert ingested == ["first.txt"] and _names(drops + "/_processed") == ["first.txt"]
    assert {"older.xyz", "sealed.txt"} <= set(os.listdir(drops)) and _names(drops + "/_failed") == []


def test_control_with_no_refusal_the_pass_still_moves_the_failed_drop_and_the_ingested_one(template, tmp_path, monkeypatch) -> None:
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    drops = _folder(tmp_path, "older.xyz", "note.txt")
    monkeypatch.setitem(inbox._HANDLERS, "text", _refuse_on("none", ws, []))
    results = inbox.InboxWatcher(ws, drops).process_once()
    assert [(r.handler, r.ok) for r in results] == [("unknown", False), ("text", True)]
    assert _names(drops + "/_processed") == ["note.txt"] and _names(drops + "/_failed") == ["older.xyz"]
    assert sorted(os.listdir(drops)) == ["_failed", "_processed"]


# --------------------------------------------------------------------------- a failed start at the door


def test_process_once_with_a_consumed_sidecar_refuses_before_it_lists_the_folder(template, tmp_path, monkeypatch) -> None:
    ws = copy(template, "sealed", tmp_path, monkeypatch, FAILED)
    drops = _folder(tmp_path, "photo.png", "photo.png.txt")
    probed: list[str] = []
    monkeypatch.setattr(inbox, "_multimodal_enabled", lambda workspace: probed.append(workspace) or True)
    before = snapshot(drops)
    with pytest.raises(StoreRefused):
        inbox.InboxWatcher(ws, drops).process_once()
    assert probed == [] and snapshot(drops) == before, "the folder was listed before the store started"


def test_ingest_serve_replay_only_refuses_at_its_door_before_the_replay(template, tmp_path, monkeypatch, capsys) -> None:
    import mind_mem.ingestion_pipeline as pipeline

    ws = copy(template, "sealed", tmp_path, monkeypatch, FAILED)
    replayed: list[str] = []
    monkeypatch.setattr(pipeline, "replay_wal", lambda workspace, wal: replayed.append(workspace))
    before = snapshot(ws)
    with pytest.raises(SystemExit) as ended:
        mm_cli.main(["ingest-serve", "--replay-only"])
    assert (ended.value.code, replayed) == (1, []), "the replay ran under a failed start"
    assert snapshot(ws) == before and "cause: passphrase_too_short" in capsys.readouterr().err


def test_mm_install_in_its_real_form_refuses_at_its_door_and_writes_nothing(template, tmp_path, monkeypatch, capsys) -> None:
    import mind_mem.hook_installer as installer

    ws = copy(template, "sealed", tmp_path, monkeypatch, FAILED)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    called: list[str] = []
    real = installer.install_config
    monkeypatch.setattr(installer, "install_config", lambda *a, **k: called.append(a[0]) or real(*a, **k))
    before = snapshot(ws)
    with pytest.raises(SystemExit) as ended:
        mm_cli.main(["install", "codex"])
    assert (ended.value.code, called) == (1, []), "the install ran under a failed start"
    assert snapshot(ws) == before and list(home.iterdir()) == [] and "cause: passphrase_too_short" in capsys.readouterr().err


# --------------------------------------------------------------------------- mm daemon --once


@pytest.mark.parametrize("status", ["failed", "error", "timeout"])
def test_daemon_once_exits_1_and_names_the_job_that_reports_its_failure(template, tmp_path, monkeypatch, capsys, status) -> None:
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    monkeypatch.setitem(daemon._TASK_RUNNERS, "dream_cycle", lambda workspace, extras: {"job": "dream_cycle", "status": status})
    assert daemon.run_daemon(ws, once=True) == 1
    assert "1 of 1 task(s) failed — dream_cycle" in capsys.readouterr().out


@pytest.mark.parametrize("summary", [{"job": "dream_cycle", "status": "ok"}, {"ok": True, "errors": 0}])
def test_control_daemon_once_exits_0_for_a_job_that_reports_no_failure(template, tmp_path, monkeypatch, summary) -> None:
    ws = copy(template, "sealed", tmp_path, monkeypatch, None)
    monkeypatch.setitem(daemon._TASK_RUNNERS, "dream_cycle", lambda workspace, extras: summary)
    assert daemon.run_daemon(ws, once=True) == 0


# --------------------------------------------------------------------------- the reasons of the list


@pytest.mark.parametrize("entry", NO_WORKSPACE)
def test_an_entry_that_takes_no_workspace_by_its_reason_does_not_name_it(template, tmp_path, monkeypatch, entry) -> None:
    """Run inside the workspace, with ``MIND_MEM_WORKSPACE`` set to it: the answer names no path of it but the paths its argv names."""
    kind, target, argv = ENTRIES[entry]
    ws = copy(template, "unsealed", tmp_path, monkeypatch, None)
    args = [fill(a, ws, template["staged"]) for a in argv]
    answer, _seen = call_child(kind, target, args, ws, tmp_path)
    got = json.loads(answer)
    text = got["out"] + got["err"]
    for arg in sorted((a for a in args if isinstance(a, str) and os.path.isabs(a)), key=len, reverse=True):
        text = text.replace(arg, "").replace(os.path.realpath(arg), "")
    named = [w for w in {ws, os.path.realpath(ws)} if w in text]
    assert named == [], f"{entry} takes no workspace by its reason, but its answer names it: {got['out'][:300]}"


def test_mm_detect_names_the_workspace_for_the_config_paths_and_reads_no_corpus_file(template, tmp_path, monkeypatch) -> None:
    """It answers under a failed start; under the workspace it opens only the config (the log settings), never a corpus file."""
    from _f6_sweep import everything

    assert "takes no workspace" not in ANSWERS_WITHOUT_STORE["sub:mm detect"]
    kind, target, argv = ENTRIES["sub:mm detect"]
    ws = copy(template, "sealed", tmp_path, monkeypatch, FAILED)
    watch = everything(ws)
    answer, seen = call_child(kind, target, list(argv), ws, tmp_path, watch=watch)
    got = json.loads(answer)
    assert got["rc"] == 0 and json.loads(got["out"])["workspace"] == ws, got
    assert {p for p, _f in seen["opens"] if p in watch} <= {os.path.join(ws, "mind-mem.json")}


# --------------------------------------------------------------------------- the gRPC recall answer


def test_the_grpc_recall_answer_carries_the_refusal_and_keeps_its_payload(template, tmp_path, monkeypatch) -> None:
    from mind_mem.api.grpc_server import RecallRequest, handle_recall

    copy(template, "sealed", tmp_path, monkeypatch, FAILED)
    got = handle_recall(RecallRequest(query="the plan"))
    body = json.loads(got.payload)
    assert (got.error, body["code"], body["cause"]) == ("encrypted store cannot start", body["code"], "passphrase_too_short")
    assert body["error"] == got.error


def test_the_grpc_recall_answer_carries_an_error_body_and_a_result_carries_none(template, tmp_path, monkeypatch) -> None:
    from mind_mem.api.grpc_server import RecallRequest, _build_servicer, handle_recall

    copy(template, "sealed", tmp_path, monkeypatch, None)
    bad = handle_recall(RecallRequest(query="the plan", format="xml"))
    assert bad.error == json.loads(bad.payload)["error"] and "format must be" in bad.error
    good = handle_recall(RecallRequest(query="the plan"))
    assert good.error is None and "error" not in json.loads(good.payload)
    pytest.importorskip("grpc")
    assert _build_servicer().Recall({"query": "the plan"}, None)["error"] is None
