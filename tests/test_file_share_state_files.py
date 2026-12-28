# Copyright 2026 STARGA, Inc.
"""The state files outside the corpus: a replace waits for a reader that holds no lock, a read waits for the replace.

``test_file_share.py`` states the rule for the corpus files, and
``test_file_share_reads.py`` holds more reads and a refusal that does not end. This file holds
the other files that one process replaces while another reads them without a
lock, and :data:`SHARED` and :data:`PLAIN`: together every replace in
``src/mind_mem``, each with its side of the rule. Two of these reads lost data
when Windows refused them: a refused read of the usage ledger or of the model
registry counted as an empty file, and the next write replaced the history.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

import pytest
from test_file_share import PASSPHRASE, _refuse_open, _refuse_replace, _workspace, clock  # noqa: F401 - a fixture
from write_class.door_scan import raw_scan

from mind_mem import (
    apply_engine,
    category_distiller,
    client_config_io,
    encryption,
    extraction_feedback,
    federation_connect,
    llm_noise_profile,
    memory_index,
    model_gate,
    online_trainer,
    recall_vector,
    self_update,
    spec_binding,
    undo_journal,
    usage_meter,
    vector_sqlite_generation,
    wal_legacy,
    write_ahead_log,
)
from mind_mem.agent_bridge import VaultBlock, VaultBridge
from mind_mem.file_share import read_text
from mind_mem.ingestion_pipeline import WriteAheadLog

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = {"_id": "D-20261221-001", "Statement": "kept", "Status": "active"}


def _text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _put(path: str, data: object) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Path(path).write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def _w_category(ws):
    path = _put(os.path.join(ws, "categories", "security.md"), "old")
    distiller = category_distiller.CategoryDistiller()
    return path, lambda: distiller._write_category_file("security", [RECORD], ws), lambda: "kept" in _text(path)


def _w_update_state(ws):
    path = str(self_update.STATE_FILE)
    return path, lambda: self_update._write_state({"n": 1}), lambda: self_update._read_state() == {"n": 1}


def _w_index_page(ws):
    path = _put(os.path.join(ws, "INDEX.md"), "old")
    return path, lambda: memory_index._write_if_changed(path, "new"), lambda: _text(path) == "new"


def _w_salt(ws):
    path = _put(os.path.join(ws, "salt"), "old")
    return path, lambda: encryption._write_key_material(path, b"new"), lambda: _text(path) == "new"


def _w_usage(ws):
    path = usage_meter.ledger_path(ws)
    write = lambda: usage_meter.record_call(ws, operation="probe", prompt_tokens=1, completion_tokens=2)  # noqa: E731
    return path, write, lambda: usage_meter.load_ledger(ws)[1] is None and os.path.isfile(path)


def _w_wal_entry(ws):
    path = _put(os.path.join(ws, ".mind-mem-wal", "e.json"), {})
    return path, lambda: wal_legacy._rewrite(path, {"n": 1}), lambda: json.loads(_text(path)) == {"n": 1}


def _w_live_config(ws):
    path = _put(os.path.join(ws, "mind-mem.json"), {"n": 1})

    def write() -> None:
        with apply_engine._live_config_kept(ws):
            Path(path).write_text("{}", encoding="utf-8")

    return path, write, lambda: json.loads(_text(path)) == {"n": 1}


def _w_checkpoint(ws):
    log = WriteAheadLog(os.path.join(ws, "memory", "ingest.wal"))
    return log.checkpoint_path, lambda: log.advance(2), lambda: log.applied_count() == 2


def _w_sealed(ws):
    path = _put(os.path.join(ws, undo_journal.SEALED), {"status": "applied"})
    return path, lambda: undo_journal.mark_sealed(ws, "rolled_back"), lambda: json.loads(_text(path))["status"] == "rolled_back"


def _w_binding(ws):
    config = _put(os.path.join(ws, "mind-mem.json"), {"n": 1})
    path = os.path.join(ws, ".spec_binding.json")
    return path, lambda: spec_binding.SpecBindingManager(config).bind(config), lambda: spec_binding.SpecBindingManager(config).verify()[0]


def _w_client(ws):
    path = _put(os.path.join(ws, "client.json"), "{}")
    return path, lambda: client_config_io.atomic_write_text(path, "new"), lambda: _text(path) == "new"


def _w_registry(ws):
    path = _put(os.path.join(ws, "gate.json"), {})
    return path, lambda: model_gate._atomic_write_json(Path(path), {"n": 1}), lambda: _text(path) == '{\n  "n": 1\n}\n'


def _w_connect(ws):
    path = _put(os.path.join(ws, "mind-mem.json"), {})
    return path, lambda: federation_connect._write_config(path, {"n": 1}), lambda: json.loads(_text(path)) == {"n": 1}


def _w_feedback(ws):
    store = extraction_feedback.ExtractionFeedback(path=os.path.join(ws, "feedback.json"))
    store.records = [{"n": 1}]
    return store.path, store._save, lambda: json.loads(_text(store.path))["records"] == [{"n": 1}]


def _w_vault_note(ws):
    path = _put(os.path.join(ws, "n.md"), "old")
    note = VaultBlock(relative_path="n.md", block_id="D-1", block_type="note", title="t", body="new body")
    return path, lambda: VaultBridge(vault_root=ws).write(note, overwrite=True), lambda: "new body" in _text(path)


def _w_noise(ws):
    path = os.path.join(ws, "noise.json")
    return path, lambda: llm_noise_profile.LLMNoiseProfiler().save(path, at=1.0), lambda: json.loads(_text(path))["saved_at"] == 1.0


def _w_cursor(ws):
    path = online_trainer.cursor_path(ws)
    cursor = {"consumed": 3, "last_signal_id": "s"}
    return path, lambda: online_trainer._write_cursor(ws, cursor), lambda: online_trainer.read_cursor(ws) == cursor


def _w_config_set(ws):
    from mind_mem.mm_cli import config_set

    path = _put(os.path.join(ws, "mind-mem.json"), {"recall": {"limit": 1}})
    return path, lambda: config_set(path, "recall.limit", 7), lambda: json.loads(_text(path))["recall"]["limit"] == 7


def _w_vector_index(ws):
    path = _put(os.path.join(ws, ".mind-mem-vectors", "index.json"), {})
    write = lambda: recall_vector.save_local_index(ws, ".mind-mem-vectors", {"blocks": [RECORD]})  # noqa: E731
    return path, write, lambda: json.loads(_text(path))["blocks"] == [RECORD]


def _w_vector_meta(ws):
    path = _put(os.path.join(ws, ".mind-mem-index", "vec_meta.json"), {})
    return path, lambda: vector_sqlite_generation._write_meta(path, {"n": 1}), lambda: json.loads(_text(path)) == {"n": 1}


WRITERS: list[Callable] = [value for name, value in sorted(globals().items()) if name.startswith("_w_")]


@pytest.fixture(autouse=True)
def _own_state(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path_factory.mktemp("state")
    monkeypatch.setattr(self_update, "STATE_DIR", folder)
    monkeypatch.setattr(self_update, "STATE_FILE", folder / "update_state.json")
    monkeypatch.setenv("MIND_MEM_GATE_REGISTRY", str(folder / "gate.json"))
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


@pytest.mark.parametrize("site", WRITERS, ids=lambda f: f.__name__[3:])
def test_a_write_waits_for_the_reader_of_its_target(site, tmp_path, clock, monkeypatch) -> None:  # noqa: F811
    path, write, landed = site(_workspace(tmp_path))
    refused = _refuse_replace(monkeypatch, path, 3)
    write()
    assert len(refused) == 3 and clock.sleeps == 3
    assert landed()


def test_an_unreadable_feedback_file_is_moved_while_a_reader_has_it_open(tmp_path, clock, monkeypatch) -> None:  # noqa: F811
    path = _put(str(tmp_path / "feedback.json"), "{not json")
    refused = _refuse_replace(monkeypatch, path + ".corrupt", 3)
    extraction_feedback.ExtractionFeedback(path=path)
    assert len(refused) == 3 and _text(path + ".corrupt") == "{not json"


def _r_context(ws):
    path = _put(os.path.join(ws, "categories", "credentials.md"), "the page text")
    distiller = category_distiller.CategoryDistiller()
    return path, lambda: "the page text" in distiller.get_category_context("which security credential leaked", ws)


def _r_usage(ws):
    usage_meter.record_call(ws, operation="probe", prompt_tokens=1, completion_tokens=2)

    def keeps_the_count() -> bool:
        usage_meter.record_call(ws, operation="probe", prompt_tokens=1, completion_tokens=2)
        return [day.calls for day in usage_meter.load_ledger(ws)[0].values()] == [2]

    return usage_meter.ledger_path(ws), keeps_the_count


def _r_registry(ws):
    path = _put(str(model_gate._registry_path()), {"m": {"n": 1}})
    return path, lambda: model_gate._load_registry() == {"m": {"n": 1}}


def _r_promotions(ws):
    path = _put(os.path.join(ws, "promotions.json"), {"models": {"m": {}}, "events": []})
    return path, lambda: model_gate.load_promotion_ledger(path)["models"] == {"m": {}}


def _r_feedback(ws):
    path = _put(os.path.join(ws, "feedback.json"), {"records": [{"n": 1}], "stats": {}})
    return path, lambda: extraction_feedback.ExtractionFeedback(path=path).records == [{"n": 1}] and os.path.isfile(path)


def _r_binding(ws):
    _w_binding(ws)[1]()
    config = os.path.join(ws, "mind-mem.json")
    return os.path.join(ws, ".spec_binding.json"), lambda: spec_binding.SpecBindingManager(config).verify()[0]


def _r_bound_config(ws):
    _w_binding(ws)[1]()
    config = os.path.join(ws, "mind-mem.json")
    return config, lambda: spec_binding.SpecBindingManager(config).verify()[0]


def _r_wal_scan(ws):
    path = _put(os.path.join(ws, ".mind-mem-wal", "e.json"), {"status": "pending"})
    return path, lambda: write_ahead_log.WAL(ws)._scan() == (1, 0)


def _r_sealed(ws):
    path = _put(
        os.path.join(ws, undo_journal.SEALED),
        {"version": undo_journal.SEALED_VERSION, "status": "applied", "records": [], "header": {"snap_id": os.path.basename(ws)}},
    )
    return path, lambda: undo_journal.load_sealed(ws)[0] is not None


def _r_cursor(ws):
    _w_cursor(ws)[1]()
    return online_trainer.cursor_path(ws), lambda: online_trainer.read_cursor(ws)["consumed"] == 3


def _r_noise(ws):
    path = _put(os.path.join(ws, "noise.json"), {"profiles": {"p": {"provider_id": "p"}}})
    profiler = llm_noise_profile.LLMNoiseProfiler()
    return path, lambda: profiler.load(path) is None and "p" in profiler._profiles


def _r_checkpoint(ws):
    log = WriteAheadLog(os.path.join(ws, "memory", "ingest.wal"))
    log.advance(2)
    return log.checkpoint_path, lambda: log.applied_count() == 2


def _r_update_state(ws):
    self_update._write_state({"n": 1})
    return str(self_update.STATE_FILE), lambda: self_update._read_state() == {"n": 1}


def _r_vault_note(ws):
    path = _put(os.path.join(ws, "n.md"), "---\nid: D-1\n---\nbody\n")
    return path, lambda: [b.relative_path for b in VaultBridge(vault_root=ws).scan()] == ["n.md"]


READERS: list[Callable] = [value for name, value in sorted(globals().items()) if name.startswith("_r_")]


@pytest.mark.parametrize("site", READERS, ids=lambda f: f.__name__[3:])
def test_a_read_waits_for_the_replace_of_its_file(site, tmp_path, clock, monkeypatch) -> None:  # noqa: F811
    path, reads_true_state = site(_workspace(tmp_path))
    refused = _refuse_open(monkeypatch, path, 3)
    assert reads_true_state()
    assert len(refused) == 3 and clock.sleeps == 3


#: Every replace whose target has a reader that holds no lock.
SHARED = {
    "apply_engine.py::_live_config_kept",
    "apply_engine.py::_save_intel_state",
    "backup_restore.py::_whole_file",  # a program that copies the older archive away can have it open
    "block_store.py::_atomic_write",
    "category_distiller.py::CategoryDistiller._write_category_file",
    "category_distiller.py::CategoryDistiller._distill",
    "category_pages.py::forget",
    "client_config_io.py::atomic_write_text",
    "key_rotation.py::_replace_all",
    "key_pending.py::put_aside",  # a start can read it
    "encryption.py::_replace_corpus_file",
    "encryption.py::_write_key_material",
    "evidence_recovery.py::recover_chain",
    "extraction_feedback.py::ExtractionFeedback._quarantine",
    "extraction_feedback.py::ExtractionFeedback._save",
    "federation_connect.py::_write_config",
    "hash_chain_v2.py::write_head",
    "ingestion_pipeline.py::WriteAheadLog._set_applied",
    "ingestion_pipeline.py::WriteAheadLog.compact",
    "intel_scan.py::save_intel_state",
    "intel_scan.py::write_derived",
    "importers/late_record.py::noted_run",
    "lifecycle_pending.py::ArchiveRun._write",
    "lifecycle_pending.py::_settle_run",
    "llm_noise_profile.py::LLMNoiseProfiler.save",
    "memory_index.py::_write_if_changed",
    "mm_cli.py::config_set",
    "model_gate.py::_atomic_write_json",
    "model_signing.py::_write",  # a load gate reads the manifest and the signatures without a lock
    "online_trainer.py::_write_cursor",
    "proposal_sink.py::write_proposal_status",
    "recall_vector.py::save_local_index",
    "vector_sqlite_generation.py::_write_meta",
    "restore_files.py::write_file",
    "restore_plan.py::_move",  # the file that moves away can have a reader; its target is new
    "schema_version.py::_migrate_v1_to_v2",
    "schema_version.py::_migrate_v2_to_v21",
    "sealed_mark.py::keep",
    "self_update.py::_write_state",
    "served_ledger.py::_write_head",
    "spec_binding.py::SpecBindingManager._persist",
    "undo_journal.py::mark_sealed",
    "usage_meter.py::_write_ledger",
    "vault_target_guard.py::write_note",
    "vector_sent.py::SentIds._change",
    "wal_legacy.py::_rewrite",
    "write_ids.py::stamp",
}

#: Every other replace, with the reason no reader can hold its target open.
PLAIN = {
    "file_share.py::replace_file": "the shared door itself",
    "file_share.py::atomic_write": "the shared writer: it replaces through replace_file, and each caller is listed here itself",
    "hash_chain_v2.py::convert_from_v1": "the target is the new database of a one-time migration",
    "mm_cli.py::_cmd_install_model": "the Modelfile is new; the model runner reads it after the install",
    "model_pin.py::download": "the model file is new or another file; the model runner reads it after the install",
    "spec_binding.py::record_arming": "the arming record is only stat'ed (armed_on_record), never opened",
    "undo_journal.py::reopen": "the target is a new journal",
    "undo_journal.py::seal": "the target is new in the snapshot folder of the apply",
}


#: The two calls that replace through the shared door and so wait for a reader: ``atomic_write`` ends in ``replace_file``.
WAITING = ("replace_file", "atomic_write")


def test_every_replace_is_listed_on_one_side_of_the_rule() -> None:
    prefix = "src/mind_mem/"
    found = [key[len(prefix) :].rsplit("::", 1) for key in raw_scan(ROOT)]
    waiting = {site for site, call in found if call in WAITING}
    plain = {site for site, call in found if call == "os.replace"}
    assert not SHARED & set(PLAIN)
    assert SHARED <= waiting, f"a file that is read without a lock is replaced without waiting: {sorted(SHARED - waiting)}"
    assert waiting | plain == SHARED | set(PLAIN), sorted((waiting | plain) ^ (SHARED | set(PLAIN)))


def test_read_text_closes_the_file(tmp_path) -> None:
    path = _put(str(tmp_path / "f"), "é")
    assert read_text(path) == "é"
    os.replace(path, path + ".moved")
