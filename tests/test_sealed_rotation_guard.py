"""A passphrase rotation refuses a sealed file or line that it was not given,
stops on a damaged line, seals a line appended in its window under the new
key, keeps the envelope-mode refusal, and makes no record where none exists."""

from __future__ import annotations

import ast
import base64
import inspect
import json
import threading
import time
from pathlib import Path

import pytest
from _rotation_helpers import NEW_PASSPHRASE, data_tree, open_all, open_record, rotate
from _sealed_graph_helpers import graph_workspace
from _sealed_purge_helpers import SEALED_REL
from _sealed_workspace import PASSPHRASE

from mind_mem import sealed_graph_rows
from mind_mem.block_store_encrypted import encrypt_workspace
from mind_mem.encryption import EncryptionManager
from mind_mem.sealed_graph_rows import RECORD_REL, read_records

SRC = Path(__file__).resolve().parents[1] / "src" / "mind_mem"
_EXTRA = {"entities": [{"canonical": "windowline", "id": "windowline"}]}


@pytest.fixture(autouse=True)
def _passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)


def _sealed_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[str]]:
    ws = graph_workspace(tmp_path, monkeypatch)
    encrypt_workspace(str(ws))
    return ws, sorted(str((ws / rel).resolve()) for rel in (SEALED_REL, "decisions/DECISIONS.md"))


def _append_line(ws: Path, em: EncryptionManager) -> None:
    """Append one sealed line, through the writer of this release, whatever its arguments."""
    moved = {table: [(1, row) for row in rows] for table, rows in _EXTRA.items()}
    if len(inspect.signature(sealed_graph_rows._append).parameters) == 5:
        sealed_graph_rows._append(str(ws), RECORD_REL, "notes/window.md", moved, em)
    else:
        sealed_graph_rows._append(str(ws), "notes/window.md", moved, em)


def test_a_sealed_line_in_a_file_it_was_not_given_is_refused_with_nothing_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    planted = ws / "memory" / "copied_rows.jsonl"
    planted.write_bytes((ws / RECORD_REL).read_bytes())
    snapshot = data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus)
    assert proc.returncode == 3 and "memory/copied_rows.jsonl" in proc.stdout, proc.stdout + proc.stderr
    assert data_tree(ws) == snapshot
    planted.unlink()
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus).returncode == 0


def test_a_sealed_file_the_caller_left_out_is_refused_with_nothing_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    snapshot = data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus[:1])
    assert proc.returncode == 3 and Path(corpus[1]).relative_to(ws.resolve()).as_posix() in proc.stdout, proc.stdout + proc.stderr
    assert data_tree(ws) == snapshot


def test_a_one_byte_change_stops_the_rotation_naming_the_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    record = ws / RECORD_REL
    line = json.loads(record.read_bytes().splitlines()[0])
    sealed = bytearray(base64.b64decode(line["rows"]))
    sealed[40] ^= 0x01
    rows = base64.b64encode(bytes(sealed)).decode("ascii")
    record.write_bytes(record.read_bytes().replace(line["rows"].encode("ascii"), rows.encode("ascii")))
    snapshot = data_tree(ws)
    proc = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus)
    assert proc.returncode == 3 and "line 1 of memory/graph_sealed_rows.jsonl" in proc.stdout, proc.stdout + proc.stderr
    assert data_tree(ws) == snapshot


def test_a_line_appended_in_the_window_is_sealed_under_the_new_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    em = EncryptionManager(str(ws), PASSPHRASE)
    real_replace, started = os.replace, []

    def replace(src, dst):  # noqa: ANN001, ANN202
        real_replace(src, dst)
        if str(src).endswith(".rotate.tmp") and not started:
            started.append(threading.Thread(target=_append_line, args=(ws, em)))
            started[0].start()
            started[0].join(0.3)

    monkeypatch.setattr(os, "replace", replace)
    assert em.rotate_key(NEW_PASSPHRASE, corpus) == 2
    started[0].join(15)
    monkeypatch.setattr(os, "replace", real_replace)
    records = read_records(str(ws), NEW_PASSPHRASE)
    assert [r["file"] for r in records] == [SEALED_REL, "notes/window.md"]
    assert records[1]["rows"] == _EXTRA


def test_a_line_an_old_manager_appends_after_a_stop_is_under_the_new_key_after_the_second_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    assert rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus, point="swap", after=1).returncode == 17
    _append_line(ws, EncryptionManager(str(ws), PASSPHRASE))
    done = rotate(ws, PASSPHRASE, NEW_PASSPHRASE, corpus)
    assert done.returncode == 0, done.stdout + done.stderr
    opened = open_record(ws, NEW_PASSPHRASE, RECORD_REL)
    assert len(opened) == 2 and None not in opened
    assert json.loads(opened[1]) == _EXTRA


def _writer_calls(tree: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == "_append"]


def _unnamed_table_writes(source: str) -> list[int]:
    """Lines of each call of the sealed-line writer whose file is not a name of the table."""
    tree = ast.parse(source)
    table = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SEALED_LINE_FILES")
    names = {e.id for e in table.elts if isinstance(e, ast.Name)}  # type: ignore[attr-defined]
    return [c.lineno for c in _writer_calls(tree) if len(c.args) < 2 or not (isinstance(c.args[1], ast.Name) and c.args[1].id in names)]


def test_each_write_of_a_sealed_line_names_a_file_of_the_table() -> None:
    source = (SRC / "sealed_graph_rows.py").read_text(encoding="utf-8")
    assert _writer_calls(ast.parse(source))
    assert _unnamed_table_writes(source) == []
    others = [
        p.name
        for p in SRC.rglob("*.py")
        if p.name != "sealed_graph_rows.py" and "sealed_graph_rows import _append" in p.read_text(encoding="utf-8")
    ]
    assert others == []


def test_the_pin_sees_a_planted_write_to_a_file_outside_the_table() -> None:
    source = (SRC / "sealed_graph_rows.py").read_text(encoding="utf-8")
    planted = source + '\n\ndef _planted(ws, moved, em):\n    _append(ws, "memory/other.jsonl", "x.md", moved, em)\n'
    assert len(_unnamed_table_writes(planted)) == 1


def test_envelope_mode_still_refuses_and_the_record_is_byte_equal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, corpus = _sealed_corpus(tmp_path, monkeypatch)
    record = (ws / RECORD_REL).read_bytes()
    cfg = tmp_path / "kms.json"
    cfg.write_text(json.dumps({"v4": {"tenant_kms": {"enabled": True}}}), encoding="utf-8")
    monkeypatch.setenv("MIND_MEM_CONFIG", str(cfg))
    monkeypatch.setenv("MIND_MEM_KMS_MASTER_KEY_B64", base64.urlsafe_b64encode(bytes(range(32))).decode("ascii"))
    with pytest.raises(RuntimeError, match="rotate_tenant_dek"):
        EncryptionManager(str(ws), PASSPHRASE).rotate_key(NEW_PASSPHRASE, corpus)
    assert (ws / RECORD_REL).read_bytes() == record


def test_a_workspace_with_no_record_gets_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = graph_workspace(tmp_path, monkeypatch, with_graph=False)
    encrypt_workspace(str(ws))
    corpus = [str(p.resolve()) for p in sorted(ws.rglob("*.md")) if p.read_bytes()[:6] == b"MMENC1"]
    assert corpus and not (ws / RECORD_REL).exists()
    plain = open_all(ws, PASSPHRASE, corpus)
    start = time.perf_counter()
    assert EncryptionManager(str(ws), PASSPHRASE).rotate_key(NEW_PASSPHRASE, corpus) == len(corpus)
    print(f"rotation of {len(corpus)} files: {time.perf_counter() - start:.2f}s")
    assert not (ws / RECORD_REL).exists() and not (ws / "memory" / "graph_sealed_rows.jsonl.lock").exists()
    assert open_all(ws, NEW_PASSPHRASE, corpus) == plain


def test_only_the_rotation_walks_the_tree_for_sealed_data() -> None:
    users = sorted(p.name for p in SRC.rglob("*.py") if "_unlisted_sealed_files" in p.read_text(encoding="utf-8"))
    assert users == ["key_rotation.py"]
    source = (SRC / "key_rotation.py").read_text(encoding="utf-8")
    callers = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and "_unlisted_sealed_files(" in ast.unparse(n)]
    assert [f.name for f in callers if f.name != "_unlisted_sealed_files"] == ["rotate"]
