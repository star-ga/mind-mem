# Copyright 2026 STARGA, Inc.
"""A folder that a forced restore moved aside is named: by ``mm doctor``, and by each erase that can have left a copy there.

The folder holds files and keys that no door reads, so an erased block can still be in it. Nothing deletes it.
"""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest
from _erase_doors import CLEAR, DOORS, SRC, TSK, blk, make, refuse_write, write

from mind_mem import http_transport, mm_cli
from mind_mem.aside import ASIDE_DIR, aside_copies, aside_report

FOLDER = f"{ASIDE_DIR}/restore-20260102-030405"
LATER = f"{ASIDE_DIR}/restore-20260203-040506"


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    return make(tmp_path, monkeypatch)


def _aside(ws: str, folder: str = FOLDER) -> dict[str, bytes]:
    """A moved folder with one corpus file and one key file."""
    write(ws, f"{folder}/decisions/DECISIONS.md", blk(SRC))
    write(ws, f"{folder}/.mind-mem-keys/salt", "s" * 32)
    return _tree(ws)


def _tree(ws: str) -> dict[str, bytes]:
    return {str(p.relative_to(ws)): p.read_bytes() for p in Path(ws, ASIDE_DIR).rglob("*") if p.is_file()}


def _doctor(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    capsys.readouterr()
    mm_cli._cmd_doctor(Namespace(rebuild_cache=False, migrate_recall_log=False))
    return dict(json.loads(capsys.readouterr().out))


def test_the_doctor_names_each_folder_with_its_date_and_its_size(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    _aside(ws, LATER)
    held = _aside(ws)
    size = sum(len(data) for name, data in held.items() if Path(ASIDE_DIR, Path(FOLDER).name) in Path(name).parents)
    report = _doctor(capsys)["moved_aside"]
    assert report["folders"] == [
        {"folder": FOLDER, "date": "2026-01-02T03:04:05Z", "files": 2, "bytes": size},
        {"folder": LATER, "date": "2026-02-03T04:05:06Z", "files": 2, "bytes": size},
    ]
    assert "delete it when you no longer need it" in report["note"]
    assert _tree(ws) == held, "the doctor changed a folder"


def test_with_no_folder_the_doctor_and_an_erase_say_nothing(ws: str, capsys: pytest.CaptureFixture[str]) -> None:
    Path(ws, ASIDE_DIR, "restore-20260102-030405").mkdir(parents=True)  # an empty folder holds no copy
    assert "moved_aside" not in _doctor(capsys)
    _code, body = DOORS["rest"](ws)
    assert "copy_may_be_in" not in body and body["ok"] is True


def test_a_folder_with_another_name_has_the_date_of_its_last_change(ws: str) -> None:
    write(ws, f"{ASIDE_DIR}/kept-by-hand/note.md", "x")
    (row,) = aside_report(ws)["moved_aside"]["folders"]
    assert row["folder"] == f"{ASIDE_DIR}/kept-by-hand" and row["date"].endswith("Z") and row["date"] > "2026"


@pytest.mark.parametrize("door", DOORS)
def test_an_erase_says_that_a_copy_can_be_in_the_folder_and_keeps_it(ws: str, door: str) -> None:
    held = _aside(ws)
    code, body = DOORS[door](ws)
    assert code == 200 and body["copy_may_be_in"] == [FOLDER], body
    assert _tree(ws) == held, "the erase changed the folder"


@pytest.mark.parametrize("door", DOORS)
def test_a_partial_erase_says_it_too(ws: str, door: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _aside(ws)
    refuse_write(monkeypatch, ws, TSK)  # the first derived block is withheld, the second is not
    _code, body = DOORS[door](ws)
    assert "erase_incomplete" in body and body["copy_may_be_in"] == [FOLDER], body


@pytest.mark.parametrize("door", DOORS)
def test_a_delete_that_erased_nothing_does_not_say_it(ws: str, door: str) -> None:
    _aside(ws)
    code, body = DOORS[door](ws, "D-20300101-009")
    assert code in (0, 404) and "copy_may_be_in" not in body, body


def test_a_clear_says_it(ws: str) -> None:
    held = _aside(ws)
    code, body = http_transport._handle_clear(ws, dict(CLEAR), actor="alice")
    assert code == 200 and body["deleted"] == 3 and body["copy_may_be_in"] == [FOLDER], body
    assert _tree(ws) == held, "the clear changed the folder"


def test_a_folder_that_cannot_be_listed_is_still_named(ws: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _aside(ws)
    real = __import__("os").listdir

    def refused(path: Any = ".") -> list[str]:
        if str(path).endswith(ASIDE_DIR):
            raise PermissionError(13, "refused")
        return list(real(path))

    monkeypatch.setattr("mind_mem.aside.os.listdir", refused)
    assert aside_copies(ws) == {"copy_may_be_in": [ASIDE_DIR]}
