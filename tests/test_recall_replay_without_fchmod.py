"""The replay store writes its files where the system has no ``os.fchmod``, as on Windows below Python 3.13.

Each file is made owner-only by its descriptor where the system can, else by
its path, so a sample row and a report are written on every supported
platform, and an existing file is set to mode 0600 either way.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from mind_mem import recall_replay_store as store


@pytest.mark.parametrize("fchmod", [True, False], ids=["with fchmod", "without fchmod"])
def test_a_row_and_a_report_are_written_owner_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fchmod: bool) -> None:
    ws = str(tmp_path)
    for path in (store.sample_path(ws), store.report_path(ws) + ".tmp"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Path(path).write_bytes(b"")
        os.chmod(path, 0o644)  # a file left wider than owner-only
    if not fchmod:
        monkeypatch.delattr(os, "fchmod", raising=False)
    assert store.append_row(ws, {"query": "quartz relay"}) is True
    store.write_report(ws, {"rows": 1})
    assert store.read_report(ws) == {"rows": 1}
    assert b"quartz relay" in Path(store.sample_path(ws)).read_bytes()
    if os.name == "posix":
        for path in (store.sample_path(ws), store.report_path(ws)):
            assert stat.S_IMODE(os.stat(path).st_mode) == 0o600, path
