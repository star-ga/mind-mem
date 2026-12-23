"""The sealed graph record is opened through the share rules of the corpus.

The rotation replaces the record. Where an open is refused while a replace
holds the file, each open of the record waits it out like a corpus read, so an
append or a read that meets a replace still ends with the record as written.
"""

from __future__ import annotations

import builtins
from pathlib import Path

import pytest
from _sealed_graph_helpers import graph_workspace
from _sealed_workspace import PASSPHRASE

from mind_mem import file_share
from mind_mem.encryption import EncryptionManager
from mind_mem.sealed_graph_rows import RECORD_REL, _append, read_records


@pytest.mark.parametrize("mode", ["ab", "rb", "r"])
def test_an_open_refused_once_while_a_replace_holds_the_record_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", PASSPHRASE)
    ws = graph_workspace(tmp_path, monkeypatch)
    em = EncryptionManager(str(ws), PASSPHRASE)
    _append(str(ws), RECORD_REL, "decisions/FIRST.md", {"edges": [(1, {"subject": "a"})]}, em)  # the record is there
    record = str(ws / RECORD_REL)
    real, refused = builtins.open, []

    def refuse_once(file, m="r", *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if str(file) == record and m == mode and not refused:
            refused.append(m)
            raise PermissionError(13, "the file is being replaced", str(file))
        return real(file, m, *args, **kwargs)

    monkeypatch.setattr(file_share, "MAY_BE_REFUSED", True)
    monkeypatch.setattr(builtins, "open", refuse_once)
    _append(str(ws), RECORD_REL, "decisions/SECOND.md", {"edges": [(2, {"subject": "b"})]}, em)
    files = [line["file"] for line in read_records(str(ws), PASSPHRASE)]
    assert refused == [mode] and files[-2:] == ["decisions/FIRST.md", "decisions/SECOND.md"]
