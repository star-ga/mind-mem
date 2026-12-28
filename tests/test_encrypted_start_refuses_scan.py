# Copyright 2026 STARGA, Inc.
"""``mind-mem-scan`` is one more command-line door of a failed encrypted start.

For each cause (a passphrase under 8 characters, a damaged salt file, a key
directory that cannot be created, the ``encrypted`` backend with no passphrase)
and both ways to select the encrypted store (the backend, the passphrase alone),
the scan exits non-zero with a message that names the cause and the workspace,
opens no corpus file, and writes nothing: no report, no derived file under
``maintenance/derived/``, no ``memory/intel-state.json``, no file anywhere in the
workspace. The control: with the good passphrase the same scan opens the corpus.
"""

from __future__ import annotations

import json
import os
import shutil

import _header_reads
import pytest
from _f6_sites import build
from _f6_sweep import call_child
from test_encrypted_start_refuses_doors import CASES, CAUSES, GOOD


@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    built: dict[str, dict[str, str]] = {}

    def get(mode: str) -> dict[str, str]:
        if mode not in built:
            built[mode] = build(str(tmp_path_factory.mktemp(f"f6scan-{mode}")), mode)
        return built[mode]

    return get


def _tree(ws: str) -> dict[str, tuple[bytes, int]]:
    """Every file of the workspace with its bytes and mtime, the key folder too."""
    out = {}
    for root, _dirs, names in os.walk(ws):
        for name in names:
            path = os.path.join(root, name)
            if os.path.isfile(path):
                with open(path, "rb") as fh:
                    out[os.path.relpath(path, ws)] = (fh.read(), os.stat(path).st_mtime_ns)
    return out


def _scan(ws: str, tmp_path) -> tuple[int, list[str], str]:
    answer, pins = call_child("script", "mind_mem.intel_scan:main", [ws], ws, tmp_path)
    got = json.loads(answer)
    return got["rc"], [path for path, _frame in pins["opens"]], got["err"]


@pytest.mark.parametrize("case", CASES)
def test_the_scan_refuses_each_cause_and_writes_nothing(pairs, tmp_path, monkeypatch, case) -> None:
    mode, cause = case.split(":")
    ws = str(tmp_path / "ws")
    shutil.copytree(pairs(mode)["ws"], ws, symlinks=True)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    named = _header_reads.begin(cause, ws, CAUSES[cause](ws, monkeypatch))
    before = _tree(ws)
    rc, opens, err = _scan(ws, tmp_path)
    assert rc != 0
    assert named in err and ws in err and "ERROR:" in err
    assert GOOD not in err
    assert opens == []
    assert _tree(ws) == before, "the refused scan wrote a file"
    assert not os.path.exists(os.path.join(ws, "maintenance", "derived", "IMPACT.md"))


def test_control_with_the_good_passphrase_the_scan_starts_the_store_and_reads_the_corpus(pairs, tmp_path, monkeypatch) -> None:
    """The store starts and the scan opens corpus files, so 0 opens above is the refusal.

    The rest of a scan of a sealed corpus is the sealed-workspace row: today the scan
    stops at a text read of the sealed ``BRIEFINGS.md``. Strict, so that row updates this line.
    """
    ws = str(tmp_path / "ws")
    shutil.copytree(pairs("backend")["ws"], ws, symlinks=True)
    monkeypatch.setenv("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD)
    rc, opens, err = _scan(ws, tmp_path)
    assert opens, err
    assert rc != 0 and "UnicodeDecodeError" in err
