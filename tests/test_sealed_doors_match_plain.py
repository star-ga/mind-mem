# Copyright 2026 STARGA, Inc.
"""Each entry of the package gives one answer on a sealed workspace and on its plain twin.

The entries are those of the encrypted-start sweep: each MCP tool and resource, each HTTP, REST and gRPC route, each
console script, module and subcommand. Both copies hold an index that was built before the seal. Two differences are
allowed, and nothing else:

* a search on the sealed copy says, in the fixed sentences, that the scan leg served it (:data:`FIXED`);
* an entry of :data:`INDEX_ROWS` counts or ships the rows of a file that holds no text of a sealed one.

With no key on the ``markdown`` backend each entry refuses with ``passphrase_missing``, or it reads no text of a sealed
file and gives the answer of the twin: none answers "nothing found" for a file that it could not open.

``SEALED_DOOR_TABLE=<path>`` writes the table: entry, exit or status on both copies, equal or why not.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from _f6_sites import build
from _f6_sweep import copy
from test_encrypted_start_entry_sweep import _SKIP, ENTRIES, run

_INDEX = "it counts the rows of recall.db, which holds none of a sealed file"
_BUNDLE = "it ships the rows of recall.db, which holds none of a sealed file"
_CATEGORY = "the category files are plain, so they hold no block of a sealed file"
#: Entry -> why its answer on a sealed workspace is another one. A row goes when its entry gives the answer of the twin.
INDEX_ROWS: dict[str, str] = {
    "mcp:anchor_root": "it hashes the rows of recall.db, which holds none of a sealed file, and refuses with none",
    "mcp:build_core": _BUNDLE,
    "mcp:reindex": _CATEGORY,
    "script:mind-mem-breadth-scan": _INDEX,
    "module:mind_mem.maturity_breadth_scan": _INDEX,
    "module:mind_mem.category_distiller": _CATEGORY,
    "sub:mm doctor": _INDEX,
    "sub:sqlite_index build": _INDEX,
    "sub:sqlite_index build --full": _INDEX,
    "sub:sqlite_index status": _INDEX,
    "sub:backup_restore backup": "it prints the size of the archive, and sealed bytes do not compress",
}
#: The sentences of a search that the scan leg served because files are sealed (see ``sealed_index``).
FIXED = (
    r"(\d+ s|S)ealed corpus files are not in the index\. The scan leg served this query through the decrypt path of the store\.",
    r"The \w[\w -]* leg does not cover (\d+|the) sealed corpus files\.",
    r"degraded: index_empty",
    r"Recall degraded to BM25-only: the bm25 leg was not used \(reason: index_empty\)\. Results are BM25-only.*",
)
#: The marks of the same thing outside the sentences: the leg that did not serve, and why.
_MARKS = ({"leg": "bm25", "reason": "index_empty"}, "bm25")
CALLED = [entry for entry in ENTRIES if entry not in _SKIP]


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    return build(str(tmp_path_factory.mktemp("sealed-doors")), "backend")


def _fixed_said(value: Any, said: list[str]) -> Any:
    """*value* with the warnings and marks of a degraded search taken out; each goes to *said*."""
    if isinstance(value, list):
        return [_fixed_said(item, said) for item in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        if key == "warnings" and isinstance(item, list):
            said.extend(str(text) for text in item)
        elif key == "degraded" or key == "legs_degraded":
            marks = [item] if isinstance(item, dict) else item or []
            assert all(mark in _MARKS for mark in marks), item
            said.extend("degraded: index_empty" for _mark in marks)
        else:
            out[key] = _fixed_said(item, said)
    return out


def _same_text(text: str, root: str) -> str:
    """*text* with what differs between two runs of one entry replaced: the folder, times, digests, new ids and tokens."""
    text = text.replace(json.dumps(root)[1:-1], "<ROOT>").replace(root, "<ROOT>")
    text = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\b[0-9a-f]{12,}\b", "<HEX>", text)
    text = re.sub(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d+)?(\+00:00|Z)?|\d{8}[-T]\d{6}\w*", "<TIME>", text)
    text = re.sub(r"(MSG-<TIME>-)[0-9a-f]{8}", r"\1<HEX>", text)
    text = re.sub(r"(?<=\")[\w-]{32}(?=\")|(?<=TOKENS=)[\w-]{32}(?![\w-])", "<TOKEN>", text)
    text = re.sub(r"\b1[789]\d{8}\b", "<TIME>", text)  # a clock in seconds: a server time, the deadline of a token
    return re.sub(r"\b\d+\.\d+(e-?\d+)?\b|\d+ms\b", "<NUMBER>", text)


def _no_key(ws: str, patch: pytest.MonkeyPatch) -> None:
    """The ``markdown`` backend and no passphrase: no store of the workspace opens a sealed file."""
    from _sealed_twin import without_key

    without_key(Path(ws), patch)


def _answer(entry: str, template: dict[str, str], state: str, tmp_path: Path, *, key: bool = True) -> tuple[str, list[str]]:
    """The comparable answer of *entry* on one copy, and what it said about a degraded search."""
    folder = tmp_path / state
    folder.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        ws = copy(template, state, folder, patch, None)
        if not key:
            _no_key(ws, patch)
        patch.chdir(ws)
        text, _seen = run(entry, ws, template["staged"], folder)
    said: list[str] = []
    if ENTRIES[entry][0] in ("script", "module"):
        got = json.loads(text)
        lines = [line for part in (got["out"], got["err"]) for line in (part.splitlines()[1:] if len(part) >= 3000 else part.splitlines())]
        text = f"exit {got['rc']}\n" + "\n".join(line for line in lines if '"level"' not in line)
    else:
        try:
            text = json.dumps(_fixed_said(json.loads(text), said), indent=1)
        except ValueError:
            pass  # the entry answers with plain text
    return _same_text(text, str(folder)), said


def _record(entry: str, word: str) -> None:
    if path := os.environ.get("SEALED_DOOR_TABLE"):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"{entry}\t{word}\n")


@pytest.mark.parametrize("entry", CALLED)
def test_the_entry_answers_as_on_the_plain_twin(template: dict[str, str], tmp_path: Path, entry: str) -> None:
    plain, plain_said = _answer(entry, template, "unsealed", tmp_path)
    sealed, said = _answer(entry, template, "sealed", tmp_path)
    assert "codec can't decode" not in sealed and "UnicodeDecodeError" not in sealed
    if entry in INDEX_ROWS:
        assert sealed != plain, f"{entry} gives the answer of the twin now: take its row out"
        _record(entry, INDEX_ROWS[entry])
        return
    assert sealed == plain
    new = [text for text in said if text not in plain_said]
    assert [text for text in new if not any(re.fullmatch(fixed, text, re.S) for fixed in FIXED)] == []
    _record(entry, "equal, with the fixed warning" if new else "equal")


#: Entry -> how it refuses with no key when its answer is not the refusal of its own door.
REFUSES_INSIDE: dict[str, tuple[str, str]] = {
    "module:mind_mem.cron_runner": ("intel_scan: failed", "each job is a process of its own: the job refuses and the report names it"),
    "sub:mm record-integrity": ("the store could not be read (StoreRefused", "its exit 2 says that nothing was compared, and why"),
}


@pytest.mark.parametrize("entry", CALLED)
def test_with_no_key_the_entry_refuses_or_reads_no_sealed_text(template: dict[str, str], tmp_path: Path, entry: str) -> None:
    sealed, _said = _answer(entry, template, "sealed", tmp_path, key=False)
    if "passphrase_missing" in sealed:
        return
    assert "StoreRefused" not in sealed or entry in REFUSES_INSIDE, sealed[:400]
    if entry in REFUSES_INSIDE:
        assert REFUSES_INSIDE[entry][0] in sealed
        return
    plain, _said = _answer(entry, template, "unsealed", tmp_path, key=False)
    assert sealed == plain or entry in INDEX_ROWS


@pytest.mark.parametrize("end", ["a", "-", "_"])
def test_a_new_token_is_replaced_whatever_its_last_character_is(end: str) -> None:
    token = "x" * 31 + end
    text = f'export MIND_MEM_TOKENS={token}\n"new_token": "{token}"'
    assert _same_text(text, "/no/folder") == 'export MIND_MEM_TOKENS=<TOKEN>\n"new_token": "<TOKEN>"'


def test_the_rows_name_entries_that_run() -> None:
    assert set(INDEX_ROWS) | set(REFUSES_INSIDE) <= set(CALLED)
