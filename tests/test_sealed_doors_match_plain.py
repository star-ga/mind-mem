# Copyright 2026 STARGA, Inc.
"""Each entry of the package gives one answer on a sealed workspace and on its plain twin.

The entries are those of the encrypted-start sweep: each MCP tool and resource, each HTTP, REST and gRPC route, each
console script, module and subcommand. Both copies hold an index that was built before the seal. Two differences are
allowed, and nothing else:

* a search on the sealed copy says, in the fixed sentences, that the scan leg served it (:data:`FIXED`), and where the
  index leg of the twin answers otherwise (its hits with score 0) it gives what the scan leg of the twin gives;
* an entry of :data:`INDEX_ROWS` counts or ships the rows of a file that holds no text of a sealed one.

Two empty answers prove nothing: an entry whose call holds the words of the planted block must find it on the plain twin.

With no key on the ``markdown`` backend each entry refuses with ``passphrase_missing``, or it reads no text of a sealed
file and gives the answer of the twin: none answers "nothing found" for a file that it could not open.

``SEALED_DOOR_TABLE=<path>`` writes the table: entry, exit or status on both copies, equal or why not.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from _f6_entries import GRPC_CALLS, HTTP_ARG, RESOURCE_ARG, REST_BODY
from _f6_sites import build
from _f6_sweep import copy
from test_encrypted_start_entry_sweep import _SKIP, ENTRIES, run

from mind_mem.hit_fields import KEPT

_INDEX = "it counts the rows of recall.db, which holds none of a sealed file"
_BUNDLE = "it ships the rows of recall.db, which holds none of a sealed file"
_CATEGORY = "the category files are plain, so they hold no block of a sealed file"
#: Entry -> why its answer on a sealed workspace is another one. A row goes when its entry gives the answer of the twin.
INDEX_ROWS: dict[str, str] = {
    "mcp:anchor_root": "it hashes the rows of recall.db, which holds none of a sealed file, and refuses with none",
    "mcp:build_core": _BUNDLE,
    "mcp:index_stats": _INDEX,
    "mcp:memory_health": _INDEX,
    "mcp:reindex": _CATEGORY,
    "mcp:verify_merkle": "it proves a row of recall.db, which holds none of a sealed file, and refuses with none",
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
    from test_encrypted_start_refuses_doors import GOOD

    from mind_mem.encryption import EncryptionManager

    built = build(str(tmp_path_factory.mktemp("sealed-doors")), "backend", more={"decisions/DECISIONS.md": FOUND, **LISTED})
    manager = EncryptionManager(built["ws"], GOOD)
    for rel in LISTED:  # outside the corpus folders, so ``encrypt_workspace`` left them plain
        manager.encrypt_file(os.path.join(built["ws"], rel))
    return built


#: The block that every search of the sweep must find, and its id. The words are those of the queries of the entries.
FOUND_ID = "D-20261202-077"
FOUND = f"\n[{FOUND_ID}]\nDate: 2026-12-02\nStatus: active\nStatement: Frost telemetry rollout architecture of the alpha service plan.\n"
#: The registers that some entries read in place of a search, with one block each: a rule and a failure to recall.
LISTED = {
    "guardrails/GUARDRAILS.md": "[GR-20261202-001]\nType: Guardrail\nStatement: Never remove the build folder by hand.\n"
    "Severity: high\nTriggerTools: Bash\nStatus: active\n",
    "frames/DEAD-ENDS.md": "[DE-20261202-001]\nType: DeadEnd\nApproach: Build by hand.\nWhyFailed: It is slow.\nOutcome: refuted\n"
    "TriggerTools: Bash\nStatus: active\n",
}
#: Entry -> the id of the block that its answer on the plain twin must hold, for the entries that read a register.
LISTS = {"mcp:check_guardrails#1": "GR-20261202-001", "sub:mm dead-ends": "DE-20261202-001"}
#: The doors that bind a caller: with no ACL file such a caller reads only ``shared``, and a search finds nothing.
_BOUND = ("mcp", "resource", "rest")
_ROOTS = ["shared", "decisions", "tasks", "entities", "intelligence", "memory", "guardrails", "frames"]


def _grant(ws: str) -> None:
    """Let every bound caller read and write the root corpus of *ws*."""
    grant = {"namespaces": _ROOTS, "write": _ROOTS, "read": _ROOTS}
    Path(ws, "mind-mem-acl.json").write_text(json.dumps({"default_policy": "read", "agents": {"*": grant}}), encoding="utf-8")


#: Entry -> why its answer holds no block though its call holds the words of the planted one.
NO_SEARCH: dict[str, str] = {
    "mcp:intent_classify": "it names the kind of the question and reads no block",
    "mcp:similar_trajectories": "its v4 switch is off in the template, so it refuses",
    "mcp:validate_block": "it checks the text that it is given",
    "sub:mm send": "it writes the words into a message",
}


def _searches(entry: str) -> bool:
    """Whether the call of *entry* holds the words of the planted block: then its answer on the plain twin must hold the block."""
    kind, *spec = ENTRIES[entry]
    said: Any = spec
    if kind == "rest":
        said = REST_BODY.get(spec[0].split(" ", 1)[1], {}) if spec[1] is None else spec[1]
    elif kind in ("http", "resource", "grpc"):
        said = {"http": HTTP_ARG, "resource": RESOURCE_ARG, "grpc": GRPC_CALLS}[kind].get(spec[0], {})
    return "frost telemetry" in repr(said)


def _opened(answer: Any) -> Any:
    """*answer* with the JSON text of an HTTP body opened, so that what stands in the body is compared and not its text."""
    if isinstance(answer, dict) and isinstance(answer.get("body"), str):
        with contextlib.suppress(ValueError):
            return {**answer, "body": json.loads(answer["body"])}
    return answer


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


def _answer(
    entry: str, template: dict[str, str], state: str, tmp_path: Path, *, key: bool = True, grant: bool = True, index: bool = True
) -> tuple[str, list[str]]:
    """The comparable answer of *entry* on one copy, and what it said about a degraded search."""
    folder = tmp_path / state
    folder.mkdir(parents=True)
    with pytest.MonkeyPatch.context() as patch:
        ws = copy(template, state, folder, patch, None)
        if not index:
            shutil.rmtree(Path(ws, ".mind-mem-index"))
        if grant and ENTRIES[entry][0] in _BOUND:
            _grant(ws)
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
            text = json.dumps(_fixed_said(_opened(json.loads(text)), said), indent=1)
        except ValueError:
            pass  # the entry answers with plain text
    return _same_text(text, str(folder)), said


#: The names with an underscore that an answer may hold beside those of a hit: of the envelope, and of a whole block.
_NAMES = {"_schema_version", "_deprecation_notice", "_line", "_dates", "_entities", "_has_negation"}
#: Entry -> the one name more that it writes on purpose.
_OWN_NAMES = {"sub:baseline_snapshot freeze": {"_hash"}}


def _names(value: Any) -> set[str]:
    """Every key with an underscore in *value*, in the JSON text of its strings too."""
    if isinstance(value, dict):
        return {key for key in value if key.startswith("_")}.union(*map(_names, value.values()))
    if isinstance(value, list):
        return set().union(*map(_names, value))
    if isinstance(value, str):
        try:
            inner = json.loads(value)
        except ValueError:
            return set(re.findall(r"[\"'](_[a-z][a-z_]*)[\"']\s*:", value))
        return _names(inner) if isinstance(inner, (dict, list)) else set()
    return set()


def _record(entry: str, word: str) -> None:
    if path := os.environ.get("SEALED_DOOR_TABLE"):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"{entry}\t{word}\n")


@pytest.mark.parametrize("entry", CALLED)
def test_the_entry_answers_as_on_the_plain_twin(template: dict[str, str], tmp_path: Path, entry: str) -> None:
    plain, plain_said = _answer(entry, template, "unsealed", tmp_path)
    assert LISTS.get(entry, "") in plain, "the plain twin lists nothing"
    if _searches(entry):
        assert (FOUND_ID in plain) != (entry in NO_SEARCH), "the plain twin finds nothing" if entry not in NO_SEARCH else "take its row out"
    sealed, said = _answer(entry, template, "sealed", tmp_path)
    assert "codec can't decode" not in sealed and "UnicodeDecodeError" not in sealed
    assert _names(plain) | _names(sealed) <= {*KEPT, *_NAMES, *_OWN_NAMES.get(entry, ())}, "a private name leaves this door"
    if entry in INDEX_ROWS:
        assert sealed != plain, f"{entry} gives the answer of the twin now: take its row out"
        _record(entry, INDEX_ROWS[entry])
        return
    if sealed != plain and _searches(entry):  # the two legs of one plain workspace differ too: then it is the scan leg's answer
        plain, plain_said = _answer(entry, template, "unsealed", tmp_path / "scan-leg", index=False)
    assert sealed == plain
    new = [text for text in said if text not in plain_said]
    assert [text for text in new if not any(re.fullmatch(fixed, text, re.S) for fixed in FIXED)] == []
    _record(entry, "equal, with the fixed warning" if new else "equal")


#: Entry -> how it refuses with no key when its answer is not the refusal of its own door.
REFUSES_INSIDE: dict[str, tuple[str, str]] = {
    "module:mind_mem.cron_runner": ("intel_scan: failed", "each job is a process of its own: the job refuses and the report names it"),
    "sub:mm resume-on-start": (
        "resume brief unavailable (StoreRefused",
        "a start hook must not stop the session: it exits 0 and tells the operator why on stderr",
    ),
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
    assert set(INDEX_ROWS) | set(REFUSES_INSIDE) | set(NO_SEARCH) | set(LISTS) <= set(CALLED)
    assert all(_searches(entry) for entry in NO_SEARCH)


@pytest.mark.parametrize("entry", ["mcp:recall", "rest:POST /v1/recall"])
def test_a_caller_with_no_grant_gets_one_answer_on_both_twins(template: dict[str, str], tmp_path: Path, entry: str) -> None:
    if entry not in CALLED:
        pytest.skip("the REST routes need the api extra")
    plain, _said = _answer(entry, template, "unsealed", tmp_path, grant=False)
    sealed, said = _answer(entry, template, "sealed", tmp_path, grant=False)
    assert sealed == plain and FOUND_ID not in plain
    assert [text for text in said if re.search("withheld|denied|namespace|not allowed|may not", text, re.I)] == []
