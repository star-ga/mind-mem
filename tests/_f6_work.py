# Copyright 2026 STARGA, Inc.
"""The workspaces and the callers of the key-count rows that are measured on a call that does its work.

The sealed workspace of ``tests/_f6_sites.py`` cannot give these rows: with its
files sealed, a recall finds nothing, an apply finds no proposal and a proposal
raises. Here a workspace is in the state that the documented setup leaves: the
``encrypted`` backend, the passphrase set, and the corpus files as the store
writes them. ``plain`` holds two decisions and one staged proposal. ``full``
adds the features, records and side stores that a row needs, with one applied
proposal. ``sweep`` is the unsealed twin of ``tests/_f6_sites.py``. Each has a
built index, except where the name ends in ``no index``.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple
from unittest.mock import patch

import _f6_sites
import pytest
from _f6_entries import GRPC_CALLS, HTTP_ARG, RESOURCE_ARG, mcp_resources, mcp_tools
from _f6_sweep import call_child, call_grpc, call_http, call_rest, pinned
from test_apply_rollback_rows import _apply, _propose_mode, _seed, _stage
from test_encrypted_start_refuses_doors import ADMIN, GOOD, _as_admin, _clear_window

from mind_mem.backup_restore import backup_workspace
from mind_mem.baseline_snapshot import freeze_baseline
from mind_mem.causal_graph import CausalGraph
from mind_mem.init_workspace import init
from mind_mem.spec_binding import SpecBindingManager

FIRST, SECOND = "D-20261201-001", "D-20261201-002"
QUERY = "alpha service plan"
REASON = "a sufficiently long written reason"
_FLAGS = ("lint", "entity_observations", "trajectory", "core_export", "compliance_export", "block_kinds", "redaction", "maintenance_layout")
_FLAGS += ("federation", "bootstrap_corpus", "ingest_serve")
_EVERY_NAMESPACE = {"namespaces": ["*"], "read": ["*"], "write": ["*"]}
_FILES = {
    "guardrails/GUARDRAILS.md": "[GR-20260827-001]\nType: Guardrail\nStatement: ask first\nTriggerTools: Bash\nStatus: active\n",
    "frames/FRAMES.md": "[TF-20260829-001]\nType: TaskFrame\nGoal: ship it\nStatus: active\nSteps:\n- doing: x\nApproachTools: Bash\n",
    "frames/DEAD-ENDS.md": (
        "[DE-20260826-001]\nType: DeadEnd\nApproach: a slow way\nWhyFailed: too slow\nTriggerTools: Bash\nStatus: active\n"
    ),
    "mind/recall.mind": "[recall]\nk1 = 1.2\n",
    "model/weights.txt": "one weight\n",
    "model.mic": "mic@2\nT0 f32 4\n\na X T0\nO 0\n",
    "labelled.jsonl": json.dumps({"query": QUERY, "present": True, "expected": [FIRST]}) + "\n",
    "vault/notes/a.md": "---\nid: N-1\ntype: note\n---\na body\n",
    "signed/weights.txt": "one weight\n",
    "drops/note.txt": "a dropped note\n",
    "memory/ingest-wal.jsonl": json.dumps({"text": "an event of the last run", "source": "test"}) + "\n",
}

_RECORDS = {
    "tasks/TASKS.md": "[T-20261201-001]\nDate: 2026-12-01\nTitle: check the alpha service\nStatus: active\nTags: architecture\n",
    "entities/people.md": "[PER-ALICE]\nType: Person\nName: Alice\nStatus: active\nStatement: Alice owns alpha.\n",
    "intelligence/SIGNALS.md": "[SIG-20200101-001]\nDate: 2020-01-01\nStatus: resolved\nExcerpt: old\n",
    "intelligence/CONTRADICTIONS.md": "[C-20261201-001]\nDate: 2026-12-01\nStatus: active\nStatement: two plans\n",
    "shared/intelligence/LEDGER.md": "[FACT-20261201-001]\nType: Fact\nDate: 2026-12-01\nStatus: active\nStatement: a fact\n",
}


class Row(NamedTuple):
    """One measured call: its derivations, the words of an answer that did the work, and what the call needs."""

    count: int
    done: str | tuple[str, ...]
    args: Any = None  #: the keyword arguments, body, tail or argv; None is the argument set of the sweep
    on: str = "plain"
    who: str = "local"  #: ``local``: a stdio call with no token. ``reviewer``: a token (an approval needs a named approver).


def _files(ws: str, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = os.path.join(ws, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)


def _configure(ws: str) -> None:
    path = os.path.join(ws, "mind-mem.json")
    with open(path, encoding="utf-8") as fh:
        config = json.load(fh)
    config.setdefault("v4", {}).update({flag: {"enabled": True} for flag in _FLAGS})
    config["daemon"] = {"enabled": True, "dream_cycle": {"auto_interval_seconds": 60, "dry_run": True}}
    config["closed_slots"] = {"version": 1, "namespaces": {"profile": {"version": 1, "slots": ["status"]}}}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config, fh)
    SpecBindingManager(path).rebind(path)


def _tool(name: str, **kwargs: Any) -> dict[str, Any]:
    answer = json.loads(str(mcp_tools()[name](**kwargs)))
    assert "error" not in answer, (name, answer)
    return answer


def _furnish(ws: str) -> dict[str, str]:
    """Records in each side store, and one applied proposal; the ids that a row names."""
    _files(ws, _FILES)
    _configure(ws)
    applied, new = _stage(ws, FIRST, "alpha")
    ok, message = _apply(ws, applied)
    assert ok, message
    _clear_window(ws)
    os.utime(os.path.join(ws, "drops", "note.txt"), (0, 0))  # a drop is taken when it is no longer written to
    ids = {"$TS": os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].strip())), "$NEW": new}
    for rel, text in _RECORDS.items():  # after the apply: its integrity check reads each record
        os.makedirs(os.path.dirname(os.path.join(ws, *rel.split("/"))), exist_ok=True)
        with open(os.path.join(ws, *rel.split("/")), "a", encoding="utf-8") as fh:
            fh.write("\n" + text)
    with as_local(ws):
        _tool("graph_add_edge", subject="winner", predicate="supports", object="anchor", source_block_id=SECOND)
        _tool("graph_add_edge", subject="loser", predicate="depends_on", object="anchor", source_block_id=SECOND)
        ids["$EDGE"] = _tool("propose_edge", subject="winner", predicate="supports", object="b", source_block_id=SECOND)["proposal_id"]
        ids["$MERGE"] = _tool("propose_entity_merge", winner_id="winner", loser_id="loser", rationale=REASON)["proposal_id"]
        _tool("graph_add_edge", subject="old", predicate="depends_on", object="anchor", source_block_id=SECOND)
        ids["$MERGED"] = _tool("propose_entity_merge", winner_id="anchor", loser_id="old", rationale=REASON)["proposal_id"]
        _tool("add_block_edge", src=SECOND, dst=ids["$NEW"], kind="cites")
        _tool("compiled_truth_add_evidence", entity_id="alice", observation="alice owns alpha")
        _tool("entity_add_observation", entity="alice", fact="owns alpha")
        _tool("reindex")
        _tool("recall", query=QUERY)
        _tool("build_core", namespace="shared", version="1")
        _tool("anchor_root")
        _tool("report_outcome", block_ids=[SECOND], outcome="success", task_id="t-1")
        _tool("calibration_feedback", query_id="q-1", block_ids_useful=[SECOND])
        _tool("sign_model_tool", path=os.path.join(ws, "signed"), generate_key_prefix=os.path.join(ws, "key"))
        _tool("observe_signal", session_id="s", previous_query="alpha plan", new_query="alpha plan nine")
    with _as_admin(ws):
        _tool("approve_entity_merge", proposal_id=ids["$MERGED"])
    CausalGraph(ws).add_edge(SECOND, FIRST, "depends_on")
    freeze_baseline(ws)
    freeze_baseline(ws)
    backup_workspace(ws, os.path.join(ws, "backup.tar.gz"))
    return ids


def build(root: str, kind: str) -> dict[str, str]:
    """The workspace *kind* under *root*, and the ids of its records."""
    from mind_mem.sqlite_index import build_index, merkle_leaves

    index = not kind.endswith("no index")
    kind = kind.removesuffix(" stale")  # a copy whose index is left stale: the same workspace (see :func:`run_row`)
    if kind.startswith("sweep"):  # the unsealed twin of the sweep: a namespace folder, an entity and a signal more than ``plain``
        made = _f6_sites.build(root, "backend", index_first=index)
        return {"ws": made["plain"], "$STAGED": made["staged"]}
    ws = os.path.join(root, "ws")
    os.makedirs(ws)
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(io.StringIO()):
        for name, value in (("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD), ("MIND_MEM_SCOPE", "admin"), ("MIND_MEM_WORKSPACE", ws)):
            mp.setenv(name, value)
        init(ws, backend="encrypted")
        _propose_mode(ws)
        _seed(ws, [(FIRST, "The alpha service uses plan 1."), (SECOND, "The bravo service uses plan 2.")])
        ids = _furnish(ws) if kind == "full" else {}
        ids["$STAGED"], _new = _stage(ws, SECOND, "bravo")
        if index:
            build_index(ws, incremental=False)
            ids["$LEAF"] = dict(merkle_leaves(ws))[FIRST]
    return {"ws": ws, **ids}


@contextlib.contextmanager
def as_local(ws: str) -> Iterator[None]:
    """A stdio call: no token, so the namespace ACL does not restrict the caller."""
    import mind_mem.mcp.infra.rate_limit as rate_limit
    from mind_mem.mcp.infra.workspace import use_workspace

    with rate_limit._rate_limiters_lock:
        rate_limit._rate_limiters.clear()
    with patch("mind_mem.mcp.infra.acl.get_access_token", return_value=None), use_workspace(ws):
        yield


def _fill(value: Any, ids: dict[str, str]) -> Any:
    if isinstance(value, str):
        for name, text in sorted(ids.items(), key=lambda item: -len(item[0])):  # $MERGED before $MERGE
            value = value.replace(name, text)
        return value
    if isinstance(value, dict):
        return {k: _fill(v, ids) for k, v in value.items()}
    return [_fill(v, ids) for v in value] if isinstance(value, list) else value


def _in_process(call: Callable[[], Any], caller: Any) -> str:
    with caller, contextlib.redirect_stdout(io.StringIO()):
        try:
            return str(call())
        except Exception as exc:  # noqa: BLE001 - the answer of a call that failed; the row's words are not in it
            return f"EXC {type(exc).__name__}: {exc}"


def run_row(spec: tuple, row: Row, template: dict[str, str], tmp_path: Any, mp: Any) -> tuple[str, dict[str, Any]]:
    """The answer and the pins of one call of *row* on its own copy of the workspace."""
    ws = str(tmp_path / "ws")
    shutil.copytree(template["ws"], ws, symlinks=True)
    ids = {k: v for k, v in template.items() if k.startswith("$")} | {"$WS": ws}
    for name, value in (
        ("MIND_MEM_SCOPE", "admin"),
        ("MIND_MEM_ADMIN_TOKEN", ADMIN),
        ("MIND_MEM_ENCRYPTION_PASSPHRASE", GOOD),
        ("MIND_MEM_WORKSPACE", ws),
        ("MIND_MEM_VAULT_ALLOWLIST", os.path.join(ws, "vault")),
    ):
        mp.setenv(name, value)
    if not row.on.endswith(" stale") and os.path.isdir(os.path.join(ws, ".mind-mem-index")):
        # A copy changes the ctime and inode of each file, so its index reads as stale: rebuild it, before the count.
        from mind_mem.sqlite_index import build_index

        with contextlib.redirect_stdout(io.StringIO()):
            build_index(ws, incremental=False)
    kind, target = spec[0], spec[1]
    args = _fill(spec[2] if row.args is None and len(spec) > 2 else row.args, ids)
    if kind in ("script", "module"):
        return call_child(kind, target, args, ws, tmp_path)
    if kind == "rest":  # a token principal reads what the namespace ACL grants it
        with open(os.path.join(ws, "mind-mem-acl.json"), "w", encoding="utf-8") as fh:
            json.dump({"default_policy": "deny", "agents": {"mind-mem-admin": _EVERY_NAMESPACE}}, fh)
    caller = _as_admin(ws) if row.who == "reviewer" else as_local(ws)
    with pinned(ws) as seen:
        if kind == "mcp":
            answer = _in_process(lambda: mcp_tools()[target](**args), caller)
        elif kind == "resource":
            answer = _in_process(lambda: mcp_resources()[target](**(args or RESOURCE_ARG.get(target, {}))), caller)
        elif kind == "rest":
            answer = call_rest(target, args, ws, ids["$STAGED"])
        elif kind == "grpc":
            handler, request = GRPC_CALLS[target]
            rows = {target: (handler, args or request)}
            with patch.dict(GRPC_CALLS, rows), patch("_f6_sweep._as_admin", lambda _ws: caller):
                answer = call_grpc(target, ws, ids["$STAGED"])
        else:
            with patch.dict(HTTP_ARG, {target: args}) if args is not None else contextlib.nullcontext():
                answer = call_http(target, ws, ids["$STAGED"])
    return answer, seen


def recorded(entry: str, n: int) -> None:
    path = os.environ.get("F6_RECORD_COUNTS")
    if path:  # the measurement that writes a ceiling table
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{entry}\t{n}\n")


def _plain(text: str) -> str:
    """*text* with no quote, no escape and no white space: a nested JSON text compares like a flat one."""
    return "".join(text.replace("\\n", "").replace("\\", "").replace('"', "").split())


def missing_words(done: str | tuple[str, ...], answer: str) -> list[str]:
    """The words of *done* that *answer* does not hold."""
    text = _plain(answer)
    return [w for w in ((done,) if isinstance(done, str) else done) if _plain(w) not in text]
