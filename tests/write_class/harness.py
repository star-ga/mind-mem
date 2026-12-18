# Copyright 2026 STARGA, Inc.
"""The seeded schedule of the write-class property suite.

One run: a fresh workspace (Markdown, encrypted Markdown or a Postgres
schema) with four ``Lineage`` records and one sentinel record. Door workers
are separate processes (a ``spawn`` pool), so the file locks and row locks
they meet are real. The apply runs in the test process with one fault, by
``seed % 8`` so every 8 seeds run each one: none, an op failure at op k,
a post-check failure, a status-write failure, a busy undo window (another
process or session holds a lock the undo needs, then ``mm apply-undo``
retries), a crash, or a forced rollback (no door writes the apply's records
between its ops or in its post-checks, so the rollback must succeed). Door
writes land in the windows the seed picks: before the apply, between its
ops, during the post-checks, inside the undo window (they wait for its
locks), and after it. A committed apply may get a same-content door write
and then an operator rollback.

:func:`run` returns ``(history, final lineages, violations)`` with the
violations of :mod:`write_class.lineage_oracle`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import random
import threading
import uuid
from typing import Any

RECORDS = ("D-20261205-401", "D-20261205-402", "D-20261205-403", "D-20261205-404")
SENTINEL = "D-20261205-409"
MISSING = "D-20261205-499"
FAULTS = ("none", "rollback", "op_fail", "post_fail", "busy", "status_fail", "crash", "rollback")
#: The test passphrase of the encrypted leg (door processes were started before the test set it).
PASSPHRASE = "property-suite-passphrase"
WINDOWS = ("before", "between_ops", "post_checks", "undo_window", "after")


def fault_of(seed: int) -> str:
    return FAULTS[seed % len(FAULTS)]


def same_target(rng: random.Random, nonces: dict[str, list[str]]) -> str:
    """The record of a same-content door write after a commit: one the apply wrote; any test record for a gap-only proposal (B1)."""
    return rng.choice(sorted(nonces) or list(RECORDS[:3]))


def lineage(block: dict[str, Any] | None) -> list[str] | None:
    """The nonces a record holds: its ``Lineage`` and ``History`` items, and an apply nonce as its ``Rationale``."""
    if block is None:
        return None
    out = []
    for name in ("Lineage", "History"):
        raw = block.get(name) or []
        out += [str(x).strip() for x in (raw if isinstance(raw, list) else [raw])]
    rationale = str(block.get("Rationale") or "")
    return out + ([rationale] if rationale.startswith("a") and "x" in rationale and rationale[1:].replace("x", "").isdigit() else [])


def door(args: tuple[str, str, str, str]) -> dict[str, Any]:
    """A door process: ``(workspace, action, id, nonce)`` with action ``cas``, ``same`` or ``delete``; returns its event."""
    os.environ["MIND_MEM_SCOPE"] = "admin"
    from mind_mem.storage import _backend_name, get_block_store
    from write_class.harness_ops import extra_door

    ws, action, bid, nonce = args
    lent = _backend_name(ws) == "encrypted" and "MIND_MEM_ENCRYPTION_PASSPHRASE" not in os.environ
    if lent:  # for this call only: a passphrase left set selects the encrypted store on every later workspace
        os.environ["MIND_MEM_ENCRYPTION_PASSPHRASE"] = PASSPHRASE
    store = get_block_store(ws)
    try:
        extra = action in ("create", "reextract", "inbox")
        return extra_door(store, ws, action, bid, nonce) if extra else _door(store, ws, action, bid, nonce)
    finally:
        getattr(store, "close", lambda: None)()  # a Postgres pool per schema: closed, so many seeds fit max_connections
        if lent:
            del os.environ["MIND_MEM_ENCRYPTION_PASSPHRASE"]


def _door(store: Any, ws: str, action: str, bid: str, nonce: str) -> dict[str, Any]:
    from mind_mem.block_cas import StaleBlockError, delete_unchanged, read_for_write, write_unchanged
    from mind_mem.block_create import BlockStoreError
    from mind_mem.governance_gate import get_gate

    kind = {"cas": "door_write", "same": "same", "delete": "door_delete"}[action]
    for _attempt in range(8):
        block, seen = read_for_write(store, bid)
        if block is None:
            break
        try:
            if action == "delete":
                with get_gate(ws).admit_delete(bid, rationale="property door delete", actor="door"):
                    outcome = delete_unchanged(store, {bid: seen})
                if outcome.removed:
                    return {"kind": kind, "id": bid, "lineage": lineage(block), "ack": True}
                if not outcome.refused:
                    break
                continue
            new = dict(block) if action == "same" else {**block, "Lineage": [*(lineage(block) or []), nonce]}
            with get_gate(ws).admit_proposal(proposal_id=f"DOOR-{nonce}", content="[]", actor="door"):
                write_unchanged(store, new, seen)
            return {"kind": kind, "id": bid, "nonce": nonce, "ack": True}
        except (StaleBlockError, BlockStoreError) as exc:
            if not isinstance(exc, StaleBlockError) and not isinstance(exc.__cause__, StaleBlockError):
                raise
    return {"kind": kind, "id": bid, "nonce": nonce, "ack": False}


def _decision(bid: str) -> dict[str, Any]:
    return {
        "_id": bid,
        "Statement": f"Record {bid} of the property suite.",
        "Date": "2026-12-05",
        "Status": "active",
        "Type": "decision",
        "Scope": "global",
        "Rationale": "seed",
        "Supersedes": "none",
        "Tags": "seed",
        "Sources": ["seed"],
        "Lineage": [f"seed-{bid[-3:]}"],
        "History": [f"seed-h{bid[-3:]}"],  # a set_status op appends its nonce here; with no History list it always failed
    }


def make_workspace(root: str, backend: str, seed: int, dsn: str) -> tuple[str, str | None]:
    from test_apply_rollback_rows import _propose_mode

    from mind_mem.block_create import create_block
    from mind_mem.governance_gate import get_gate
    from mind_mem.init_workspace import init
    from mind_mem.storage import get_block_store

    path, schema = os.path.join(root, f"{backend}-{seed}"), None
    os.makedirs(path)
    if backend == "postgres":
        schema = f"wc_{uuid.uuid4().hex[:10]}"
        init(path, backend="postgres", dsn=dsn, schema=schema)
    else:
        init(path)
    if backend == "encrypted":
        cfg = os.path.join(path, "mind-mem.json")
        with open(cfg, encoding="utf-8") as handle:
            data = json.load(handle)
        data["block_store"] = {"backend": "encrypted"}
        with open(cfg, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
    _propose_mode(path)
    store = get_block_store(path)
    assert type(store).__name__ == {"postgres": "PostgresBlockStore", "encrypted": "EncryptedBlockStore"}.get(backend, "MarkdownBlockStore")
    for bid in (*RECORDS, SENTINEL):
        with get_gate(path).admit_proposal(proposal_id="SEED", content="[]", actor="seed"):
            create_block(store, _decision(bid))
    return path, schema


def stage(ws: str, rng: random.Random, seed: int, fault: str, plain: bool = True) -> tuple[str, dict[str, list[str]], list[str]]:
    """Write a staged proposal of 1 to 4 ops (:mod:`write_class.harness_ops`); returns its id, nonces and gap nonces."""
    from mind_mem.apply_engine import compute_fingerprint
    from write_class.harness_ops import build_ops, render_ops

    ops, nonces, gaps = build_ops(rng, seed, RECORDS, plain, fault == "crash")
    if fault == "op_fail":
        missing = {"op": "append_list_item", "file": "decisions/DECISIONS.md", "target": MISSING, "list": "Lineage", "item": "x"}
        ops.insert(rng.randint(0, len(ops)), missing)
    pid, target = _pid(seed), next((op["target"] for op in ops if op.get("target")), RECORDS[0])
    fingerprint = compute_fingerprint({"Type": "edit", "TargetBlock": target, "Ops": ops})
    lines = [f"[{pid}]", f"ProposalId: {pid}", "Type: edit", f"TargetBlock: {target}", "Risk: low", "Status: staged"]
    lines += ["Evidence:", "- property suite", "Rollback: undo journal", f"Fingerprint: {fingerprint}", "Ops:", *render_ops(ops)]
    lines += ["FilesTouched:", "- decisions/DECISIONS.md", "Sources:", "- property suite", "ProposedBy: test-proposer", "", "---", ""]
    with open(os.path.join(ws, "intelligence", "proposed", "DECISIONS_PROPOSED.md"), "a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(lines))
    return pid, nonces, gaps


class _Holder:
    """Holds what the undo window needs (Markdown: the file lock from a door process; Postgres: the write gate)."""

    def __init__(self, ws: str, pool: Any, marks: str) -> None:
        from mind_mem.apply_undo import _target

        self.ws, self.pool, self.marks, self.target = ws, pool, marks, _target(ws)
        self.go, self.held, self.job, self.started = threading.Event(), threading.Event(), None, False

    def start(self) -> None:
        import time

        self.started = True

        from _write_workers import hold_lock_worker

        if self.target is None:
            path = os.path.realpath(os.path.join(self.ws, "decisions", "DECISIONS.md"))
            os.makedirs(self.marks, exist_ok=True)
            self.job = self.pool.apply_async(hold_lock_worker, ((path, self.marks, 60.0),))
            while not os.path.exists(os.path.join(self.marks, "held")):
                time.sleep(0.02)
            return
        threading.Thread(target=self._gate, daemon=True).start()
        assert self.held.wait(30)

    def _gate(self) -> None:
        import psycopg

        from mind_mem.rollback_rows import write_gate_key

        with psycopg.connect(os.environ["MIND_MEM_TEST_PG_DSN"], autocommit=True) as conn:
            conn.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (write_gate_key(self.target._schema),))
            self.held.set()
            self.go.wait(60)

    def release(self) -> None:
        if not self.started:  # the apply failed before its post-checks (a door removed an op's record): nothing was held
            return
        if self.target is None:
            open(os.path.join(self.marks, "go"), "w", encoding="utf-8").close()
            assert self.job.get(timeout=60) == "released"
        else:
            self.go.set()


def _snapshot(ws: str) -> tuple[dict[str, str], set[str]]:
    from mind_mem.apply_writes import record_segments
    from mind_mem.storage import get_block_store

    corpus = os.path.join(ws, "decisions", "DECISIONS.md")
    with open(corpus, "rb") if os.path.isfile(corpus) else contextlib.nullcontext(None) as handle:
        raw = handle.read() if handle is not None else b""
    plain = type(get_block_store(ws)).__name__ == "MarkdownBlockStore"
    if plain and raw:  # Markdown: the record's own bytes in its file
        text = str(record_segments(raw.decode("utf-8")).get(SENTINEL))
    else:  # Postgres or encrypted: every stored field but the update time (a sealed file's bytes differ per seal)
        block = get_block_store(ws).get_by_id(SENTINEL) or {}
        text = json.dumps({k: v for k, v in block.items() if k not in ("_updated_at", "_line")}, sort_keys=True, default=str)
    files = {os.path.relpath(os.path.join(d, f), ws) for d, _s, fs in os.walk(os.path.join(ws, "decisions")) for f in fs}
    return {SENTINEL: text}, files


class _Run:
    """One seeded run: the door schedule, the apply with its fault, and the history the oracle reads."""

    def __init__(self, ws: str, pool: Any, rng: random.Random, seed: int, marks: str) -> None:
        self.ws, self.pool, self.rng, self.seed, self.marks = ws, pool, rng, seed, marks
        self.history: list[dict[str, Any]] = []
        self.late: list[Any] = []
        self.windows = {w for w in WINDOWS if rng.random() < 0.6}
        self.undone: list[Any] = []
        self.n = 0
        self.deleted = False

    def _actions(self) -> list[tuple[str, str, str, str]]:
        out = []
        for _ in range(self.rng.randint(1, 2)):
            action = self.rng.choice(("cas", "cas", "cas", "same", "delete", "create", "reextract", "inbox"))
            if action == "delete" and (self.deleted or self.rng.random() < 0.5):
                action = "cas"
            self.deleted |= action == "delete"
            self.n += 1
            out.append((self.ws, action, self.rng.choice(RECORDS), f"d{self.seed}x{self.n}"))
        return out

    def doors(self, window: str, wait: bool = True) -> None:
        if window not in self.windows:
            return
        jobs = [self.pool.apply_async(door, (args,)) for args in self._actions()]
        if wait:
            self.history.extend(job.get(timeout=120) for job in jobs)
        else:
            self.late.extend(jobs)

    def collect(self) -> None:
        self.history.extend(job.get(timeout=120) for job in self.late)
        self.late = []


def run(ws: str, pool: Any, seed: int, marks: str, monkeypatch: Any) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """One seeded run on *ws*; returns ``(history, final lineages, violations)``."""
    from mind_mem import _fault_points, apply_engine, apply_undo, record_undo, wal_resolve
    from mind_mem.storage import get_block_store

    rng, fault = random.Random(seed), fault_of(seed)
    state = _Run(ws, pool, rng, seed, marks)
    state.deleted = fault in ("crash", "rollback")  # a crash's fault point is reached, a forced rollback's apply commits
    state.windows -= {"between_ops", "post_checks"} if fault == "rollback" else set()
    state.doors("before")
    postgres = type(get_block_store(ws)).__name__ == "PostgresBlockStore"
    pid, nonces, gaps = stage(ws, rng, seed, fault, plain=not postgres)
    untouched, files = _snapshot(ws)
    if fault == "crash":
        event = {"kind": "apply", "snap": f"s{seed}", "nonces": nonces, "gaps": gaps}
        return _settle(ws, state, seed, event, rng, postgres, (untouched, files))
    real_undo, real_plan, real_check = apply_undo._undo, record_undo.plan, apply_engine.check_preconditions
    holder = _Holder(ws, pool, marks) if fault == "busy" else None

    def undo(*args: Any, **kwargs: Any) -> Any:
        result = real_undo(*args, **kwargs)
        state.undone.append(result)
        return result

    def plan(*args: Any, **kwargs: Any) -> Any:
        got = real_plan(*args, **kwargs)
        state.doors("undo_window", wait=False)  # they wait for the window's locks
        return got

    calls: list[str] = []

    def checks(w: str) -> tuple[bool, list[str]]:
        calls.append(w)
        if len(calls) == 1:
            return True, ["property suite: pre-checks pass"]
        if fault in ("post_fail", "busy"):
            if holder is not None:
                holder.start()
            return False, ["FAIL: planted post-check failure"]
        return True, ["property suite: post-checks pass"]

    monkeypatch.setattr(apply_undo, "_undo", undo)
    monkeypatch.setattr(record_undo, "plan", plan)
    monkeypatch.setattr(apply_engine, "check_preconditions", checks)
    if fault == "busy":
        monkeypatch.setattr(record_undo, "UNDO_LOCK_WAIT", 0.5)
    if fault == "status_fail":
        real_mark = apply_engine._mark_proposal_status
        monkeypatch.setattr(
            apply_engine, "_mark_proposal_status", lambda f, p, s, **k: False if s == "applied" else real_mark(f, p, s, **k)
        )
    _fault_points.arm(lambda name: state.doors(name) if name in ("between_ops", "post_checks") else None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ok, message = apply_engine.apply_proposal(ws, pid)
    finally:
        _fault_points.arm(None)
        if holder is not None:
            holder.release()
    state.collect()
    kept = sorted(state.undone[-1].kept) if state.undone else []
    outcome = "committed" if ok else ("pending" if "undo did NOT run" in message else "undone")
    snap = message.split("mm apply-undo ", 1)[1].split("`", 1)[0].split(" ")[-1] if outcome == "pending" else f"s{seed}"
    state.history.append({"kind": "apply", "snap": snap, "nonces": nonces, "outcome": outcome, "kept": kept, "reply": message})
    if outcome == "pending":
        state.doors("after")  # B30: doors write after the busy failure, before the retry
        retried, reply = wal_resolve.apply_undo(ws, snap)
        kept = sorted(state.undone[-1].kept) if state.undone else []
        state.history.append({"kind": "retry", "snap": snap, "ok": retried, "kept": kept, "reply": reply})
    elif outcome == "committed" and (fault == "rollback" or rng.random() < 0.7):
        if fault != "rollback" and rng.random() < 0.5:
            state.history.append(door((ws, "same", same_target(rng, nonces), "same")))
        ts = os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].strip()))
        with contextlib.redirect_stdout(io.StringIO()) as said:
            rolled = apply_engine.rollback(ws, ts, reason="property suite rollback")
        event = {"kind": "rollback", "snap": f"s{seed}", "ok": bool(rolled), "kept": [], "forced": fault == "rollback"}
        state.history.append({**event, "reply": "" if rolled else said.getvalue()[-600:]})
    elif fault == "rollback":  # a forced rollback's apply must commit (no door deletes, no fault): the oracle names it
        state.history.append({"kind": "rollback", "snap": f"s{seed}", "ok": False, "kept": [], "forced": True, "reply": message})
    state.collect()  # doors the retry's or the rollback's undo window started (they waited for its locks)
    if outcome != "pending":
        state.doors("after")
    monkeypatch.setattr(apply_engine, "check_preconditions", real_check)
    state.history[[e["kind"] for e in state.history].index("apply")]["gaps"] = gaps
    restores = sum(1 for result in state.undone if result.restored or result.withdrawn)
    meta = {"seed": seed, "fault": fault, "windows": sorted(state.windows), "ok": ok, "restores": restores}
    return _verdict(ws, state, meta, (untouched, files))


def _settle(ws: str, state: _Run, seed: int, event: dict[str, Any], rng: random.Random, postgres: bool, before: tuple) -> tuple:
    """A crash run: the apply dies at a fault point in a child, doors write, a replay worker settles it."""
    from write_class.harness_crash import crash_apply

    event.update(crash_apply(ws, _pid(seed), rng, postgres, state.doors))
    state.collect()
    state.history.append(event)
    meta = {"seed": seed, "fault": "crash", "point": event["point"], "restores": int(event["outcome"] == "undone")}
    return _verdict(ws, state, meta, before)


def _pid(seed: int) -> str:
    return f"P-20261205-{seed % 1000:03d}"


def _verdict(ws: str, state: _Run, meta: dict[str, Any], before: tuple) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """The final lineages of every record the run touched, and every violation of the history checker."""
    from mind_mem.storage import get_block_store
    from write_class.lineage_oracle import check, check_files, check_gaps, check_untouched

    store = get_block_store(ws)
    ids = set(RECORDS) | {str(e["id"]) for e in state.history if e.get("id")}
    ids |= {bid for e in state.history if e["kind"] == "apply" for bid in e["nonces"]}
    final = {bid: lineage(store.get_by_id(bid)) for bid in sorted(ids)}
    after_untouched, after_files = _snapshot(ws)
    getattr(store, "close", lambda: None)()
    corpus = os.path.join(ws, "decisions", "DECISIONS.md")
    with open(corpus, "rb") as handle:
        text = handle.read().decode("utf-8", "replace")
    violations = check(state.history, final) + check_untouched(before[0], after_untouched) + check_files(before[1], after_files)
    violations += check_gaps(state.history, text)
    meta["rollbacks_ok"] = sum(1 for e in state.history if e["kind"] == "rollback" and e.get("ok"))
    return [meta, *state.history], final, violations
