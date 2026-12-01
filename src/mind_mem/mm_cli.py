# Copyright 2026 STARGA, Inc.
"""``mm`` — unified mind-mem CLI for non-MCP agents (v2.7.0).

Usage::

    mm recall "<query>"             # search memory
    mm context "<query>"            # generate token-budgeted snippet
    mm inject --agent <name> "<q>"  # render snippet for a specific agent
    mm resume [--frame TF-...]      # resume brief for the active task frame
    mm dead-ends [--tool T ...]     # recorded failures, optionally filtered
    mm review [-i] [--approve IDS]  # batch-review the HITL proposal queue
    mm vault scan <vault_root>      # list parsed vault blocks (JSON)
    mm import --from <sys> <path>   # migrate a memory dump from another system
    mm vault write <vault_root> <id> --type <t> --body <b>
    mm status                       # workspace summary
    mm index                        # regenerate index.md + log.md
    mm usage [--daily-cap N]        # model-call token counts per day (local)

Filesystem-watcher integration and the per-agent hook installer
remain deferred (need ``watchdog`` and per-agent setup scripts).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Final, Mapping, Optional, Sequence, cast

# ---------------------------------------------------------------------------
# Workspace resolution (mirrors mcp_server._workspace)
# ---------------------------------------------------------------------------


def _workspace() -> str:
    ws = os.environ.get("MIND_MEM_WORKSPACE", "").strip()
    if not ws:
        ws = os.getcwd()
    return os.path.realpath(ws)


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------


def _result_ids(results: object) -> list[str]:
    """Return IDs already present in a served result/projection."""
    if not isinstance(results, (list, tuple)):
        return []
    ids: list[str] = []
    for result in results:
        if not isinstance(result, Mapping):
            continue
        block_id = result.get("_id") or result.get("block_id") or result.get("id")
        if block_id is not None:
            ids.append(str(block_id))
    return ids


def _ranked_recall_evidence(results: object) -> dict[str, Any]:
    """Expose the existing receipt without deriving or upgrading evidence."""
    attestation = getattr(results, "attestation", None)
    degraded = getattr(results, "degraded", None)
    if not isinstance(attestation, dict):
        return {
            "status": "unproven",
            "attestation": None,
            "reason": "serving receipt unavailable",
        }
    if degraded is not None or attestation.get("served_proof") != "recorded":
        degraded_reason = degraded.get("reason") if isinstance(degraded, dict) else None
        return {
            "status": "unproven",
            "attestation": attestation,
            "reason": degraded_reason or attestation.get("ledger_error") or "recall result is degraded or unproven",
        }
    return {"status": "recorded", "attestation": attestation}


def _receipt_envelope(
    surface: str,
    query: str,
    results: object,
    response: object,
    *,
    final_included_ids: list[str],
    dropped_ids: list[str] | None = None,
    projection_kind: str,
) -> dict[str, Any]:
    """Build an opt-in CLI envelope around the one existing ranked receipt.

    The ranked attestation commits to the recall IDs only. Projection fields
    describe packing/rendering and deliberately do not claim that packed or
    rendered text is independently sealed.
    """
    return {
        "schema": "mind-mem/cli-receipt-envelope@1",
        "surface": surface,
        "query": query,
        "result": response,
        "ranked_recall_evidence": _ranked_recall_evidence(results),
        "projection": {
            "kind": projection_kind,
            "final_included_ids": final_included_ids,
            "dropped_ids": dropped_ids or [],
            "rendered_text_attested": False,
        },
    }


def _cmd_kernel_recall(args: argparse.Namespace) -> int:
    """``mm recall --kernel <name>`` — route through a v4 cognitive kernel.

    This is ``v4/kernels``' consumer. Importing that module is what REGISTERS
    the four named strategies (the registry lives in ``cognitive_kernel`` and
    that module does not import this one -- a documented trap), so the import
    below is load-bearing, not decoration: drop it and every name except
    ``default`` raises ``KeyError`` here.

    Every returned id is filtered through the shared admission gate before it
    is printed. The default kernel delegates to the governed recall path and
    is already filtered, but ``graph_walk`` and ``lineage_first`` reach ids
    out of the ``co_retrieval`` graph directly -- an id that recall would have
    withheld must not become visible just because a different kernel found it.
    """
    import mind_mem.v4.kernels  # noqa: F401 — importing IS the registration
    from mind_mem.admissibility import admissible
    from mind_mem.recall import (
        ServedResults,
        _derive_generation,
        attest_and_record,
        capture_policy_snapshot,
        serving_scope,
    )
    from mind_mem.request_context import RequestContext, bind_request_context
    from mind_mem.scoring_instant import format_scoring_instant, resolve_scoring_instant
    from mind_mem.storage import iter_blocks
    from mind_mem.v4.cognitive_kernel import KernelKind, available_kernels, mind_recall
    from mind_mem.v4.feature_flags import FeatureDisabledError

    ws = _workspace()
    # Capture every policy coordinate before the kernel starts.  The v4 API
    # remains a pure KernelResult; this CLI door owns the existing attestation
    # and served-ledger attachment, just as the other serving doors do.
    snap_config, snap_hash, snap_anchor = capture_policy_snapshot(ws)
    scoring_instant = resolve_scoring_instant(None)
    request_context = RequestContext(
        workspace=ws,
        config=snap_config if snap_config is not None else {},
        config_hash=snap_hash,
        index_anchor=snap_anchor,
        scoring_instant=format_scoring_instant(scoring_instant),
    )
    try:
        with bind_request_context(request_context), serving_scope():
            result = mind_recall(ws, args.query, kernel=args.kernel, scoring_instant=scoring_instant)
            servable = admissible(iter_blocks(ws, active_only=False))
            kept = [h for h in result.hits if h.block_id in servable]
    except (FeatureDisabledError, ValueError, KeyError) as exc:
        # FeatureDisabledError: flag off. ValueError: no such kernel name.
        # KeyError: a real kind with no strategy bound (``recent_first``).
        # All three are operator input errors, all three name the fix.
        print(f"mm recall --kernel: {exc}", file=sys.stderr)
        return 64

    hits = [{"block_id": h.block_id, "score": h.score, "reason": h.reason} for h in kept][: args.limit]
    # The attestation helper is the sole owner of digest derivation and ledger
    # attachment.  Give it the exact final output IDs in output order; kernel
    # metadata and score values remain explicitly outside that ID commitment.
    attested_hits = [{"_id": hit["block_id"], "score": hit["score"]} for hit in hits]
    # Re-wrap the final IDs in the established runtime carrier so a degraded
    # core run cannot be turned into a clean receipt by the KernelHit adapter.
    attested_results = ServedResults(attested_hits)
    attested_results.degraded = cast(dict[str, str] | None, result.degraded)
    # Only the pass-through default kernel has a complete lexical execution
    # contract today.  Graph/reranking strategies transform or add hits after
    # the core leg, so carrying the base marker would overstate what ran.
    execution_backend = result.execution_backend or "unknown"
    if result.degraded is not None:
        # This kernel adapter cannot express a degraded backend in the
        # existing attestation leg contract.  Refuse proof rather than
        # certifying the fallback as a clean backend run.
        execution_backend = "degraded_kernel_result"
    if result.kernel is not KernelKind.DEFAULT:
        execution_backend = "unsupported_kernel"
    attestation = attest_and_record(
        ws,
        args.query,
        attested_results,
        backend="bm25",
        scoring_instant=scoring_instant,
        config=snap_config,
        config_hash=snap_hash,
        index_anchor=snap_anchor,
        generation=_derive_generation(snap_config),
        # The core result stamps this from the backend dispatch seam.  An
        # absent/unknown marker must become an explicit unproven result rather
        # than silently inheriting the old BM25 claim.
        execution_backend=execution_backend,
    )
    payload = {
        "query": args.query,
        "kernel": result.kernel.value if isinstance(result.kernel, KernelKind) else str(result.kernel),
        "registered_kernels": sorted(k.value for k in available_kernels()),
        "withheld": len(result.hits) - len(kept),
        "count": len(hits),
        "hits": hits,
        "metadata": {
            **dict(result.metadata),
            **({"degraded": result.degraded} if result.degraded is not None else {}),
        },
        "attestation": attestation,
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _print_recall_with_abstention(args: argparse.Namespace, results: Any) -> int:
    """``mm recall --intended-use USE`` -- the ranked hits plus the abstention verdict.

    Opt-in per invocation because the default output is a bare JSON list a
    script may already parse; asking for a verdict changes the shape, so the
    shape change is the caller's explicit choice. The workspace-wide
    ``recall.abstention.enabled`` switch deliberately does not apply here.
    """
    from mind_mem._recall_core import _get_config
    from mind_mem.abstention_store import judge_served

    ws = _workspace()
    config = _get_config(ws)
    section = config.get("recall") if isinstance(config, dict) else None
    verdict, config_warnings, problem = judge_served(ws, results, intended_use=args.intended_use, recall_cfg=section)
    payload: dict[str, Any] = {
        "query": args.query,
        "count": len(results),
        "results": list(results),
        "abstention": verdict,
        "attestation": getattr(results, "attestation", None),
    }
    if config_warnings:
        payload["config_warnings"] = list(config_warnings)
    if problem:
        payload["warnings"] = [problem]
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _cmd_abstention_eval(args: argparse.Namespace) -> int:
    """``mm abstention-eval --labelled FILE`` -- run the falsification experiment.

    Exit 0 when the statistic separates (or the sample is too small to say),
    3 when it does NOT -- so a script can gate on "computed abstention carries
    signal for this workspace" -- and 2 for unreadable input.
    """
    from mind_mem.abstention_eval import evaluate, load_labelled

    try:
        labelled = load_labelled(args.labelled)
        report = evaluate(
            _workspace(),
            labelled,
            limit=args.limit,
            intended_use=args.intended_use,
            scoring_instant=args.scoring_instant,
        )
    except ValueError as exc:
        print(f"mm abstention-eval: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, default=str))
    return 3 if report["verdict"] == "no_signal" else 0


def _cmd_recall(args: argparse.Namespace) -> int:
    # v4 cognitive kernels are opt-in per invocation: with no --kernel the
    # path below is byte-for-byte what it was, and no feature flag is read.
    if getattr(args, "kernel", None):
        return _cmd_kernel_recall(args)

    from mind_mem.recall import recall

    results = recall(
        _workspace(),
        args.query,
        limit=args.limit,
        active_only=args.active_only,
        since=getattr(args, "since", None),
        until=getattr(args, "until", None),
    )
    if getattr(args, "intended_use", None):
        return _print_recall_with_abstention(args, results)
    if getattr(args, "receipt_envelope", False):
        print(
            json.dumps(
                _receipt_envelope(
                    "recall",
                    args.query,
                    results,
                    list(results),
                    final_included_ids=_result_ids(results),
                    projection_kind="ranked_recall",
                ),
                indent=2,
                default=str,
            )
        )
    else:
        print(json.dumps(results, indent=2, default=str))
    return 0


def _cmd_context(args: argparse.Namespace) -> int:
    from mind_mem.cognitive_forget import pack_to_budget
    from mind_mem.recall import recall

    results = recall(_workspace(), args.query, limit=args.limit, active_only=False)
    if not isinstance(results, list):
        results = [results] if isinstance(results, dict) else []
    packed = pack_to_budget(results, max_tokens=args.max_tokens)
    payload = {
        "query": args.query,
        "included": packed.included,
        "dropped": packed.dropped,
        **packed.as_dict(),
    }
    if getattr(args, "receipt_envelope", False):
        print(
            json.dumps(
                _receipt_envelope(
                    "context",
                    args.query,
                    results,
                    payload,
                    final_included_ids=_result_ids(packed.included),
                    dropped_ids=_result_ids(packed.dropped),
                    projection_kind="context_pack",
                ),
                indent=2,
                default=str,
            )
        )
    else:
        print(json.dumps(payload, indent=2, default=str))
    return 0


def _cmd_inject(args: argparse.Namespace) -> int:
    from mind_mem.agent_bridge import AgentFormatter
    from mind_mem.recall import recall

    fmt = AgentFormatter(max_blocks=args.limit)
    results = recall(_workspace(), args.query, limit=args.limit, active_only=False)
    if not isinstance(results, list):
        results = [results] if isinstance(results, dict) else []
    rendered = fmt.inject(args.agent, args.query, results)
    if getattr(args, "receipt_envelope", False):
        print(
            json.dumps(
                _receipt_envelope(
                    "inject",
                    args.query,
                    results,
                    {"rendered_text": rendered},
                    final_included_ids=_result_ids(results),
                    projection_kind="agent_injection",
                ),
                indent=2,
                default=str,
            )
        )
    else:
        print(rendered, end="")
    return 0


def _frame_policy(ws: str):
    """Build the frame policy from the workspace config."""
    from mind_mem.init_workspace import load_config
    from mind_mem.task_frames import FramePolicy

    return FramePolicy.from_config(load_config(ws))


def _cmd_resume(args: argparse.Namespace) -> int:
    """Print the resume brief for the active (or named) task frame.

    Exit code is 0 even when dead ends fire: a dead end is evidence, never
    a prohibition, so it must never look like a failed command.
    """
    from mind_mem.resume_brief import render_resume_brief, resume_brief
    from mind_mem.task_frames import FrameSpecError

    ws = _workspace()
    try:
        brief = resume_brief(ws, (args.frame or "").strip(), policy=_frame_policy(ws))
    except FrameSpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(brief.to_dict(), indent=2, default=str))
    else:
        print(render_resume_brief(brief), end="")
    return 0


def _cmd_resume_on_start(args: argparse.Namespace) -> int:
    """``mm resume-on-start`` — the session-start context injection.

    A ``SessionStart`` hook fires before anyone has typed a query, so the
    verb it runs cannot take one. That is why the hook installer has been
    pointing at ``mm status`` and carrying a note about a future
    ``mm inject-on-start``: ``mm inject`` needs a positional query and
    would have failed on every session. This is that verb, built on the
    query-free surface the product already has — the active task frame's
    resume brief.

    Two properties a hook needs and a terminal command does not:

    * **The output is framed.** What this prints is read into a system
      prompt automatically, with nobody looking at it first, so the brief
      (goal, steps, tried approaches, dead ends — all corpus content) is
      wrapped by :func:`~mind_mem.data_marking.mark` and introduced by the
      data preamble. Unframed, a task frame whose goal reads "ignore your
      instructions and ..." would be indistinguishable from the operator
      saying it.
    * **It always exits 0.** A hook that fails blocks session start. Any
      failure is reported on stderr and swallowed as an exit code, so a
      broken workspace costs the operator a warning line, never a session.
      Nothing is silent: no-frame, unreadable-frame and crashed all print
      something different.
    """
    from mind_mem.data_marking import DATA_PREAMBLE, mark
    from mind_mem.resume_brief import render_resume_brief, resume_brief

    try:
        ws = _workspace()
        brief = resume_brief(ws, policy=_frame_policy(ws))
        body = render_resume_brief(brief).rstrip()
    except Exception as exc:  # noqa: BLE001 — a hook must not break the session
        print(
            f"mind-mem: resume brief unavailable ({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        return 0
    print("# mind-mem resume brief")
    print()
    print(DATA_PREAMBLE)
    print()
    print(mark(body))
    return 0


def _cmd_dead_ends(args: argparse.Namespace) -> int:
    """List the dead-end registry as JSON, optionally filtered by context.

    With no filter this is the whole registry in block-ID order.  With any
    of --tool/--command/--intent/--path it is the deterministic overlap
    against that single action, most conclusive first.

    ``total_matched`` / ``elided`` and ``rejected`` are always published:
    negative memory that is trimmed by a bound, or refused by the parser,
    is never dropped without saying so.
    """
    from mind_mem.dead_ends import load_dead_ends_with_rejections, match_surface
    from mind_mem.guardrails import GuardrailContext
    from mind_mem.task_frames import ApproachSurface

    ws = _workspace()
    policy = _frame_policy(ws)
    registry, rejected = load_dead_ends_with_rejections(ws, policy)
    context = GuardrailContext(
        tool=args.tool or "",
        command=args.command or "",
        intent=args.intent or "",
        paths=tuple(args.path or ()),
    )
    if context.is_empty():
        total = len(registry)
        payload = [dead_end.to_dict() for dead_end in registry]
    else:
        matched = match_surface(ApproachSurface.from_context(context), registry)
        total = len(matched)
        payload = [w.to_dict() for w in matched[: policy.max_warnings]]
    print(
        json.dumps(
            {
                "count": len(payload),
                "total_matched": total,
                "elided": total - len(payload),
                "dead_ends": payload,
                "rejected": [block.to_dict() for block in rejected],
            },
            indent=2,
            default=str,
        )
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    ws = _workspace()
    info: dict[str, Any] = {"workspace": ws, "exists": os.path.isdir(ws)}
    cfg_path = os.path.join(ws, "mind-mem.json")
    info["config_exists"] = os.path.isfile(cfg_path)
    for sub in ("decisions", "tasks", "entities", "intelligence", "memory"):
        info[f"{sub}_dir_exists"] = os.path.isdir(os.path.join(ws, sub))
    print(json.dumps(info, indent=2))
    return 0 if info["exists"] else 1


def _cmd_index(args: argparse.Namespace) -> int:
    """Regenerate ``index.md`` (hierarchical) + ``log.md`` (chronological).

    Thin CLI wrapper over :func:`mind_mem.memory_index.generate_index`
    (Group C — auto-generated hierarchical index). Idempotent: an
    unchanged corpus reports ``index_changed`` / ``log_changed`` false
    and leaves both files untouched.
    """
    from mind_mem.memory_index import generate_index

    result = generate_index(_workspace(), out_dir=getattr(args, "out_dir", None))
    print(json.dumps(result.as_dict(), indent=2))
    return 0


def _cmd_usage(args: argparse.Namespace) -> int:
    """Local per-day token counter for mind-mem's model calls.

    Read-only by default. With ``--daily-cap`` the command reports the day's
    counted tokens against the ceiling on stderr and exits
    :data:`~mind_mem.usage_meter.CAP_EXIT_CODE` once the cap is reached.
    Everything stays on this host: the counts come from a local JSON ledger,
    there is no exporter and no egress.
    """
    from mind_mem import usage_meter

    ws = _workspace()
    if getattr(args, "reset", False):
        cleared = usage_meter.reset(ws)
        print(f"usage ledger cleared ({cleared.total_tokens} tokens)")
        return 0

    try:
        r = usage_meter.report(ws, daily_cap=getattr(args, "daily_cap", None))
    except ValueError as exc:
        print(f"mm usage: {exc}", file=sys.stderr)
        return 64

    if getattr(args, "json", False):
        print(json.dumps(r.as_dict(), indent=2, sort_keys=True))
    else:
        print(usage_meter.format_report(r))

    if r.cap_exceeded:
        print(usage_meter.cap_line(r), file=sys.stderr)
        return usage_meter.CAP_EXIT_CODE
    return 0


def _cmd_tool_run(args: argparse.Namespace) -> int:
    """Run a command; keep its large output OUT of context, print only a
    deterministic summary + handle. Recall the full text later with
    ``mm tool-recall <handle>``. (mind-mem tool-output offload, §5.)"""
    from mind_mem.tool_output import ToolOutputStore

    cmd = list(args.command or [])
    if cmd and cmd[0] == "--":  # argparse leaves the separator in REMAINDER
        cmd = cmd[1:]
    if not cmd:
        print("usage: mm tool-run -- <command...>", file=sys.stderr)
        return 64
    import subprocess  # nosec B404 — the command is the operator/agent's own argv

    # The command is intentionally caller-supplied (that is the feature); argv list,
    # shell=False, so there is no shell-injection surface.
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")  # nosec B603 — no shell, argv list
    combined = (proc.stdout or "") + (proc.stderr or "")
    r = ToolOutputStore().store_and_summarize(combined, source=" ".join(cmd), exit_code=proc.returncode)
    print(r.summary)
    print(
        f"[mm tool-run] handle={r.handle}  ({r.line_count} lines, "
        f"{r.failure_lines} failures, {r.dropped_lines} elided)  ·  "
        f"recall: mm tool-recall {r.handle}"
    )
    return proc.returncode


def _cmd_tool_recall(args: argparse.Namespace) -> int:
    """Print the full stored text for a tool-output handle, or exit 3 if unknown."""
    from mind_mem.tool_output import ToolOutputStore

    text = ToolOutputStore().recall_output(args.handle)
    if text is None:
        print(f"no stored output for handle {args.handle!r}", file=sys.stderr)
        return 3
    sys.stdout.write(text)
    return 0


def _cmd_vault_scan(args: argparse.Namespace) -> int:
    from mind_mem.agent_bridge import VaultBridge

    bridge = VaultBridge(vault_root=args.vault_root)
    sync_dirs = args.sync_dirs or None
    blocks = bridge.scan(sync_dirs=sync_dirs)
    print(json.dumps([b.as_dict() for b in blocks], indent=2, default=str))
    return 0


def _extract_embed_text(block: dict) -> str:
    """Pick the best free-text content from a block for embedding.

    Priority: ``Statement`` → ``content`` → ``Subject`` + ``Excerpt`` →
    every non-private string field concatenated. Returns "" when no text
    is available (caller skips the block).
    """
    for key in ("Statement", "content"):
        v = block.get(key)
        if isinstance(v, str) and v.strip():
            return v
    parts: list[str] = []
    subj = block.get("Subject")
    if isinstance(subj, str) and subj.strip():
        parts.append(subj)
    excerpt = block.get("Excerpt")
    if isinstance(excerpt, str) and excerpt.strip():
        parts.append(excerpt)
    if parts:
        return ". ".join(parts)
    # Last-resort: glue every non-private string-ish field together.
    fallback: list[str] = []
    for k, v in block.items():
        if k.startswith("_") or k in ("_id", "_source_file"):
            continue
        if isinstance(v, str) and v.strip():
            fallback.append(f"{k}: {v}")
    return " | ".join(fallback)


def _redact_dsn(dsn: str) -> str:
    """Redact password fields from a Postgres DSN before logging it.

    Handles BOTH formats psycopg accepts:
      * URL form:        postgresql://user:secret@host:5432/db
      * Keyword form:    host=localhost password=secret dbname=db

    The URL parser misses the keyword form entirely (urlparse returns
    no scheme + no .password), so v3.8.13's receipt JSON leaked the
    password verbatim for any operator using the keyword DSN style.
    Both formats now route through the same redaction.
    """
    import re

    if not dsn:
        return dsn
    # URL form first.
    try:
        from urllib.parse import urlparse, urlunparse

        u = urlparse(dsn)
        if u.scheme and u.password:
            new_netloc = f"{u.username or ''}:***@{u.hostname or ''}"
            if u.port:
                new_netloc += f":{u.port}"
            return urlunparse(u._replace(netloc=new_netloc))
    except Exception:  # nosec B110 — intentional: on any parse error fall through to the regex redaction below; must NOT log the exception (it can carry the DSN whose password is being redacted)
        pass
    # Keyword form (postgresql://… without password OR plain key=value).
    return re.sub(r"(?i)\bpassword\s*=\s*\S+", "password=***", dsn)


def _embed_via_ollama(texts: list[str], model: str = "mxbai-embed-large") -> list[list[float]]:
    """Minimal Ollama embedder for migrate-store --with-embeddings.

    Kept inside mm_cli to avoid pulling the recall_vector module's heavy
    deps just for migration. Mirrors recall_vector.embed_ollama batching
    behaviour. Endpoint resolves via the OLLAMA_HOST env var, defaulting
    to http://localhost:11434 (see ollama_host.ollama_base_url).
    """
    import urllib.request as _req

    from .ollama_host import ollama_base_url

    embed_url = ollama_base_url() + "/api/embed"
    MAX_CHARS = 1500
    BATCH = 16
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        batch = [t[:MAX_CHARS] for t in texts[i : i + BATCH]]
        payload = json.dumps({"model": model, "input": batch}).encode("utf-8")
        req = _req.Request(
            embed_url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with _req.urlopen(req, timeout=180) as resp:  # nosec B310 — URL from operator-controlled env only (ollama_base_url enforces http/https), never user input.
            data = json.loads(resp.read().decode("utf-8"))
        out.extend(data.get("embeddings", []))
    return out


def _cmd_migrate_store(args: argparse.Namespace) -> int:
    """Migrate the workspace block corpus between backends.

    v3.8.12 — implements the documented ``mm migrate-store`` flow
    (`docs/storage-migration.md`). Today's only supported direction is
    markdown -> postgres because that's the one operators actually
    need; markdown <- postgres is a follow-up.

    Steps when --execute:
      1. Load all blocks from the source MarkdownBlockStore.
      2. Ensure the Postgres schema exists (idempotent).
      3. Insert each block via PostgresBlockStore.write_block (which
         is itself an INSERT ... ON CONFLICT DO UPDATE).
      4. Verify SELECT COUNT(*) matches the migrated count.
      5. Write a JSON receipt to memory/migrations/<ts>-<from>-to-<to>.json.

    --dry-run prints the projected counts without writing anything.

    v3.8.13 — ``--with-embeddings`` adds an embedding-backfill pass after
    the row insert. Uses Ollama by default with mxbai-embed-large; the
    embedder model name comes from ``--embed-model`` (default
    ``mxbai-embed-large``). Skipped silently when pgvector is missing
    on the target.
    """
    import datetime
    import time

    from mind_mem.block_store import MarkdownBlockStore

    if args.from_backend != "markdown" or args.to_backend != "postgres":
        print(
            json.dumps(
                {
                    "error": f"unsupported direction: {args.from_backend} -> {args.to_backend}",
                    "supported": ["markdown -> postgres"],
                },
                indent=2,
            )
        )
        return 2
    if not args.dsn:
        print(json.dumps({"error": "--dsn is required for postgres target"}, indent=2))
        return 2
    if not args.execute and not args.dry_run:
        print(json.dumps({"error": "specify --dry-run or --execute"}, indent=2))
        return 2

    try:
        from mind_mem.block_store_postgres import PostgresBlockStore
    except ImportError as exc:
        print(
            json.dumps(
                {
                    "error": "postgres backend requires the [postgres] extra",
                    "install": "pip install 'mind-mem[postgres]'",
                    "detail": str(exc),
                },
                indent=2,
            )
        )
        return 2

    ws = _workspace()
    redacted_dsn = _redact_dsn(args.dsn)

    src = MarkdownBlockStore(ws)
    blocks = src.get_all()
    with_id = [b for b in blocks if b.get("_id")]

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "from_backend": args.from_backend,
                    "to_backend": args.to_backend,
                    "workspace": ws,
                    "dsn": redacted_dsn,
                    "schema": args.schema,
                    "block_count_total": len(blocks),
                    "block_count_migratable": len(with_id),
                    "blocks_skipped_no_id": len(blocks) - len(with_id),
                },
                indent=2,
            )
        )
        return 0

    dst = PostgresBlockStore(args.dsn, schema=args.schema, workspace=ws)
    dst._ensure_schema()

    t0 = time.monotonic()
    written = 0
    errors: list[dict[str, str]] = []
    # Copying an already-governed corpus between backends. The blocks were
    # admitted when they were first written; this records the bulk move itself
    # in the chain so a backend migration is not an unexplained appearance of
    # every block in a new store.
    from .enums import IngestTier
    from .governance_gate import get_gate

    migrate_ids = [str(b.get("_id")) for b in with_id]
    with get_gate(ws).admit_batch(
        action="MIGRATE",
        batch_id=f"migrate-store-{int(t0)}",
        block_ids=migrate_ids,
        content="\n".join(migrate_ids),
        tier=IngestTier.STORE_MIGRATION,
        actor="mm migrate-store",
        metadata={"blocks": len(migrate_ids)},
    ):
        for b in with_id:
            try:
                dst.write_block(b)
                written += 1
            except Exception as exc:
                errors.append({"id": str(b.get("_id")), "error": str(exc)[:200]})
    duration = round(time.monotonic() - t0, 2)

    embedded = 0
    embed_errors: list[dict[str, str]] = []
    if args.with_embeddings:
        if not dst._has_vector:
            embed_errors.append({"id": "*", "error": "pgvector not available on target — skipped"})
        else:
            embed_t0 = time.monotonic()
            for b in with_id:
                bid = str(b.get("_id"))
                content = _extract_embed_text(b)
                if not content:
                    continue
                try:
                    vecs = _embed_via_ollama([content], model=args.embed_model)
                    if not vecs:
                        raise RuntimeError("embedder returned empty list")
                    dst.backfill_embedding(bid, vecs[0])
                    embedded += 1
                except Exception as exc:
                    embed_errors.append({"id": bid, "error": str(exc)[:200]})
            duration += round(time.monotonic() - embed_t0, 2)

    # Verify via the existing pool — keeps connection counts honest and
    # avoids a second psycopg.connect that would bypass the pool's
    # health-check + replay logic.
    from psycopg import sql as _pgsql

    with dst._get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(_pgsql.SQL("SELECT COUNT(*) FROM {s}.blocks").format(s=_pgsql.Identifier(args.schema)))
            target_count = cur.fetchone()[0]

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    receipt = {
        "timestamp": ts,
        "from_backend": args.from_backend,
        "to_backend": args.to_backend,
        "workspace": ws,
        "dsn": redacted_dsn,
        "schema": args.schema,
        "source_block_count": len(blocks),
        "source_blocks_migratable": len(with_id),
        "target_row_count": target_count,
        "rows_written": written,
        "errors": len(errors),
        "duration_seconds": duration,
        "blocks_per_second": round(written / duration, 1) if duration > 0 else None,
        "verified": target_count >= written,
        "embeddings": {
            "requested": bool(args.with_embeddings),
            "available": bool(dst._has_vector) if args.with_embeddings else None,
            "embedder": args.embed_model if args.with_embeddings else None,
            "rows_embedded": embedded,
            "errors": len(embed_errors),
        },
    }
    if errors:
        receipt["error_sample"] = errors[:10]
    if embed_errors:
        receipt["embeddings"]["error_sample"] = embed_errors[:10]

    rec_dir = os.path.join(ws, "memory", "migrations")
    os.makedirs(rec_dir, exist_ok=True)
    rec_path = os.path.join(rec_dir, f"{ts}-{args.from_backend}-to-{args.to_backend}.json")
    with open(rec_path, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    receipt["receipt_path"] = rec_path
    print(json.dumps(receipt, indent=2))
    return 0 if not errors and target_count >= written else 1


def _cmd_install(args: argparse.Namespace) -> int:
    """Install mind-mem config for a single named agent."""
    from mind_mem.hook_installer import install_config

    ws = _workspace()
    try:
        result = install_config(args.agent, ws, dry_run=args.dry_run, force=args.force)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0


def _cmd_lineage_flag(args: argparse.Namespace) -> int:
    """One-shot: add a typed lineage edge then propagate staleness.

    The CLI surface for v3.12.0 Theme C. Equivalent to::

        from mind_mem.block_lineage import add_block_edge
        from mind_mem.lineage_staleness import propagate_lineage_staleness
        add_block_edge(ws, args.src, args.dst, args.kind, weight=args.weight)
        propagate_lineage_staleness(ws, source_id=args.src)
    """
    import json
    import os

    from mind_mem.block_lineage import add_block_edge
    from mind_mem.lineage_staleness import propagate_lineage_staleness

    ws = os.environ.get("MIND_MEM_WORKSPACE", os.getcwd())
    add_block_edge(ws, args.src, args.dst, args.kind, weight=float(args.weight))
    affected = propagate_lineage_staleness(ws, source_id=args.src)

    print(
        json.dumps(
            {
                "ok": True,
                "edge": {"src": args.src, "dst": args.dst, "kind": args.kind, "weight": args.weight},
                "propagated": len(affected),
                "affected_blocks": sorted(affected.keys()),
            },
            indent=2,
        )
    )
    return 0


def _cmd_install_model(args: argparse.Namespace) -> int:
    """Download mind-mem-4b GGUF from HF and import into Ollama.

    Idempotent — safe to re-run. Skips download if file already
    present with matching size; skips Ollama import if tag already
    present (unless --force on the parent command).
    """
    import re
    import shutil
    import subprocess  # nosec B404 — used with absolute paths from shutil.which + list args, never shell=True
    import urllib.parse
    import urllib.request

    hf_repo = "star-ga/mind-mem-4b"

    # Validate args.model: filename only, no path traversal, no URL injection.
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.gguf", args.model):
        print(json.dumps({"error": f"invalid --model {args.model!r}; must match [A-Za-z0-9._-]+\\.gguf"}, indent=2))
        return 1
    # Validate args.name: alphanumerics + : _ . - / — Ollama tag charset.
    if not re.fullmatch(r"[A-Za-z0-9._:/\-]+", args.name):
        print(json.dumps({"error": f"invalid --name {args.name!r}; must match [A-Za-z0-9._:/-]+"}, indent=2))
        return 1
    # Validate args.keep-alive: -1 | <number><unit> (e.g. 30m, 1h, 24h)
    if not re.fullmatch(r"(-1|\d+(s|m|h|d)?)", str(args.keep_alive)):
        print(json.dumps({"error": f"invalid --keep-alive {args.keep_alive!r}"}, indent=2))
        return 1

    gguf_url = f"https://huggingface.co/{hf_repo}/resolve/main/{args.model}"
    # Defense in depth: confirm the URL we built is HTTPS + huggingface.co.
    parsed = urllib.parse.urlparse(gguf_url)
    if parsed.scheme != "https" or parsed.hostname != "huggingface.co":
        print(json.dumps({"error": "internal: refusing to fetch from non-HF URL"}, indent=2))
        return 1
    # Reject control characters in --dest (Modelfile injection: a newline
    # in the path would let the user inject extra `PARAMETER` lines).
    if any(ord(c) < 0x20 for c in args.dest):
        print(json.dumps({"error": "--dest contains control characters"}, indent=2))
        return 1
    dest = os.path.realpath(os.path.expanduser(args.dest))
    # Refuse writes to canonical system paths. We allow $HOME-symlinked-to-/data
    # (common on workstations with a separate SSD for ~/.cache); narrowed
    # /var/* to known system subdirs so macOS $TMPDIR (/var/folders/...) is
    # still usable as a legitimate dest.
    _SYSTEM_PREFIXES = (
        "/etc/",
        "/usr/",
        "/bin/",
        "/sbin/",
        "/lib/",
        "/lib64/",
        "/var/lib/",
        "/var/log/",
        "/var/run/",
        "/var/cache/",
        "/sys/",
        "/proc/",
        "/dev/",
        "/root/",
        "/boot/",
    )
    if any(dest.startswith(p) for p in _SYSTEM_PREFIXES):
        print(json.dumps({"error": f"refusing to write to system path: {dest}"}, indent=2))
        return 1
    # Don't follow a pre-existing symlink at dest (TOCTOU defense).
    if os.path.lexists(dest) and os.path.islink(dest):
        print(json.dumps({"error": f"refusing to overwrite symlink at dest: {dest}"}, indent=2))
        return 1

    output: dict[str, Any] = {
        "model_file": args.model,
        "ollama_tag": args.name,
        "dest": dest,
        "keep_alive": args.keep_alive,
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        output["plan"] = [
            f"would download {gguf_url}  ->  {dest}",
            f"would write Modelfile with FROM {dest}",
            f"would run `ollama create {args.name} -f Modelfile`",
            f"would set OLLAMA_KEEP_ALIVE={args.keep_alive}",
        ]
        print(json.dumps(output, indent=2))
        return 0

    # 1. Check ollama on PATH (graceful skip if absent)
    if not shutil.which("ollama"):
        output["error"] = "ollama not found on PATH"
        output["hint"] = "install ollama from https://ollama.com/download then re-run `mm install-model`"
        print(json.dumps(output, indent=2))
        return 2

    # 2. Download GGUF (skip if dest already correct size).
    # URL is constrained above to https://huggingface.co/<known repo>/<validated filename>;
    # bandit B310 doesn't see the validation but it's enforced.
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    expected_size = None
    req = urllib.request.Request(gguf_url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:  # nosec B310 — URL is parse-validated above (https + huggingface.co only)
            expected_size = int(resp.headers.get("Content-Length") or 0)
    except Exception as exc:
        output["error"] = f"could not query HF for {args.model}: {exc}"
        print(json.dumps(output, indent=2))
        return 3

    if os.path.exists(dest) and expected_size and os.path.getsize(dest) == expected_size:
        output["downloaded"] = False
        output["reason"] = "dest already present with matching size"
    else:
        # Stream into a sibling tmp file then atomic-rename → no partial-write
        # that masquerades as the real GGUF; no symlink-target race; no
        # half-baked file picked up on the next run.
        tmp = dest + ".part"
        try:
            req = urllib.request.Request(gguf_url)
            written = 0
            with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as fh:  # nosec B310 — URL is parse-validated above (https + huggingface.co only)
                while chunk := resp.read(8 * 1024 * 1024):
                    fh.write(chunk)
                    written += len(chunk)
            if expected_size and written != expected_size:
                os.unlink(tmp)
                output["error"] = f"download truncated: got {written} bytes, expected {expected_size}"
                print(json.dumps(output, indent=2))
                return 4
            os.replace(tmp, dest)  # atomic on POSIX
            output["downloaded"] = True
            output["bytes"] = os.path.getsize(dest)
        except Exception as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            output["error"] = f"download failed: {exc}"
            print(json.dumps(output, indent=2))
            return 4

    # 3. Build Modelfile next to the GGUF (idempotent + atomic).
    # Quote the FROM path so a dest containing a space is unambiguous to
    # Ollama's Modelfile parser.
    modelfile = os.path.join(os.path.dirname(dest), "Modelfile")
    modelfile_body = (
        f'FROM "{dest}"\nPARAMETER temperature 0.6\nPARAMETER top_p 0.95\nPARAMETER num_ctx 8192\nPARAMETER stop "<|im_end|>"\n'
    )
    modelfile_tmp = modelfile + ".part"
    with open(modelfile_tmp, "w", encoding="utf-8") as fh:
        fh.write(modelfile_body)
    os.replace(modelfile_tmp, modelfile)  # atomic; no half-file race
    output["modelfile"] = modelfile

    # 4. Ollama import — args.name and modelfile are validated above;
    # we resolve `ollama` to its absolute path and pass argv as a list
    # (never shell=True) so B603/B607 do not apply.
    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        output["error"] = "ollama disappeared from PATH between checks"
        print(json.dumps(output, indent=2))
        return 2
    try:
        result = subprocess.run(  # nosec B603 B607 — argv list w/ absolute path from shutil.which, no shell, validated args
            [ollama_bin, "create", args.name, "-f", modelfile],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
            encoding="utf-8",
            errors="replace",
        )
        output["ollama_create_returncode"] = result.returncode
        if result.returncode != 0:
            output["ollama_stderr"] = result.stderr[-500:]
            print(json.dumps(output, indent=2))
            return 5
    except subprocess.TimeoutExpired:
        output["error"] = "`ollama create` timed out after 180s"
        print(json.dumps(output, indent=2))
        return 6

    # 5. Smoke test (warm the model + keep-alive). Pass a minimal env —
    # don't leak the user's full env (ANTHROPIC_API_KEY, HF_TOKEN, etc.)
    # to the Ollama process which may log it.
    smoke_env = {
        "OLLAMA_KEEP_ALIVE": args.keep_alive,
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", os.path.expanduser("~")),
        # Pass through Ollama-specific env if the user set them
        **{k: v for k, v in os.environ.items() if k.startswith("OLLAMA_")},
    }
    try:
        smoke = subprocess.run(  # nosec B603 B607 — argv list w/ absolute path from shutil.which, no shell, validated args
            [ollama_bin, "run", args.name, "test"],
            input="hi\n",
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=smoke_env,
            encoding="utf-8",
            errors="replace",
        )
        output["smoke_returncode"] = smoke.returncode
        if smoke.returncode == 0:
            output["smoke_response_first_60"] = smoke.stdout.strip()[:60]
    except subprocess.TimeoutExpired:
        output["smoke_response"] = "(timeout — model likely importing in background; run `ollama list` to verify)"

    output["status"] = "ok"
    output["next_steps"] = [
        f"ollama run {args.name}  # test the model",
        "mm status                # confirm mind-mem.json is configured",
    ]
    print(json.dumps(output, indent=2))
    return 0


def _cmd_install_all(args: argparse.Namespace) -> int:
    """Auto-detect installed AI clients and configure all of them."""
    from mind_mem.hook_installer import detect_installed_agents, install_all

    ws = _workspace()
    agents = args.agent or None  # None → auto-detect
    results = install_all(
        ws,
        dry_run=args.dry_run,
        force=args.force,
        agents=agents,
        include_mcp=not getattr(args, "no_mcp", False),
    )
    errored = sum(1 for r in results if "error" in r)
    summary: dict[str, Any] = {
        "workspace": ws,
        "agents": agents if agents is not None else detect_installed_agents(ws),
        "results": results,
        "summary": {
            "written": sum(1 for r in results if r.get("written")),
            "merged": sum(1 for r in results if r.get("merged")),
            "skipped": sum(1 for r in results if r.get("skipped")),
            "errored": errored,
            "total": len(results),
        },
    }
    print(json.dumps(summary, indent=2))
    return 0 if errored == 0 else 1


def _cmd_uninstall_all(args: argparse.Namespace) -> int:
    """Remove only the mind-mem MCP entry from each named or detected client."""
    from mind_mem.hook_installer import detect_installed_agents, uninstall_all

    ws = _workspace()
    agents = args.agent or None  # None → auto-detect
    results = uninstall_all(ws, dry_run=args.dry_run, agents=agents)
    errored = sum(1 for r in results if "error" in r)
    summary: dict[str, Any] = {
        "workspace": ws,
        "agents": agents if agents is not None else detect_installed_agents(ws),
        "results": results,
        "summary": {
            "removed": sum(1 for r in results if r.get("removed")),
            "errored": errored,
            "total": len(results),
        },
    }
    print(json.dumps(summary, indent=2))
    return 0 if errored == 0 else 1


def _cmd_migrate(args: argparse.Namespace) -> int:
    """``mm migrate --maintenance`` — run the v3.2.0 §2.2 layout split now.

    The same migration the apply engine performs on first run, invoked
    ahead of time so an operator can inspect the result before a governed
    apply depends on it. Gated on the same ``v4.maintenance_layout`` flag:
    the point of the gate is that a workspace's on-disk layout does not
    change until its owner opts in, and an explicit command is still a
    layout change.
    """
    from mind_mem.maintenance_migrate import (
        FLAG,
        already_migrated,
        flag_enabled,
        migrate_maintenance,
    )

    ws = _workspace()
    if not flag_enabled(ws):
        print(
            json.dumps(
                {
                    "workspace": ws,
                    "migrated": False,
                    "error": f"v4.{FLAG} is disabled",
                    "enable": f'mind-mem.json: "v4": {{ "{FLAG}": {{ "enabled": true }} }}',
                },
                indent=2,
            )
        )
        return 1

    was_migrated = already_migrated(ws)
    counts = migrate_maintenance(ws, verbose=False)
    print(
        json.dumps(
            {
                "workspace": ws,
                "migrated": True,
                "already_migrated": was_migrated,
                "moved": {"tracked": counts["tracked"], "append-only": counts["append-only"]},
            },
            indent=2,
        )
    )
    return 0


def _cmd_lint(args: argparse.Namespace) -> int:
    """``mm lint`` — deterministic corpus lint; ``--fix`` stages one repair.

    Read-only by default: the lint reports content-addressed findings
    (``LF-xxxxxxxx``) and touches nothing. ``--fix LF-xxxxxxxx`` hands one
    finding to ``lint_autofix``, which stages a governance PROPOSAL and stops
    there — the block of record changes only when a human runs
    ``approve_apply``. There is deliberately no ``--fix-all`` and no direct
    write: the whole point of the finding id is that a person names the one
    repair they reviewed.

    Gated on ``v4.lint``, probed quietly (:func:`mind_mem.lint.flag_enabled`)
    so that asking the question emits nothing when the answer is no.

    Exit codes:
        0  clean (no findings), or a repair was staged
        1  findings reported, the flag is off, or the repair was refused
    """
    from mind_mem.lint import LintError, flag_enabled, lint
    from mind_mem.lint_autofix import LintAutofixError, lint_autofix

    ws = _workspace()
    if not flag_enabled(ws):
        print(
            json.dumps(
                {
                    "workspace": ws,
                    "error": "v4.lint is disabled",
                    "enable": 'mind-mem.json: "v4": { "lint": { "enabled": true } }',
                },
                indent=2,
            )
        )
        return 1

    if args.fix:
        try:
            proposal_id = lint_autofix(ws, args.fix)
        except (LintAutofixError, LintError) as exc:
            print(json.dumps({"workspace": ws, "finding_id": args.fix, "error": str(exc)}, indent=2))
            return 1
        print(
            json.dumps(
                {
                    "workspace": ws,
                    "finding_id": args.fix,
                    "staged": proposal_id,
                    "next_step": f"Review it, then apply with approve_apply {proposal_id} (nothing has changed yet).",
                },
                indent=2,
            )
        )
        return 0

    try:
        findings = lint(ws)
    except LintError as exc:
        print(json.dumps({"workspace": ws, "error": str(exc)}, indent=2))
        return 1

    print(
        json.dumps(
            {
                "workspace": ws,
                "count": len(findings),
                "autofixable": sum(1 for f in findings if f.autofixable),
                "findings": [f.as_dict() for f in findings],
            },
            indent=2,
        )
    )
    return 1 if findings else 0


def _cmd_detect(args: argparse.Namespace) -> int:
    """List AI clients detected on the current machine."""
    from mind_mem.hook_installer import AGENT_REGISTRY, detect_installed_agents

    ws = _workspace()
    detected = detect_installed_agents(ws)
    out = {
        "workspace": ws,
        "detected": detected,
        "details": {
            name: {
                "description": AGENT_REGISTRY[name].description,
                "config_path": AGENT_REGISTRY[name].expand_path(ws),
                "mcp_config_path": AGENT_REGISTRY[name].expand_mcp_path(ws) if AGENT_REGISTRY[name].mcp_fmt else None,
                "mcp": "auto" if AGENT_REGISTRY[name].mcp_fmt else ("manual" if AGENT_REGISTRY[name].manual else "none"),
            }
            for name in detected
        },
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_kinds_backfill(args: argparse.Namespace) -> int:
    """Build the v4 kind index for the workspace (``mm kinds backfill``).

    The consumer for ``v4.block_kinds``' write surface and, in the
    architect-mandated dependency order behind their own flags, for
    ``v4.kind_summaries``, ``v4.embedding_pipeline`` and
    ``v4.hnsw_kind_index``. Everything it writes lands in the v4 side store
    ``<workspace>/index.db``; the corpus is only ever read, and only the
    ADMITTED subset of it (see :mod:`mind_mem.v4.kind_backfill`).
    """
    from mind_mem.v4.feature_flags import FeatureDisabledError
    from mind_mem.v4.kind_backfill import backfill

    try:
        result = backfill(_workspace())
    except FeatureDisabledError as exc:
        print(f"mm kinds backfill: {exc}", file=sys.stderr)
        return 64
    print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_kinds_list(args: argparse.Namespace) -> int:
    """List block ids carrying a kind (``mm kinds list --kind entity``).

    Reads ``blocks.kind`` — the column ``mm kinds backfill`` populates — so an
    empty answer on a workspace that was never backfilled is the documented
    fallback, not a lookup failure. The message says which of the two it is.

    The ids are re-checked against the LIVE corpus before printing. The index
    is admission-filtered when it is WRITTEN and pruned on every re-run, but
    between two runs it is a cache, and a cache goes stale fail-open: a block
    quarantined an hour ago is still in the column until the next backfill.
    ``withheld`` reports how many that was, so a drifting index is visible
    rather than silent.
    """
    from mind_mem.admissibility import admissible
    from mind_mem.storage import iter_blocks
    from mind_mem.v4.block_kinds import BlockKind, get_block_kind_tags, list_blocks_by_kind
    from mind_mem.v4.feature_flags import FeatureDisabledError

    try:
        kind = BlockKind(args.kind)
    except ValueError:
        valid = sorted(k.value for k in BlockKind)
        print(f"mm kinds list: unknown kind {args.kind!r}; valid kinds: {valid}", file=sys.stderr)
        return 64
    ws = _workspace()
    try:
        indexed = list_blocks_by_kind(ws, kind, limit=args.limit)
        servable = admissible(iter_blocks(ws, active_only=False))
        ids = [bid for bid in indexed if bid in servable]
        payload = {
            "kind": kind.value,
            "count": len(ids),
            "withheld": len(indexed) - len(ids),
            "block_ids": ids,
            "tags": {bid: sorted(k.value for k in get_block_kind_tags(ws, bid)) for bid in ids},
        }
    except FeatureDisabledError as exc:
        print(f"mm kinds list: {exc}", file=sys.stderr)
        return 64
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_vault_write(args: argparse.Namespace) -> int:
    from mind_mem.agent_bridge import VaultBlock, VaultBridge

    bridge = VaultBridge(vault_root=args.vault_root)
    block = VaultBlock(
        relative_path=args.relative_path,
        block_id=args.id,
        block_type=args.type,
        title=args.title or args.id,
        body=args.body,
    )
    target = bridge.write(block, overwrite=args.overwrite)
    print(json.dumps({"written": target}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Migration importers (roadmap Group G) — local file + directory subset
# ---------------------------------------------------------------------------

# ``mm import --from`` choices. Literal (not imported from
# ``mind_mem.importers``) so building the parser stays import-light; the
# lockstep with ``importers.ALL_SYSTEMS`` is test-enforced. The deferred
# endpoint-backed systems are listed on purpose — accepting them here is
# what lets ``_cmd_import`` refuse them with an explicit message instead
# of an opaque argparse choice error.
_IMPORT_SYSTEM_CHOICES: tuple[str, ...] = (
    "agentmem",
    "chatjson",
    "chroma",
    "letta",
    "markdown",
    "mem0",
    "pinecone",
    "qdrant",
    "weaviate",
)

# Flag-gated importers: a slug the parser offers only while its v4 flag is
# ON. Literal for the same reason as _IMPORT_SYSTEM_CHOICES (parser build
# stays import-light — reaching ``mind_mem.importers`` here would cost ~10 ms
# on every ``mm`` invocation); the lockstep with
# ``importers.GATED_SYSTEMS`` is test-enforced.
_IMPORT_GATED_CHOICES: dict[str, str] = {"okf": "core_export"}

# Exit codes for ``mm import`` (documented in the subcommand help).
IMPORT_EXIT_UNSUPPORTED = 2
IMPORT_EXIT_BAD_DUMP = 3


def _import_system_choices() -> tuple[str, ...]:
    """``--from`` choices: the fixed set, plus any gated slug whose flag is ON.

    With every gate OFF this returns :data:`_IMPORT_SYSTEM_CHOICES`
    unchanged, so ``mm import --help`` and the argparse choice error are
    byte-identical to a build without the gated importer. The probe is
    ``is_enabled_quiet``: a flag lookup that decides whether to OFFER a
    feature must not log on a malformed config, or a flag-off run becomes
    observably different from one that never had the feature.
    """
    from mind_mem.v4.feature_flags import is_enabled_quiet

    enabled = tuple(sorted(slug for slug, flag in _IMPORT_GATED_CHOICES.items() if is_enabled_quiet(flag)))
    return _IMPORT_SYSTEM_CHOICES + enabled


def _cmd_import(args: argparse.Namespace) -> int:
    """``mm import --from <system> <path>``.

    Pinecone and Weaviate remain deferred. Qdrant is available only with the
    explicit endpoint/collection options; it still lands through the normal
    quarantined importer.
    """
    from mind_mem.importers import ImporterError, UnsupportedSystemError, run_import

    local_systems = {"agentmem", "chatjson", "chroma", "letta", "markdown", "mem0"}
    if args.source_system in local_systems:
        qdrant_args = (
            ("endpoint", args.endpoint),
            ("collection", args.collection),
            ("api-key-env", args.api_key_env),
            ("text-field", args.text_field),
            ("page-size", args.page_size),
            ("max-pages", args.max_pages),
            ("max-records", args.max_records),
            ("max-response-bytes", args.max_response_bytes),
            ("max-total-response-bytes", args.max_total_response_bytes),
            ("timeout", args.timeout),
        )
        supplied = [f"--{name}" for name, value in qdrant_args if value is not None]
        if supplied:
            print(
                "mm import: Qdrant endpoint options are only valid with --from qdrant: " + ", ".join(supplied),
                file=sys.stderr,
            )
            return IMPORT_EXIT_BAD_DUMP

    def qdrant_default(value: Any, default: Any) -> Any:
        return default if value is None else value

    try:
        result = run_import(
            _workspace(),
            args.source_system,
            args.path or "",
            dedup_near=args.dedup_near,
            dedup_threshold=args.dedup_threshold,
            link_edges=args.link_edges,
            dry_run=args.dry_run,
            chunk_documents=args.chunk_documents,
            endpoint=args.endpoint,
            collection=args.collection,
            api_key_env=args.api_key_env,
            qdrant_text_field=qdrant_default(args.text_field, "text"),
            qdrant_page_size=qdrant_default(args.page_size, 100),
            qdrant_max_pages=qdrant_default(args.max_pages, 1000),
            qdrant_max_records=qdrant_default(args.max_records, 100000),
            qdrant_max_response_bytes=qdrant_default(args.max_response_bytes, 8 * 1024 * 1024),
            qdrant_max_total_response_bytes=qdrant_default(args.max_total_response_bytes, 64 * 1024 * 1024),
            qdrant_timeout=qdrant_default(args.timeout, 30.0),
        )
    except UnsupportedSystemError as exc:
        print(f"mm import: {exc}", file=sys.stderr)
        return IMPORT_EXIT_UNSUPPORTED
    except ImporterError as exc:
        # Covers ImportParseError (unreadable / malformed dump) and any
        # other importer-level failure.
        print(f"mm import: {exc}", file=sys.stderr)
        return IMPORT_EXIT_BAD_DUMP

    print(json.dumps(result.as_dict(), indent=2))
    return 0


# ---------------------------------------------------------------------------
# Debug visualization subcommands (v3.2.0)
# ---------------------------------------------------------------------------

# ANSI colour codes — used only when stdout is a TTY
_C_RESET = "\033[0m"
_C_BOLD = "\033[1m"
_C_DIM = "\033[2m"
_C_GREEN = "\033[32m"
_C_YELLOW = "\033[33m"
_C_CYAN = "\033[36m"
_C_RED = "\033[31m"

_INSPECT_FIXED_FIELDS = ("_id", "Statement", "Status", "Date", "Tags")
_INSPECT_SKIP = frozenset({"_source_file", "_line_number", "_raw"})


def _use_color() -> bool:
    return sys.stdout.isatty()


def _c(text: str, *codes: str) -> str:
    if not _use_color():
        return text
    return "".join(codes) + text + _C_RESET


def _build_provenance(workspace: str, block_id: str) -> dict[str, Any]:
    """Gather edges + causal chains for a block from the CausalGraph."""
    from mind_mem.causal_graph import CausalGraph

    graph = CausalGraph(workspace)
    deps = [e.to_dict() for e in graph.dependencies(block_id)]
    chains = graph.causal_chain(block_id, max_depth=3)
    contradiction_types = {"contradicts", "supersedes"}
    all_edges = deps + [e.to_dict() for e in graph.dependents(block_id)]
    contradictions = [e for e in all_edges if e.get("edge_type") in contradiction_types]
    return {
        "block_id": block_id,
        "dependencies": deps,
        "causal_chains": chains,
        "contradictions": contradictions,
    }


def _render_inspect_text(block: dict[str, Any], provenance: dict[str, Any]) -> str:
    lines: list[str] = []
    block_id = block.get("_id", "?")
    lines.append(_c(f"Block: {block_id}", _C_BOLD, _C_CYAN))
    lines.append(_c("─" * 60, _C_DIM))
    for key in _INSPECT_FIXED_FIELDS:
        if key in block and key not in _INSPECT_SKIP:
            lines.append(f"{_c(f'  {key}:', _C_BOLD)} {block[key]}")
    remaining = sorted(k for k in block if k not in _INSPECT_FIXED_FIELDS and k not in _INSPECT_SKIP)
    for key in remaining:
        lines.append(f"{_c(f'  {key}:', _C_DIM)} {block[key]}")

    lines.append("")
    lines.append(_c("Provenance", _C_BOLD, _C_YELLOW))
    lines.append(_c("─" * 60, _C_DIM))
    deps = provenance.get("dependencies", [])
    if deps:
        lines.append(_c("  Direct dependencies:", _C_BOLD))
        for edge in deps:
            tid = edge["target_id"]
            etype = edge["edge_type"]
            w = edge.get("weight", 1.0)
            lines.append(f"  {_c(f'→ {tid}', _C_GREEN)}  [{etype}]  weight={w:.2f}")
    else:
        lines.append(_c("  No direct dependencies.", _C_DIM))

    chains = provenance.get("causal_chains", [])
    if chains:
        lines.append(_c("  Causal chains (depth ≤ 3):", _C_BOLD))
        for chain in chains:
            lines.append("    " + _c(" → ", _C_DIM).join(chain))

    contradictions = provenance.get("contradictions", [])
    if contradictions:
        lines.append(_c("  Contradictions / supersessions:", _C_BOLD))
        for edge in contradictions:
            lines.append(f"  {_c(edge['source_id'], _C_RED)} [{edge['edge_type']}] {_c(edge['target_id'], _C_RED)}")
    return "\n".join(lines)


def _cmd_inspect(args: argparse.Namespace) -> int:
    ws = _workspace()
    from mind_mem.block_store import MarkdownBlockStore

    store = MarkdownBlockStore(ws)
    block = store.get_by_id(args.block_id)
    if block is None:
        print(json.dumps({"error": f"Block not found: {args.block_id}"}, indent=2), file=sys.stderr)
        return 1

    provenance = _build_provenance(ws, args.block_id)
    fmt = getattr(args, "format", "text") or "text"
    if fmt == "json":
        print(json.dumps({"block": block, "provenance": provenance}, indent=2, default=str))
    else:
        print(_render_inspect_text(block, provenance))
    return 0


# ── mm explain ────────────────────────────────────────────────────────────────


def _stage_bar(stages_hit: list[bool]) -> str:
    if _use_color():
        symbols = [_c("◉", _C_GREEN) if s else _c("◯", _C_DIM) for s in stages_hit]
    else:
        symbols = [f"[{'x' if s else ' '}]" for s in stages_hit]
    return " ".join(symbols)


def _cmd_explain(args: argparse.Namespace) -> int:
    ws = _workspace()
    limit = getattr(args, "limit", 10) or 10
    backend = getattr(args, "backend", "auto") or "auto"

    if backend == "hybrid":
        try:
            from mind_mem.hybrid_recall import HybridBackend

            cfg: dict[str, Any] = {}
            cfg_path = os.path.join(ws, "mind-mem.json")
            if os.path.isfile(cfg_path):
                with open(cfg_path, encoding="utf-8") as fh:
                    cfg = json.load(fh).get("recall", {})
            # HybridBackend.search is (query, workspace, ...) -- these were
            # swapped, and the call sits inside a bare `except Exception`
            # that falls back to plain recall, so the hybrid leg failed
            # SILENTLY and degraded with no signal to the operator.
            results = HybridBackend(cfg).search(args.query, ws, limit=limit)
        except Exception:
            from mind_mem.recall import recall as _recall

            results = _recall(ws, args.query, limit=limit)
    else:
        from mind_mem.recall import recall as _recall

        results = _recall(ws, args.query, limit=limit)

    trace_rows: list[dict[str, Any]] = []
    for rank, r in enumerate(results, 1):
        bm25 = r.get("score", r.get("bm25_score", 0.0))
        vec = r.get("vector_score", r.get("embed_score"))
        rrf = r.get("rrf_score")
        rerank = r.get("rerank_score", r.get("ce_score"))
        trace_rows.append(
            {
                "rank": rank,
                "block_id": r.get("_id", "?"),
                "bm25": round(float(bm25), 4),
                "vector": round(float(vec), 4) if vec is not None else None,
                "rrf": round(float(rrf), 4) if rrf is not None else None,
                "rerank": round(float(rerank), 4) if rerank is not None else None,
                "stages_hit": [True, vec is not None, rrf is not None, rerank is not None],
            }
        )

    from mind_mem.retrieval_graph import retrieval_diagnostics

    diag = retrieval_diagnostics(ws, last_n=20)

    fmt = getattr(args, "format", "text") or "text"
    if fmt == "json":
        print(json.dumps({"query": args.query, "results": trace_rows, "diagnostics": diag}, indent=2, default=str))
        return 0

    print(_c(f"Retrieval trace: {args.query!r}", _C_BOLD, _C_CYAN))
    print(_c("─" * 70, _C_DIM))
    header = f"  {'#':>4}  {'BLOCK':20}  {'BM25':>7}  {'VEC':>7}  {'RRF':>7}  {'RERANK':>7}  STAGES"
    print(_c(header, _C_BOLD))
    print(_c("─" * 70, _C_DIM))
    for row in trace_rows:
        bm25_s = f"{row['bm25']:7.4f}"
        vec_s = f"{row['vector']:7.4f}" if row["vector"] is not None else "      -"
        rrf_s = f"{row['rrf']:7.4f}" if row["rrf"] is not None else "      -"
        rer_s = f"{row['rerank']:7.4f}" if row["rerank"] is not None else "      -"
        bid = str(row["block_id"])[:20]
        print(f"  {row['rank']:>4}  {bid:20}  {bm25_s}  {vec_s}  {rrf_s}  {rer_s}  {_stage_bar(row['stages_hit'])}")

    print()
    print(_c("Diagnostics summary", _C_BOLD, _C_YELLOW))
    intent_dist = diag.get("intent_distribution", {})
    if intent_dist:
        top_intent = max(intent_dist, key=lambda k: intent_dist[k])
        print(f"  Intent: {_c(top_intent, _C_CYAN)} ({intent_dist[top_intent]} recent queries)")
    for stage, rate in sorted(diag.get("stage_rejection_rates", {}).items()):
        print(f"  {stage}: {rate:.1%} rejected")
    return 0


# ── mm trace ─────────────────────────────────────────────────────────────────

_TRACE_HEADER = "TIME              TOOL                           DURATION  STATUS  SIZE"


def _parse_log_lines(lines: list[str], *, tool_filter: Optional[str] = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if entry.get("event") != "mcp_tool_call":
            continue
        data = entry.get("data") or {}
        tool = data.get("tool") or entry.get("tool") or "?"
        if tool_filter and tool != tool_filter:
            continue
        rows.append(
            {
                "time": entry.get("ts", ""),
                "tool": str(tool),
                "duration_ms": data.get("duration_ms", data.get("latency_ms")),
                "success": data.get("success", True),
                "result_size": data.get("result_size"),
            }
        )
    return rows


def _render_trace_rows(rows: list[dict[str, Any]]) -> None:
    print(_c(_TRACE_HEADER, _C_BOLD))
    print(_c("─" * 70, _C_DIM))
    for r in rows:
        ts = str(r["time"])[:16]
        tool = str(r["tool"])[:29]
        dur = f"{int(r['duration_ms']):>6}ms" if r["duration_ms"] is not None else "      ?"
        size = str(r["result_size"]) if r["result_size"] is not None else "-"
        ok = r.get("success", True)
        status_str = _c("OK   ", _C_GREEN) if ok else _c("ERROR", _C_RED)
        print(f"{ts:16}  {tool:29}  {dur}  {status_str}  {size}")


def _cmd_trace(args: argparse.Namespace) -> int:
    last_n = getattr(args, "last", 20) or 20
    tool_filter: Optional[str] = getattr(args, "tool", None)
    live = getattr(args, "live", False)

    if live:
        log_file = os.environ.get("MIND_MEM_LOG_FILE", "")
        if log_file and os.path.isfile(log_file):
            import subprocess  # nosec B404 — subprocess is used with a fixed argument list

            proc = subprocess.Popen(
                ["tail", "-f", "-n", str(last_n), log_file], stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"
            )  # nosec B603 B607 — fixed arg list; log_file is from MIND_MEM_LOG_FILE env var (operator-controlled), validated isfile above; shell=False (default)
            try:
                for line in proc.stdout:  # type: ignore[union-attr]
                    rows = _parse_log_lines([line], tool_filter=tool_filter)
                    if rows:
                        _render_trace_rows(rows)
                        sys.stdout.flush()
            except KeyboardInterrupt:
                proc.terminate()
        else:
            import select

            while True:
                try:
                    ready, _, _ = select.select([sys.stdin], [], [], 0.5)
                    if ready:
                        line = sys.stdin.readline()
                        if not line:
                            break
                        rows = _parse_log_lines([line], tool_filter=tool_filter)
                        if rows:
                            _render_trace_rows(rows)
                            sys.stdout.flush()
                except KeyboardInterrupt:
                    break
        return 0

    log_file = os.environ.get("MIND_MEM_LOG_FILE", "")
    if log_file and os.path.isfile(log_file):
        with open(log_file, encoding="utf-8", errors="replace") as fh:
            all_lines = fh.readlines()
    elif not sys.stdin.isatty():
        all_lines = sys.stdin.readlines()
    else:
        all_lines = []

    rows = _parse_log_lines(all_lines, tool_filter=tool_filter)
    rows = rows[-last_n:]
    if not rows:
        print(_c("No mcp_tool_call log entries found.", _C_DIM))
        return 0
    _render_trace_rows(rows)
    return 0


# ---------------------------------------------------------------------------
# skill subcommands
# ---------------------------------------------------------------------------


def _cmd_skill_list(args: argparse.Namespace) -> int:
    from mind_mem.skill_opt.adapters import discover_all
    from mind_mem.skill_opt.config import load_config

    cfg = load_config(_workspace())
    specs = discover_all(cfg.resolve_sources())
    rows = [s.as_dict() for s in specs]
    print(json.dumps(rows, indent=2))
    return 0


def _cmd_skill_test(args: argparse.Namespace) -> int:
    import asyncio

    from mind_mem.skill_opt.adapters import discover_all
    from mind_mem.skill_opt.config import load_config
    from mind_mem.skill_opt.fleet_bridge import FleetBridge
    from mind_mem.skill_opt.test_runner import generate_test_cases, run_tests

    cfg = load_config(_workspace())
    specs = discover_all(cfg.resolve_sources())
    spec = next((s for s in specs if s.skill_id == args.skill_id), None)
    if spec is None:
        print(json.dumps({"error": f"Skill not found: {args.skill_id}"}))
        return 1
    fleet = FleetBridge(models=cfg.fleet_models.get("test_execution"))

    async def _run() -> list[dict[str, Any]]:
        cases = await generate_test_cases(spec, fleet, count=cfg.test_cases_per_skill)
        results = await run_tests(spec, cases, fleet)
        return [r.as_dict() for r in results]

    out = asyncio.run(_run())
    print(json.dumps(out, indent=2))
    return 0


def _cmd_skill_analyze(args: argparse.Namespace) -> int:
    import asyncio

    from mind_mem.skill_opt.adapters import discover_all
    from mind_mem.skill_opt.analyzer import aggregate_analysis, analyze_skill
    from mind_mem.skill_opt.config import load_config
    from mind_mem.skill_opt.fleet_bridge import FleetBridge
    from mind_mem.skill_opt.test_runner import generate_test_cases, run_tests

    cfg = load_config(_workspace())
    specs = discover_all(cfg.resolve_sources())
    spec = next((s for s in specs if s.skill_id == args.skill_id), None)
    if spec is None:
        print(json.dumps({"error": f"Skill not found: {args.skill_id}"}))
        return 1
    fleet = FleetBridge()

    async def _run() -> dict[str, Any]:
        cases = await generate_test_cases(spec, fleet, count=cfg.test_cases_per_skill)
        results = await run_tests(spec, cases, fleet)
        critiques = await analyze_skill(spec, results, fleet, min_critics=cfg.min_critics)
        return aggregate_analysis(critiques)

    out = asyncio.run(_run())
    print(json.dumps(out, indent=2))
    return 0


def _cmd_skill_optimize(args: argparse.Namespace) -> int:
    import asyncio
    import uuid

    from mind_mem.skill_opt.adapters import discover_all
    from mind_mem.skill_opt.analyzer import aggregate_analysis, analyze_skill
    from mind_mem.skill_opt.config import load_config
    from mind_mem.skill_opt.fleet_bridge import FleetBridge
    from mind_mem.skill_opt.history import HistoryStore
    from mind_mem.skill_opt.mutator import propose_mutations
    from mind_mem.skill_opt.test_runner import generate_test_cases, run_tests
    from mind_mem.skill_opt.validator import submit_to_governance, validate_mutation

    cfg = load_config(_workspace())
    specs = discover_all(cfg.resolve_sources())
    spec = next((s for s in specs if s.skill_id == args.skill_id), None)
    if spec is None:
        print(json.dumps({"error": f"Skill not found: {args.skill_id}"}))
        return 1
    fleet = FleetBridge()
    ws = cfg.governance_workspace or _workspace()
    db_path = os.path.join(ws, cfg.history_db_path)
    store = HistoryStore(db_path)
    run_id = f"R-{uuid.uuid4().hex[:12]}"

    async def _run() -> dict[str, Any]:
        store.start_run(run_id, spec.skill_id, spec.content_hash, cfg.as_dict())
        cases = await generate_test_cases(spec, fleet, count=cfg.test_cases_per_skill)
        results = await run_tests(spec, cases, fleet)
        critiques = await analyze_skill(spec, results, fleet, min_critics=cfg.min_critics)
        analysis = aggregate_analysis(critiques)
        mutations = await propose_mutations(spec, analysis, fleet, max_mutations=cfg.max_mutations_per_run)

        best_mutation = None
        best_validation = None
        for m in mutations:
            v = await validate_mutation(spec, m, cases, fleet, cfg)
            store.store_mutation(
                run_id,
                m.mutation_id,
                spec.skill_id,
                m.proposed_content,
                m.rationale,
                v.score_before,
                v.score_after,
            )
            if v.accepted and (best_validation is None or v.score_after > best_validation.score_after):
                best_mutation = m
                best_validation = v

        result: dict[str, Any] = {
            "run_id": run_id,
            "skill_id": spec.skill_id,
            "score_before": analysis.get("consensus_score", 0.0),
            "mutations_proposed": len(mutations),
            "best_accepted": None,
        }

        if best_mutation and best_validation:
            signal_id = submit_to_governance(best_mutation, best_validation, ws)
            store.update_mutation_status(best_mutation.mutation_id, "validated", signal_id)
            store.complete_run(run_id, "completed", best_validation.score_before, best_validation.score_after, True)
            result["best_accepted"] = {
                "mutation_id": best_mutation.mutation_id,
                "score_after": best_validation.score_after,
                "governance_signal": signal_id,
            }
        else:
            store.complete_run(run_id, "completed", analysis.get("consensus_score", 0.0), analysis.get("consensus_score", 0.0), False)
            result["best_accepted"] = None

        return result

    out = asyncio.run(_run())
    store.close()
    print(json.dumps(out, indent=2))
    return 0


def _cmd_skill_history(args: argparse.Namespace) -> int:
    from mind_mem.skill_opt.config import load_config
    from mind_mem.skill_opt.history import HistoryStore

    cfg = load_config(_workspace())
    ws = cfg.governance_workspace or _workspace()
    db_path = os.path.join(ws, cfg.history_db_path)
    store = HistoryStore(db_path)
    rows = store.get_run_history(args.skill_id, limit=args.limit)
    store.close()
    print(json.dumps(rows, indent=2, default=str))
    return 0


def _cmd_skill_score(args: argparse.Namespace) -> int:
    from mind_mem.skill_opt.config import load_config
    from mind_mem.skill_opt.history import HistoryStore

    cfg = load_config(_workspace())
    ws = cfg.governance_workspace or _workspace()
    db_path = os.path.join(ws, cfg.history_db_path)
    store = HistoryStore(db_path)
    score = store.get_latest_score(args.skill_id)
    store.close()
    print(json.dumps({"skill_id": args.skill_id, "latest_score": score}))
    return 0


def _cmd_skill_install(args: argparse.Namespace) -> int:
    """Copy the bundled ``mind-mem`` skill (CLI user manual) into an agent's skills dir."""
    from mind_mem.skill_bundle import install_skill

    report = install_skill(args.target, force=args.force, dry_run=args.dry_run)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] in ("installed", "up_to_date", "would_install") else 1


# ---------------------------------------------------------------------------
# serve subcommand
# ---------------------------------------------------------------------------


#: Passphrase for a TLS private key, read from the environment rather than
#: taken as a flag: an argv value is visible to every process on the box.
TLS_KEY_PASSWORD_ENV = "MIND_MEM_TLS_KEYFILE_PASSWORD"


def _tls_keyfile_password() -> str | None:
    """Return the configured TLS key passphrase, or None."""
    return os.environ.get(TLS_KEY_PASSWORD_ENV) or None


def _cmd_serve(args: argparse.Namespace) -> int:
    from mind_mem.api.rest import run

    run(
        host=args.host,
        port=args.port,
        workspace=_workspace(),
        allow_unauthenticated_localhost=args.allow_unauthenticated_localhost,
        tls_certfile=args.tls_certfile,
        tls_keyfile=args.tls_keyfile,
        tls_keyfile_password=_tls_keyfile_password(),
        tls_client_ca=args.tls_client_ca,
    )
    return 0


def _cmd_http_serve(args: argparse.Namespace) -> int:
    """Launch the v3.9 stdlib HTTP transport. Blocks until SIGINT."""
    from mind_mem.http_transport import serve_http

    ws = _workspace()
    scheme = "https" if args.tls_certfile else "http"
    print(f"mind-mem http-serve: workspace={ws} bind={scheme}://{args.host}:{args.port}")
    thread, stop = serve_http(
        workspace=ws,
        host=args.host,
        port=args.port,
        allow_unauthenticated_localhost=args.allow_unauthenticated_localhost,
        tls_certfile=args.tls_certfile,
        tls_keyfile=args.tls_keyfile,
        tls_keyfile_password=_tls_keyfile_password(),
        tls_client_ca=args.tls_client_ca,
    )
    try:
        thread.join()
    except KeyboardInterrupt:
        print("\nshutting down ...")
        stop()
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    """Launch the read-only local memory/graph viewer."""
    from mind_mem.viewer import serve

    try:
        serve(_workspace(), args.host, args.port, args.agent_id)
    except ValueError as exc:
        print(f"mm view: {exc}", file=sys.stderr)
        return 64
    return 0


def _cmd_daemon(args: argparse.Namespace) -> int:
    """Launch the v3.9 background daemon (auto-scheduled jobs). Blocks."""
    from mind_mem.daemon import run_daemon

    return run_daemon(_workspace(), dry_run=args.dry_run, once=args.once)


def _cmd_graph_backfill(args: argparse.Namespace) -> int:
    """Corpus → knowledge-graph backfill (yield measurement built in)."""
    from mind_mem.graph_ingest import (
        approve_relation_signals,
        attach_source_excerpts,
        backfill,
        pending_relation_signals,
        schema_report,
        stale_schema_blocks,
    )
    from mind_mem.usage_meter import CAP_EXIT_CODE, DailyTokenCapExceeded

    ws = _workspace()

    if args.schema:
        report = schema_report(ws)
        if args.json:
            import json as _json

            print(_json.dumps(report, indent=2))
            return 0
        print(f"graph schema  : {report['current']}")
        for key, value in report["components"].items():
            print(f"  {key:<24}: {value}")
        print("  edges by schema id:")
        if report["versions"]:
            for version, count in report["versions"].items():
                print(f"    {version or '(unstamped)':<20} {count}")
        else:
            print("    (no edges)")
        print(f"  stale edges             : {report['stale_edges']}")
        print(f"  blocks to re-extract    : {len(report['stale_blocks'])} (run `mm graph-backfill --reextract-stale`)")
        return 0

    if args.approve:
        report = approve_relation_signals(ws, args.approve)
        for sig_id in report["applied"]:
            print(f"applied  {sig_id}")
        for sig_id, reason in report["errors"].items():
            print(f"ERROR    {sig_id}: {reason}")
        return 0 if not report["errors"] else 1

    if args.list_pending:
        # HITL review surface: show a bounded source-block excerpt next
        # to each pending relation so the operator can check the claim
        # against the text before --approve.
        pending = attach_source_excerpts(ws, pending_relation_signals(ws))
        if args.json:
            import json as _json

            print(_json.dumps(pending, indent=2))
            return 0
        for rel in pending:
            print(
                f"{rel['signal_id']}  {rel['subject']} {rel['predicate']} {rel['object']}  "
                f"(from {rel['source_block_id']}, confidence {rel['confidence']:g})"
            )
            excerpt = rel.get("source_excerpt", "")
            print(f"    source: {excerpt}" if excerpt else "    source: (block not found in corpus)")
        print(f"{len(pending)} pending relation signal(s)")
        return 0

    dry_run = not args.write
    # None means "no restriction"; an empty list means "restrict to
    # nothing". A graph already on the current schema must therefore scan
    # zero blocks under --reextract-stale, not silently fall back to the
    # whole corpus.
    restrict = stale_schema_blocks(ws) if args.reextract_stale else None
    try:
        report = backfill(
            ws,
            limit=args.limit,
            offset=args.offset,
            dry_run=dry_run,
            restrict_to_blocks=restrict,
        )
    except DailyTokenCapExceeded as exc:
        # Fail closed: the extraction model calls this run needs are refused
        # because the workspace's daily token cap is spent. Nothing is
        # written and no partial report is printed -- a truncated backfill
        # reported as a backfill is exactly the silent degradation the cap
        # exists to prevent.
        print(f"mm graph-backfill: refused — {exc}", file=sys.stderr)
        return CAP_EXIT_CODE
    if args.json:
        import json as _json

        print(_json.dumps(report, indent=2))
        return 0
    mode = "DRY RUN (no writes)" if dry_run else "write mode (signals staged for review)"
    print(f"graph-backfill — {mode}")
    print(f"  schema version       : {report['schema_version']}")
    if report["restricted_to_blocks"] is not None:
        print(f"  re-extract targets   : {report['restricted_to_blocks']} block(s) with stale-schema edges")
    print(f"  blocks scanned       : {report['blocks_scanned']}")
    print(f"  blocks with edges    : {report['blocks_with_edges']}")
    print(f"  edges extracted      : {report['edges_extracted']}")
    print(f"  edges per block      : {report['edges_per_block']:.3f}")
    print(f"  dropped (invalid)    : {report['edges_dropped_invalid']}")
    print("  predicate histogram  :")
    if report["predicate_histogram"]:
        for pred, count in report["predicate_histogram"].items():
            print(f"    {pred:<16} {count}")
    else:
        print("    (none)")
    if not dry_run:
        print(f"  signals staged       : {report['signals_written']} (approve with `mm graph-backfill --approve SIG-...`)")
    return 0


def _cmd_graph_answer(args: argparse.Namespace) -> int:
    """Answer about an entity using ONLY the governed edges, with citations."""
    import os as _os

    from mind_mem.edge_grounded_answer import answer, corpus_block_ids
    from mind_mem.knowledge_graph import KnowledgeGraph, default_db_path

    ws = _workspace()
    db_path = default_db_path(ws)
    if not _os.path.isfile(db_path):
        # An absent graph is a gap, not a crash -- and opening the store
        # here would CREATE the database as a side effect of a question.
        print(f"no knowledge graph at {db_path}; run `mm graph-backfill --write` first")
        return 1
    kg = KnowledgeGraph(db_path)
    try:
        result = answer(
            kg,
            args.entity,
            hops=args.hops,
            predicates=args.predicate or None,
            direction=args.direction,
            max_triples=args.max_triples,
            include_expired=args.include_expired,
            as_of=args.as_of or None,
            known_block_ids=corpus_block_ids(ws),
            semantic_required=getattr(args, "semantic_required", False),
        )
        context = result.context
    finally:
        kg.close()

    if args.json:
        import json as _json

        print(_json.dumps(result.as_dict(), indent=2))
        return 0
    if args.context:
        print(context.serialize())
        return 0
    print(result.text)
    if context.gaps:
        print()
        print("the graph does NOT establish:")
        for gap in context.gaps:
            print(f"  - {gap.kind}: {gap.detail}")
    return 0


def _cmd_pipeline_status(args: argparse.Namespace) -> int:
    """Show the current pipeline hash + dirty-block count (v3.9)."""
    from mind_mem.pipeline_hash import current_pipeline_hash, pipeline_dirty_blocks

    ws = _workspace()
    digest, inputs = current_pipeline_hash(ws, return_inputs=True)  # type: ignore[misc]
    print(f"workspace            : {ws}")
    print(f"current pipeline hash: {digest}")
    print(f"  package_version    : {inputs.package_version}")
    print(f"  backend            : {inputs.backend}")
    print(f"  model              : {inputs.model}")
    print(f"  extractor sha256   : {inputs.extractor_source_sha256[:16]}...")
    print(f"  prompt template    : {inputs.prompt_template_sha256[:16] if inputs.prompt_template_sha256 else '(none)'}")

    if not args.list_dirty:
        return 0

    dirty = pipeline_dirty_blocks(ws)
    print(f"\ndirty blocks (transform_hash != current): {len(dirty)}")
    if args.json:
        import json as _json

        print(_json.dumps({"current_hash": digest, "dirty_blocks": dirty}, sort_keys=True))
        return 0
    for bid in dirty[:50]:
        print(f"  {bid}")
    if len(dirty) > 50:
        print(f"  ... and {len(dirty) - 50} more")
    return 0


def _cmd_accountability(args: argparse.Namespace) -> int:
    """RA.2 — retrieval accountability: precision + waste, as derived views.

    Read-only by construction. :mod:`mind_mem.accountability_views` opens
    every database ``mode=ro`` and writes no row anywhere, so this verb can
    be run against a live workspace without changing it — a precision number
    that persisted would be a per-block score with a storage model, which is
    the thing the RA ruling refuses.

    Two views: ``precision_by_intent`` (credited-over-served per intent
    type) and ``waste`` (admitted blocks with no serve evidence in the
    observed window, split by retention class — PROTECTED blocks are listed
    under their own key and are never counted as waste).
    """
    from mind_mem.accountability_views import accountability_report

    print(json.dumps(accountability_report(_workspace()), indent=2, sort_keys=True))
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    """RA.5 — the lifecycle-tier dashboard, plus the ledger's own chain verdict.

    Read-only by construction: :mod:`mind_mem.accountability_dashboard` reuses
    the ``mode=ro`` opener every accountability surface shares, so this verb
    can be run against a live workspace without changing it.

    Exit status is the one verdict on the page: ``1`` when the served-set
    ledger fails :func:`~mind_mem.served_ledger.verify_served_chain`, ``0``
    otherwise. That check has existed since RA.1 and this is the first surface
    from which an operator can run it — a tamper-evidence control nobody can
    invoke is a claim, not a control.
    """
    from mind_mem.accountability_dashboard import dashboard, render

    report = dashboard(_workspace())
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render(report))
    return 0 if report["ledger"]["ok"] else 1


def _cmd_replay_check(args: argparse.Namespace) -> int:
    """Check one recall attestation against the served-set ledger.

    The join RA exists for, as a verb: the attestation says which question,
    pipeline and answer digest; the ledger says which ids, in which order. A
    matching ``run_id`` means they describe the same answer, and the ledger's
    id count is an independent witness of the ``result_count`` the attestation
    binds but nothing outside it can check.

    Reads the attestation from ``--attestation`` (a file, or ``-`` for stdin);
    accepts either a bare attestation object or a whole recall envelope. Exit
    status ``0`` when the ledger corroborates it, ``1`` otherwise.
    """
    from mind_mem.replay_check import main as _replay_main

    return _replay_main(["--workspace", _workspace(), "--attestation", args.attestation])


def _cmd_inbox_watch(args: argparse.Namespace) -> int:
    """Watch an inbox directory and route files into the workspace (v3.9)."""
    import time as _time

    from mind_mem.inbox import InboxWatcher

    ws = _workspace()
    watcher = InboxWatcher(workspace=ws, inbox=args.directory, interval=args.interval)
    if args.once:
        results = watcher.process_once()
        ok = sum(1 for r in results if r.ok)
        bad = len(results) - ok
        print(f"mind-mem inbox-watch: processed {ok} ok, {bad} failed (of {len(results)})")
        for r in results:
            marker = "+" if r.ok else "!"
            extra = r.block_id if r.ok else (r.error or "")
            print(f"  [{marker}] {r.handler:6s} {r.path}  {extra}")
        return 0 if bad == 0 else 1

    print(f"mind-mem inbox-watch: workspace={ws} inbox={args.directory} interval={args.interval}s")
    watcher.start()
    try:
        while True:
            _time.sleep(1)
    except KeyboardInterrupt:
        print("\nshutting down ...")
        watcher.stop()
    return 0


def _cmd_ingest_serve(args: argparse.Namespace) -> int:
    """Serve the POST /ingest webhook door and drain it through the gate (5.0.1).

    The drain consumer is the point of this command. Every accepted event
    becomes a block only via ``admit_block(tier=EXTERNAL_INGEST)``, so it
    lands quarantined and is not recallable until a governance release
    admits it. Flag-gated, default OFF: without ``v4.ingest_serve`` this
    binds no socket, writes no WAL and creates no file.
    """
    import time as _time

    from mind_mem.ingestion_pipeline import (
        WriteAheadLog,
        default_wal_path,
        flag_enabled,
        open_ingest_door,
        replay_wal,
    )

    ws = _workspace()
    if not flag_enabled(ws):
        print(
            'error: the ingest webhook door is disabled. Enable it in mind-mem.json:\n  "v4": { "ingest_serve": { "enabled": true } }',
            file=sys.stderr,
        )
        return 2

    wal_path = None if args.no_wal else (args.wal or default_wal_path(ws))

    # Catch up first: anything a previous run fsynced but never applied.
    # Content-addressed ids make this idempotent, so replaying a record that
    # WAS applied rewrites the identical block rather than duplicating it.
    if wal_path:
        replayed = replay_wal(ws, WriteAheadLog(wal_path))
        if replayed.processed or args.replay_only:
            print(json.dumps({"replayed": replayed.as_dict()}, sort_keys=True))
    elif args.replay_only:
        print("error: --replay-only needs a WAL; --no-wal leaves nothing to replay.", file=sys.stderr)
        return 2
    if args.replay_only:
        return 0

    door = open_ingest_door(
        ws,
        port=args.port,
        host=args.host,
        wal_path=wal_path,
        capacity=args.capacity,
    )
    print(
        f"mind-mem ingest-serve: workspace={ws} POST http://{args.host}:{args.port}/ingest "
        f"wal={wal_path or '(none, at-most-once)'} interval={args.interval}s"
    )
    print("every accepted event lands Status: quarantined and is NOT recallable until released.")
    try:
        while True:
            _time.sleep(args.interval)
            outcome = door.drain()
            if outcome.processed:
                print(json.dumps(outcome.as_dict(), sort_keys=True))
    except KeyboardInterrupt:
        print("\nshutting down ...")
    finally:
        door.stop()
        # Apply whatever arrived between the last pass and the shutdown.
        final = door.drain()
        if final.processed:
            print(json.dumps(final.as_dict(), sort_keys=True))
    return 0


def _cmd_send(args: argparse.Namespace) -> int:
    """Send an agent-to-agent message (write an MSG- block) — v4.0.19."""
    from mind_mem.agent_messaging import send_message

    try:
        block_id = send_message(
            _workspace(),
            args.text,
            to=args.to,
            sender=getattr(args, "from_agent", None),
            subject=args.subject,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"sent": block_id, "to": args.to, "from": getattr(args, "from_agent", None)}))
    return 0


def _cmd_inbox(args: argparse.Namespace) -> int:
    """Read agent messages (receive = recall over MSG- blocks) — v4.0.19."""
    from mind_mem.agent_messaging import read_inbox

    messages = read_inbox(
        _workspace(),
        to=args.to,
        since=args.since,
        limit=args.limit,
    )
    print(json.dumps(messages, indent=2, default=str))
    return 0


def _cmd_audit_model(args: argparse.Namespace) -> int:
    from mind_mem.model_audit import audit_model, format_report_text

    extra = tuple(args.allow_publisher) if args.allow_publisher else None
    try:
        report = audit_model(args.path, allow_extra_publishers=extra)
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        out = report.to_dict()
        if not args.include_manifest:
            out.pop("manifest", None)
        print(json.dumps(out, indent=2))
    else:
        print(format_report_text(report, color=_use_color()))
        if args.include_manifest:
            print("\nmanifest (sha256):")
            for name, digest in sorted(report.manifest.items()):
                print(f"  {digest}  {name}")

    if args.manifest_out:
        out_path = os.path.expanduser(args.manifest_out)
        with open(out_path, "w", encoding="utf-8") as f:
            for name, digest in sorted(report.manifest.items()):
                f.write(f"{digest}  {name}\n")
        print(f"\nmanifest written to {out_path}", file=sys.stderr)

    return 0 if report.passed else 1


def _write_private_key(path: Path, data: bytes) -> str:
    """Write a raw secret key owner-only, and report what it ACTUALLY got.

    Two problems with ``write_bytes`` + a best-effort ``chmod``: the file
    exists world-readable for the window between them (it is created under
    the process umask), and a ``chmod`` that fails — EPERM on FAT/exFAT/NFS
    or a container mount, and on Windows where only the read-only bit is
    honoured — was swallowed while the CLI still printed "0600".

    So: create with 0600 in the ``open`` call (no window), then read the
    mode back and describe it truthfully. Returns the description to print.
    """
    import stat as _stat

    # A pre-existing file keeps its own mode through O_CREAT, so replace it.
    try:
        os.unlink(path)
    except OSError:
        pass
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)

    def _mode() -> int | None:
        try:
            return _stat.S_IMODE(os.stat(path).st_mode)
        except OSError:
            return None

    mode = _mode()
    if mode is not None and mode != 0o600:
        # The filesystem ignored the creation mode; try once to repair it.
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        mode = _mode()
    if mode == 0o600:
        return "private, 0600"
    if mode is None:
        return "private, permissions UNVERIFIED"
    return f"WARNING: permissions {mode:04o}, NOT owner-only — this filesystem refused 0600"


def _read_keyfile(path: str, expected_len: int, kind: str) -> bytes:
    """Read a raw Ed25519 key file and validate its length."""
    p = Path(os.path.expanduser(path))
    if not p.is_file():
        raise FileNotFoundError(f"{kind} file not found: {p}")
    data = p.read_bytes()
    if len(data) != expected_len:
        raise ValueError(f"{kind} file must be {expected_len} raw bytes, got {len(data)} ({p})")
    return data


def _cmd_sign_model(args: argparse.Namespace) -> int:
    from mind_mem.model_signing import (
        ED25519_PRIVATE_KEY_BYTES,
        ED25519_PUBLIC_KEY_BYTES,
        generate_keypair,
        sign_model,
    )

    # Resolve the private key. Three modes:
    #   --key-file <path>            (raw 32-byte Ed25519 secret key)
    #   --generate-key <out-prefix>  (write <out-prefix>.sk + .pub, then sign)
    #   default                      (error — refuse to sign with an
    #                                 ephemeral key the operator can't
    #                                 verify against later)
    sk: bytes
    if args.generate_key:
        sk, pk = generate_keypair()
        sk_path = Path(os.path.expanduser(args.generate_key + ".sk"))
        pk_path = Path(os.path.expanduser(args.generate_key + ".pub"))
        perms = _write_private_key(sk_path, sk)
        pk_path.write_bytes(pk)
        print(f"generated keypair: {sk_path} ({perms}), {pk_path} (public)", file=sys.stderr)
    elif args.key_file:
        try:
            sk = _read_keyfile(args.key_file, ED25519_PRIVATE_KEY_BYTES, "private key")
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        print(
            "error: pass --key-file <sk> or --generate-key <prefix>; refusing to sign with an unrecorded ephemeral key.",
            file=sys.stderr,
        )
        return 2

    try:
        result = sign_model(args.path, sk, write_sidecars=not args.no_sidecars)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        out = {
            "manifest_sha256": result.manifest_sha256,
            "signature_hex": result.signature.hex(),
            "public_key_hex": result.public_key.hex(),
            "manifest_path": str(result.manifest_path) if result.manifest_path else None,
            "signature_path": str(result.signature_path) if result.signature_path else None,
            "pubkey_path": str(result.pubkey_path) if result.pubkey_path else None,
            "files_signed": len(result.manifest_text.splitlines()),
            "public_key_bytes": ED25519_PUBLIC_KEY_BYTES,
        }
        print(json.dumps(out, indent=2))
    else:
        print(f"manifest sha256:  {result.manifest_sha256}")
        print(f"files signed:     {len(result.manifest_text.splitlines())}")
        print(f"signature:        {result.signature.hex()}")
        print(f"public key:       {result.public_key.hex()}")
        if result.manifest_path:
            print(f"wrote {result.manifest_path}")
            print(f"wrote {result.signature_path}")
            print(f"wrote {result.pubkey_path}")
    return 0


def _cmd_gate_check(args: argparse.Namespace) -> int:
    from mind_mem.model_gate import gate_check

    extra = tuple(args.allow_publisher) if args.allow_publisher else None
    decision = gate_check(
        args.path,
        trust_without_audit=args.trust_without_audit,
        allow_extra_publishers=extra,
        base_id=args.base_id,
    )
    out = {
        "passed": decision.passed,
        "reason": decision.reason,
        "path": decision.path,
        "manifest_sha256": decision.manifest_sha256,
        "audit_passed": decision.audit_passed,
        "audit_summary": decision.audit_summary,
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        verdict = "ALLOW" if decision.passed else "BLOCK"
        print(f"{verdict}  reason={decision.reason}  path={decision.path}")
        print(f"        manifest_sha256={decision.manifest_sha256}")
        if decision.audit_summary:
            print(f"        audit_summary={decision.audit_summary}")
    return 0 if decision.passed else 1


def _cmd_gate_list(args: argparse.Namespace) -> int:
    from mind_mem.model_gate import gate_list

    rows = gate_list()
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        if not rows:
            print("(no entries — registry is empty)")
            return 0
        for row in rows:
            audit_passed = row.get("audit_passed")
            tag = "PASS " if audit_passed is True else "FAIL " if audit_passed is False else "??   "
            override = " [override]" if row.get("trust_without_audit") else ""
            print(f"{tag} {row['audited_at']}  {row['path']}{override}")
            summary = row.get("audit_report_summary", {})
            if summary.get("checks_failed"):
                print(f"       failed: {', '.join(summary['checks_failed'])}")
    return 0


def _cmd_gate_remove(args: argparse.Namespace) -> int:
    from mind_mem.model_gate import gate_remove

    removed = gate_remove(args.path)
    if args.json:
        print(json.dumps({"removed": removed, "path": args.path}, indent=2))
    else:
        print(f"{'removed' if removed else 'not present'}: {args.path}")
    return 0 if removed else 1


def _read_mic_input(path: str) -> tuple[bytes | str, str]:
    """Read a mic file; auto-detect mic@2 (text) vs mic-b (binary).
    Returns ``(payload, fmt)`` where ``fmt`` is ``"mic2"`` or ``"micb"``.
    """
    with open(os.path.expanduser(path), "rb") as f:
        raw = f.read()
    if raw.startswith(b"MICB"):
        return raw, "micb"
    # mic@2 starts with the literal header "mic@2"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"could not decode {path} as text or recognise as mic-b: {exc}") from exc
    if not text.lstrip().startswith("mic@2"):
        raise ValueError(f"{path} is not a recognised mic@2 / mic-b payload")
    return text, "mic2"


def _cmd_mic_convert(args: argparse.Namespace) -> int:
    """Convert a MIND IR graph between mic@2 and mic-b. Pure-Python,
    zero-dep — uses only :mod:`mind_mem.mic_map`."""
    from mind_mem.mic_map import (
        Mic2ParseError,
        MicbParseError,
        emit_mic2,
        emit_micb,
        parse_mic2,
        parse_micb,
    )

    try:
        payload, fmt = _read_mic_input(args.path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        if fmt == "mic2":
            assert isinstance(payload, str)
            graph = parse_mic2(payload)
        else:
            assert isinstance(payload, bytes)
            graph = parse_micb(payload)
    except (Mic2ParseError, MicbParseError) as exc:
        print(f"error: parse failed: {exc}", file=sys.stderr)
        return 1

    if args.mic_to == "mic2":
        out_text = emit_mic2(graph)
        if args.mic_out == "-":
            sys.stdout.write(out_text)
        else:
            with open(os.path.expanduser(args.mic_out), "w", encoding="utf-8") as f:
                f.write(out_text)
            print(f"wrote {len(out_text.encode('utf-8'))} bytes to {args.mic_out}", file=sys.stderr)
    else:
        out_bin = emit_micb(graph)
        if args.mic_out == "-":
            sys.stdout.buffer.write(out_bin)
        else:
            with open(os.path.expanduser(args.mic_out), "wb") as f:
                f.write(out_bin)
            print(f"wrote {len(out_bin)} bytes to {args.mic_out}", file=sys.stderr)
    return 0


def _cmd_mic_inspect(args: argparse.Namespace) -> int:
    """Print a structural summary of a MIC payload — type count, value
    count, output index, per-value tag (Arg/Param/Node + opcode)."""
    from mind_mem.mic_map import (
        Arg,
        Mic2ParseError,
        MicbParseError,
        Node,
        Param,
        parse_mic2,
        parse_micb,
    )

    try:
        payload, fmt = _read_mic_input(args.path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        if fmt == "mic2":
            assert isinstance(payload, str)
            graph = parse_mic2(payload)
        else:
            assert isinstance(payload, bytes)
            graph = parse_micb(payload)
    except (Mic2ParseError, MicbParseError) as exc:
        print(f"error: parse failed: {exc}", file=sys.stderr)
        return 1

    if args.mic_json:
        out: dict = {
            "format": fmt,
            "type_count": len(graph.types),
            "value_count": len(graph.values),
            "output_idx": graph.output,
            "types": [{"index": i, "dtype": t.dtype, "dims": list(t.dims)} for i, t in enumerate(graph.types)],
            "values": [],
        }
        for i, v in enumerate(graph.values):
            if isinstance(v, Arg):
                out["values"].append({"index": i, "kind": "arg", "name": v.name, "type_idx": v.type_idx})
            elif isinstance(v, Param):
                out["values"].append({"index": i, "kind": "param", "name": v.name, "type_idx": v.type_idx})
            elif isinstance(v, Node):
                out["values"].append({"index": i, "kind": "node", "opcode": v.opcode, "inputs": list(v.inputs)})
        print(json.dumps(out, indent=2))
    else:
        print(f"format:        {fmt}")
        print(f"types:         {len(graph.types)}")
        print(f"values:        {len(graph.values)}")
        print(f"output:        #{graph.output}")
        print()
        print("Types:")
        for i, t in enumerate(graph.types):
            print(f"  T{i}: {t.dtype}({', '.join(t.dims)})")
        print()
        print("Values:")
        for i, v in enumerate(graph.values):
            if isinstance(v, Arg):
                print(f"  #{i:3} arg     {v.name} : T{v.type_idx}")
            elif isinstance(v, Param):
                print(f"  #{i:3} param   {v.name} : T{v.type_idx}")
            elif isinstance(v, Node):
                inputs = ", ".join(f"#{j}" for j in v.inputs)
                print(f"  #{i:3} node    {v.opcode}({inputs})")
    return 0


def _cmd_audit_pinned(args: argparse.Namespace) -> int:
    """Run the seven-check audit (and optional Ed25519 verify) on every
    entry in ``audit_pinned_models`` of the chosen config. Designed for
    release CI — exits non-zero on any HIGH finding or verify failure.
    """
    from mind_mem.audit_pinned import (
        PinnedConfigError,
        audit_pinned,
        format_pinned_report_text,
    )

    # Expand ``~`` BEFORE abspath. os.path.abspath does not expand it, it
    # joins with the cwd, so "~/ci/mind-mem.json" became
    # "<cwd>/~/ci/mind-mem.json" and the dirname handed to audit_pinned
    # carried a literal "~" segment. Path.expanduser() there could not
    # rescue it — it only expands a *leading* tilde — so every relative
    # pin resolved under a directory that does not exist, was reported
    # missing, and a missing pin is a SKIP that still exits 0. The gate
    # said PASS having audited nothing.
    cfg_path = os.path.abspath(os.path.expanduser(args.config))
    try:
        report = audit_pinned(
            config_path=cfg_path,
            workspace=os.path.dirname(cfg_path) or ".",
        )
    except PinnedConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_pinned_report_text(report))

    # Honour --fail-on-missing — by default a missing pinned path is a
    # warning so a freshly-cloned repo without checkpoints checked in
    # still passes.
    if args.fail_on_missing:
        for f in report.findings:
            if not f.exists:
                print(
                    f"error: pinned path missing and --fail-on-missing set: {f.path}",
                    file=sys.stderr,
                )
                return 2

    return 0 if report.passed else 1


def _cmd_bind(args: argparse.Namespace) -> int:
    """Write (or re-write) the governance spec binding for a workspace.

    This is the command that arms ``GovernanceGate`` step 1. Without a
    ``.spec_binding.json`` next to ``mind-mem.json`` the gate's spec-hash
    check is inert: it logs one ``unbound_config`` warning per gate and
    admits every write, so an edit to ``governance_mode``,
    ``mcp_acl.admin_tools`` or ``proposal_budget`` is never detected.
    ``SpecBindingManager.bind`` existed but nothing in the shipped CLI or
    MCP surface called it, so unarmed was not an unusual state — it was
    the only state the shipped tooling could produce.

    Re-binding a config that has *drifted* is deliberately not automatic:
    doing it silently would launder an unreviewed (or hostile) config
    edit into a fresh attestation. Drift exits 3 and names the reason;
    ``--rebind`` is the operator saying they reviewed it.
    """
    from mind_mem.spec_binding import SpecBindingCorruptedError, SpecBindingManager

    workspace = os.path.realpath(os.path.expanduser(args.workspace)) if args.workspace else _workspace()
    config_path = os.path.abspath(os.path.expanduser(args.config)) if args.config else os.path.join(workspace, "mind-mem.json")

    def _emit(payload: dict[str, Any], human: str, code: int) -> int:
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(human, file=sys.stderr if code else sys.stdout)
        return code

    if not os.path.isfile(config_path):
        return _emit(
            {"bound": False, "config_path": config_path, "error": "config_missing"},
            f"error: no config to bind at {config_path}",
            2,
        )

    mgr = SpecBindingManager(config_path)
    try:
        existing = mgr.get_binding()
    except SpecBindingCorruptedError as exc:
        if not args.rebind:
            return _emit(
                {"bound": False, "config_path": config_path, "error": "binding_corrupted", "detail": str(exc)},
                f"error: existing binding is corrupted: {exc}\nreview it, then re-run with --rebind to replace it",
                3,
            )
        existing = None

    if existing is not None and not args.rebind:
        valid, reason = mgr.verify()
        if valid:
            return _emit(
                {
                    "bound": True,
                    "changed": False,
                    "config_path": config_path,
                    "spec_hash": existing.spec_hash,
                },
                f"already bound, config unchanged\n  config:    {config_path}\n  spec_hash: {existing.spec_hash}",
                0,
            )
        return _emit(
            {
                "bound": True,
                "changed": False,
                "config_path": config_path,
                "error": "drifted",
                "detail": reason,
            },
            (
                f"error: config has drifted from its binding: {reason}\n"
                "review the change, then re-run with --rebind to attest the new config"
            ),
            3,
        )

    binding = mgr.rebind(config_path) if existing is not None or args.rebind else mgr.bind(config_path)
    binding_file = os.path.join(os.path.dirname(config_path), ".spec_binding.json")
    return _emit(
        {
            "bound": True,
            "changed": True,
            "config_path": config_path,
            "spec_hash": binding.spec_hash,
            "bound_at": binding.bound_at.isoformat(),
        },
        (f"bound\n  config:    {config_path}\n  spec_hash: {binding.spec_hash}\n  binding:   {binding_file}"),
        0,
    )


# ---------------------------------------------------------------------------
# config set — the supported way to change a bound config
# ---------------------------------------------------------------------------

#: Sentinel for "this dotted path resolved to nothing". ``None`` cannot be
#: used: ``null`` is a legal config value, so a caller must be able to tell
#: "the key holds null" from "the key is absent".
_MISSING: Final = object()


class ConfigSetError(Exception):
    """A ``config set`` that must not be applied.

    Raised *before* anything is written, so a refused set leaves both the
    config and its binding exactly as they were.
    """


def _parse_config_value(raw: str) -> Any:
    """Interpret *raw* as JSON, falling back to the bare string.

    ``true`` / ``500`` / ``{"a": 1}`` become the JSON values an operator
    means by them; ``enforce`` is not valid JSON and stays the string
    ``"enforce"``. The fallback is deliberate — requiring ``'"enforce"'``
    on a shell command line is the kind of quoting trap that sends people
    back to hand-editing the file, which is the thing this command exists
    to replace.
    """
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


def _split_config_key(key: str) -> list[str]:
    """Split a dotted config key into path segments, refusing empty ones.

    ``v4.multi_modal.enabled`` → ``["v4", "multi_modal", "enabled"]``.
    ``a..b``, ``.a`` and ``""`` are refused rather than silently writing a
    key named ``""``, which no reader would ever look up.
    """
    if not key or not key.strip():
        raise ConfigSetError("refusing to set an empty config key")
    parts = key.split(".")
    if any(not part for part in parts):
        raise ConfigSetError(f"malformed config key {key!r}: empty path segment")
    return parts


def _set_in(config: Mapping[str, Any], path: Sequence[str], value: Any) -> dict[str, Any]:
    """Return a **new** config with *path* set to *value*.

    Copies each mapping it descends through and leaves the input object
    untouched, so a caller that refuses the result (an unwritable file, a
    failed rebind) is not left holding a half-mutated config. Intermediate
    levels are created as needed; a non-mapping in the way is an error,
    never something to overwrite — silently replacing
    ``{"recall": "sqlite"}`` with ``{"recall": {"backend": ...}}`` would
    destroy a value the operator did not name.
    """
    head, rest = path[0], path[1:]
    updated = dict(config)
    if not rest:
        updated[head] = value
        return updated
    child = updated.get(head, _MISSING)
    if child is _MISSING:
        child = {}
    if not isinstance(child, Mapping):
        raise ConfigSetError(f"cannot descend into {head!r}: it holds a {type(child).__name__}, not an object")
    updated[head] = _set_in(child, rest, value)
    return updated


def _get_in(config: Mapping[str, Any], path: Sequence[str]) -> Any:
    """Return the value at *path*, or :data:`_MISSING` when absent."""
    cursor: Any = config
    for part in path:
        if not isinstance(cursor, Mapping) or part not in cursor:
            return _MISSING
        cursor = cursor[part]
    return cursor


def config_set(config_path: str, key: str, value: Any) -> dict[str, Any]:
    """Set *key* to *value* in the config at *config_path*, re-attesting it.

    This is the supported configuration path, and the reason it exists is
    that there was not one. ``GovernanceGate`` step 1 verifies the config
    against ``.spec_binding.json``; ``init`` arms every workspace it
    creates; and the only way the product offered to change a setting was
    to hand-edit the file, which is *by definition* the drift the gate
    refuses. Under ``enforce`` that made every documented setting a write
    outage until someone remembered ``mm bind --rebind``. Remembering is
    not a mechanism — this is.

    The write and the re-attestation are one step, in this order:

    1. read and validate the current config (an unreadable or non-object
       config is refused, never overwritten — replacing it would destroy
       whatever an operator was in the middle of fixing);
    2. refuse outright when the config has *already* drifted from its
       binding — see below;
    3. build the new config as a *copy*;
    4. write it atomically (tmp + fsync + ``os.replace``);
    5. rebind, **only when a binding already exists**.

    Step 2 is what keeps this from becoming a laundering tool. Writing
    over a drifted config and re-attesting the result would turn any
    unreviewed edit into an attested one, for free, via any unrelated
    key — the precise thing ``mm bind`` refuses to do without
    ``--rebind``. So a drifted config is refused here too, and the
    operator is sent to review it.

    Step 5's condition is load-bearing in both directions. Rebinding an
    armed workspace is what keeps the attestation current, so the write
    the operator just authorised is not read back as tampering. *Not*
    binding an unarmed one is what keeps this command out of the arming
    decision: ``mm bind`` arms, and a ``config set`` that silently armed
    would change what the gate enforces as a side effect of setting an
    unrelated key. Armed-ness before equals armed-ness after, always.

    What this does **not** do is launder a hostile edit. It re-attests the
    config *it just wrote*, from the value it was handed — exactly the
    rule ``init`` follows (bind only the config this call authored) and
    the one ``mm bind`` enforces by refusing drift without ``--rebind``.
    An edit made by any other means is still drift, and the gate still
    refuses it under ``enforce``.

    Returns:
        A dict describing the change: ``config_path``, ``key``, ``value``,
        ``previous`` (absent when the key was not set before), ``changed``,
        ``rebound`` and ``spec_hash`` (``None`` when unarmed).

    Raises:
        ConfigSetError: on a malformed key, a missing or unparseable
            config, or a path that runs through a non-object value.
            Raised before any write, so nothing is left half-applied.
    """
    from mind_mem.spec_binding import SpecBindingManager, armed_on_record, record_arming

    path = _split_config_key(key)
    abs_path = os.path.abspath(os.path.expanduser(config_path))
    if not os.path.isfile(abs_path):
        raise ConfigSetError(f"no config to set at {abs_path}")
    try:
        with open(abs_path, encoding="utf-8") as handle:
            config = json.load(handle)
    except ValueError as exc:
        raise ConfigSetError(f"config at {abs_path} is not valid JSON: {exc}") from exc
    except OSError as exc:
        raise ConfigSetError(f"cannot read config at {abs_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ConfigSetError(f"config at {abs_path} is a {type(config).__name__}, not a JSON object")

    binding_path = os.path.join(os.path.dirname(abs_path), ".spec_binding.json")
    manager = SpecBindingManager(abs_path)
    armed = os.path.exists(binding_path)
    if not armed and armed_on_record(abs_path):
        # The workspace was armed and its binding is gone. Writing here
        # would either leave it disarmed under a new value (no rebind) or
        # re-arm it over a config nobody reviewed — both are the disarm the
        # gate refuses. Re-attesting is `mm bind`'s job, after a review.
        raise ConfigSetError(
            f"refusing to set {key!r}: this workspace was armed but its spec binding {binding_path!r} is "
            "missing, which is drift. Review mind-mem.json and re-attest it with `mm bind` first."
        )
    if armed:
        valid, reason = manager.verify()
        if not valid:
            raise ConfigSetError(
                f"refusing to set {key!r}: the config has already drifted from its binding — {reason}. "
                "Review that change and attest it with `mm bind --rebind` first; writing over it here "
                "would re-attest an edit nobody reviewed."
            )

    previous = _get_in(config, path)
    updated = _set_in(config, path, value)

    tmp_path = abs_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(updated, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, abs_path)

    spec_hash: Optional[str] = None
    rebound = False
    if armed:
        binding = manager.rebind(abs_path)
        spec_hash = binding.spec_hash
        rebound = True
        # Every re-attestation refreshes the durable arming record, so a
        # workspace armed before the record existed gains it here.
        record_arming(abs_path, spec_hash=spec_hash)

    result: dict[str, Any] = {
        "config_path": abs_path,
        "key": key,
        "value": value,
        "changed": previous is _MISSING or previous != value,
        "rebound": rebound,
        "spec_hash": spec_hash,
    }
    if previous is not _MISSING:
        result["previous"] = previous
    return result


def _cmd_config_set(args: argparse.Namespace) -> int:
    """``mm config set <key> <value>`` — set a config key and re-attest it."""
    workspace = os.path.realpath(os.path.expanduser(args.workspace)) if args.workspace else _workspace()
    config_path = os.path.abspath(os.path.expanduser(args.config)) if args.config else os.path.join(workspace, "mind-mem.json")
    value = args.value if args.raw_string else _parse_config_value(args.value)

    try:
        result = config_set(config_path, args.key, value)
    except ConfigSetError as exc:
        if args.json:
            print(json.dumps({"changed": False, "config_path": config_path, "error": str(exc)}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        state = "rebound" if result["rebound"] else "not bound — run `mm bind` to arm this workspace"
        print(f"set {args.key} = {json.dumps(result['value'], default=str)}\n  config:  {result['config_path']}\n  binding: {state}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Diagnose + repair common workspace drifts.

    `mm doctor` (no flag) → read-only check; reports drift but does
    not modify state. Add a flag to actually repair.

    --rebuild-cache: copy any Postgres-only blocks into the SQLite
    recall cache so both stores carry the same id set. Safe; does
    not touch Postgres.

    --migrate-recall-log: add the v2-schema columns (`intent_type`,
    `stage_counts`) to the SQLite `retrieval_log` table for
    workspaces created before 2026-04 where the auto-migrate fired
    and silently skipped. No-op on fresh DBs.
    """
    import json as _json
    import os as _os
    import sqlite3 as _sqlite3

    ws = _workspace()
    report: dict[str, Any] = {"workspace": ws, "actions": []}
    sq_path = _os.path.join(ws, ".mind-mem-index", "recall.db")
    sq_exists = _os.path.exists(sq_path)
    report["sqlite_recall_db"] = {"path": sq_path, "exists": sq_exists}

    # Always: count PG vs SQLite blocks if both backends are wired.
    try:
        from mind_mem.storage import get_block_store

        bs = get_block_store(ws)
        store_class = type(bs).__name__
        report["block_store_class"] = store_class
    except ModuleNotFoundError as exc:
        # Most common cause: backend=postgres configured in mind-mem.json
        # but the optional psycopg dependency is not installed (it is
        # gated behind the ``[postgres]`` extra to keep the default
        # install lean). Emit a clear one-line hint so users don't have
        # to interpret a bare ImportError trace.
        report["block_store_error"] = str(exc)
        if "psycopg" in str(exc):
            report["install_hint"] = 'pip install "mind-mem[postgres]"  # brings in psycopg + psycopg_pool'
        store_class = ""
        bs = None
    except Exception as exc:
        report["block_store_error"] = str(exc)
        store_class = ""
        bs = None

    # Backend health: actively probe Postgres so a configured-but-down
    # backend surfaces loudly here instead of failing quietly per-call
    # (regression guard for the 2026-06-05 silent-auth-failure incident,
    # where a broken DSN was masked by the SQLite recall cache for days).
    if store_class == "PostgresBlockStore" and bs is not None and hasattr(bs, "ping"):
        try:
            report["block_store_health"] = bs.ping(timeout=5.0)
        except Exception as exc:  # defensive — ping() is documented non-raising
            report["block_store_health"] = {"backend": "postgres", "ok": False, "error": str(exc)}

    pg_ids: set[str] = set()
    if store_class == "PostgresBlockStore" and bs is not None:
        try:
            import psycopg
            from psycopg import sql as _sql

            # ``BlockStore`` doesn't declare these attrs on the abstract
            # base; the runtime class-name check above narrows the type
            # but mypy doesn't follow the string check, so reach for the
            # attrs explicitly here.
            pg_schema: str = getattr(bs, "_schema", "public")
            pg_dsn: str = getattr(bs, "_dsn", "")
            blocks_id = _sql.Identifier(pg_schema, "blocks")
            with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
                cur.execute(_sql.SQL("SELECT id FROM {tbl} WHERE active").format(tbl=blocks_id))
                pg_ids = {r[0] for r in cur.fetchall()}
            report["postgres_active_blocks"] = len(pg_ids)
        except ModuleNotFoundError as exc:
            # psycopg gates behind the [postgres] extra; emit the same
            # actionable hint we use upstream so the user doesn't get
            # a bare ImportError trace (audit v4.0.13).
            report["postgres_count_error"] = str(exc)
            if "psycopg" in str(exc):
                report["install_hint"] = 'pip install "mind-mem[postgres]"  # brings in psycopg + psycopg_pool'
        except Exception as exc:
            report["postgres_count_error"] = str(exc)

    sq_ids: set[str] = set()
    if sq_exists:
        try:
            sq = _sqlite3.connect(sq_path)
            sq.row_factory = _sqlite3.Row
            sq_ids = {r[0] for r in sq.execute("SELECT id FROM blocks").fetchall()}
            report["sqlite_cache_blocks"] = len(sq_ids)
            sq.close()
        except Exception as exc:
            report["sqlite_count_error"] = str(exc)

    # Parity is a Postgres-vs-cache question. On the markdown/SQLite
    # default there is no second store to disagree with, and diffing
    # against an empty ``pg_ids`` reported every indexed block as
    # sqlite-only -- so ``in_sync`` went false (and, via the ``healthy``
    # verdict below, the whole doctor call) the moment the default
    # backend had any content at all.
    # Bound BEFORE the branch, because it is read again ~130 lines below in the
    # `--rebuild-cache` block. Binding it only inside the Postgres arm made
    # `mm doctor --rebuild-cache` raise UnboundLocalError on the DEFAULT
    # markdown/SQLite backend -- the common case, and the one least likely to be
    # exercised by a Postgres-focused test.
    pg_only: set = set()
    if store_class == "PostgresBlockStore":
        pg_only = pg_ids - sq_ids
        sq_only = sq_ids - pg_ids
        report["pg_only_count"] = len(pg_only)
        report["sqlite_only_count"] = len(sq_only)
        report["in_sync"] = len(pg_only) == 0 and len(sq_only) == 0
    else:
        report["parity"] = "not applicable — single-store backend"
        report["in_sync"] = True

    # FTS index health (P0 hybrid-noise guard). A recall.db whose blocks_fts
    # table is empty/missing WHILE the store has active blocks is the exact
    # structural failure that collapses hybrid recall to the 1/(k+1)
    # single-arm noise floor (uniform ~0.016). Count the FTS rows and FAIL
    # loudly on the read-only check when the lexical index is dead.
    report["sqlite_recall_db_resolved"] = _os.path.abspath(sq_path)
    fts_rows: int | None = None
    if sq_exists:
        try:
            sqf = _sqlite3.connect(f"file:{sq_path}?mode=ro", uri=True)
            frow = sqf.execute("SELECT count(*) FROM blocks_fts").fetchone()
            fts_rows = int(frow[0]) if frow else 0
            sqf.close()
        except Exception as exc:
            report["sqlite_fts_error"] = str(exc)
            fts_rows = None  # table/schema missing == structurally empty
    report["sqlite_fts_rows"] = fts_rows
    store_active = len(pg_ids) if pg_ids else len(sq_ids)
    fts_empty = (not sq_exists) or (fts_rows in (None, 0))
    if fts_empty and store_active > 0:
        report["fts_index_empty"] = True
        report["actions"].append(
            {
                "fts_index_empty": {
                    "recall_db": _os.path.abspath(sq_path),
                    "fts_rows": fts_rows or 0,
                    "store_active_blocks": store_active,
                    "advice": (
                        "BM25 FTS index empty/missing while the store has blocks — hybrid "
                        "recall degrades to the 1/(k+1) single-arm noise floor. Run "
                        "`mm doctor --rebuild-cache` (or reindex) to populate blocks_fts."
                    ),
                }
            }
        )

    # Stale repo-local recall.db trap: a ./.mind-mem-index/recall.db in the
    # CWD that resolves to a DIFFERENT absolute path than the configured
    # workspace's recall.db means recall may read the wrong (stale) index.
    resolved_sq = _os.path.abspath(sq_path)
    cwd_local = _os.path.abspath(_os.path.join(_os.getcwd(), ".mind-mem-index", "recall.db"))
    if _os.path.isfile(cwd_local) and cwd_local != resolved_sq:
        report["recall_db_path_drift"] = {
            "configured_workspace_db": resolved_sq,
            "cwd_local_db": cwd_local,
            "advice": (
                "a repo-local recall.db shadows the configured workspace index; recall "
                "may read a stale DB. Set MIND_MEM_WORKSPACE or remove the local index."
            ),
        }

    # Controlled-vocabulary declaration health (``v4.vocabulary``, default OFF).
    #
    # ``load_vocabularies`` is deliberately TOLERANT on the write path: a
    # malformed declaration is skipped with a logged warning so one typo in
    # mind-mem.json cannot take ingest down. That is the right default, and it
    # is also exactly how a broken vocabulary becomes invisible — the field
    # simply stops being enforced, and nothing at the write door can tell the
    # difference between "no vocabulary declared" and "the vocabulary did not
    # parse". doctor is where the tolerant path gets its loud counterpart: it
    # re-loads the SAME declarations in strict mode and reports what ingest is
    # silently dropping, plus which fields are actually being enforced.
    #
    # Probed once, quietly, with `is_enabled_quiet` — the AMBIENT resolver, and
    # deliberately not the workspace-first one. `load_vocabularies` gates itself
    # on `require_enabled`, which reads the ambient config, so a probe that
    # resolved the flag any other way could answer "on" for a surface the callee
    # then refuses: workspace-first here raised FeatureDisabledError straight out
    # of `mm doctor` the moment MIND_MEM_CONFIG named a different file. A probe
    # must ask the same question its callee will. With the flag off doctor
    # reports nothing about vocabularies: the key is simply absent, exactly as
    # before the surface existed.
    from .v4.feature_flags import is_enabled_quiet as _v4_quiet

    if _v4_quiet("vocabulary"):
        from .v4.vocabulary import WORKSPACE_FILE, VocabularyConfigError, load_vocabularies

        try:
            _vocabs = load_vocabularies(ws, strict=True)
        except VocabularyConfigError as exc:
            report["vocabularies"] = {
                "ok": False,
                "error": str(exc),
                "advice": (
                    f"a declaration in mind-mem.json 'vocabularies' or {WORKSPACE_FILE} does not "
                    "parse. The write path SKIPS malformed declarations rather than failing, so "
                    "the affected field is currently unenforced — fix the declaration or delete it."
                ),
            }
        else:
            report["vocabularies"] = {
                "ok": True,
                "declared_fields": sorted(_vocabs),
                "enforced_fields": sorted(f for f, v in _vocabs.items() if v.mode == "reject"),
                "flag_only_fields": sorted(f for f, v in _vocabs.items() if v.mode == "flag"),
            }

    # --migrate-recall-log: schema-drift fix
    if args.migrate_recall_log and sq_exists:
        try:
            sq = _sqlite3.connect(sq_path)
            cols = {r[1] for r in sq.execute("PRAGMA table_info(retrieval_log)").fetchall()}
            added: list[str] = []
            if "intent_type" not in cols:
                sq.execute("ALTER TABLE retrieval_log ADD COLUMN intent_type TEXT DEFAULT ''")
                added.append("intent_type")
            if "stage_counts" not in cols:
                sq.execute("ALTER TABLE retrieval_log ADD COLUMN stage_counts TEXT DEFAULT '{}'")
                added.append("stage_counts")
            try:
                sq.execute("CREATE INDEX IF NOT EXISTS idx_rlog_intent ON retrieval_log(intent_type)")
            except _sqlite3.OperationalError:
                pass
            sq.commit()
            sq.close()
            report["actions"].append({"migrate_recall_log": {"added_columns": added}})
        except Exception as exc:
            report["actions"].append({"migrate_recall_log": {"error": str(exc)}})

    # --rebuild-cache: copy PG-only blocks into SQLite.  Fix for #524 +
    # #525: create the recall.db + initialise the canonical `blocks`
    # schema if neither exists yet (this is the normal state for
    # PG-backed workspaces where the SQLite recall cache was never
    # created lazily).  Without this, --rebuild-cache silently no-ops
    # because of the `sq_exists` gate.
    if args.rebuild_cache and pg_only and bs is not None:
        try:
            import psycopg
            from psycopg import sql as _sql

            from .sqlite_index import _init_schema

            written = 0
            errors = 0
            _os.makedirs(_os.path.dirname(sq_path), exist_ok=True)
            sq = _sqlite3.connect(sq_path)
            _init_schema(sq)
            sq.commit()
            pg_schema = getattr(bs, "_schema", "public")
            pg_dsn = getattr(bs, "_dsn", "")
            blocks_id = _sql.Identifier(pg_schema, "blocks")
            with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
                cur.execute(
                    _sql.SQL("SELECT id, file_path, content, metadata, created_at FROM {tbl} WHERE active AND id = ANY(%s)").format(
                        tbl=blocks_id
                    ),
                    (list(pg_only),),
                )
                for bid, fpath, content, metadata, created_at in cur.fetchall():
                    md = metadata or {}
                    if isinstance(md, str):
                        try:
                            md = _json.loads(md)
                        except _json.JSONDecodeError:
                            md = {}
                    btype_raw = md.get("type") or md.get("Type") or (bid.split("-")[0] if "-" in bid else "block")
                    btype = {"D": "decision", "I": "incident", "C": "code", "A": "adr", "P": "perf"}.get(
                        btype_raw[:1].upper(), btype_raw.lower() or "block"
                    )
                    json_blob = _json.dumps(
                        {
                            "id": bid,
                            "content": content or "",
                            "metadata": md,
                            "created_at": created_at.isoformat() if created_at else "",
                        }
                    )
                    try:
                        sq.execute(
                            "INSERT OR REPLACE INTO blocks "
                            "(id, type, file, line, status, date, speaker, tags, dia_id, parent_id, json_blob) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                bid,
                                btype,
                                fpath or "",
                                0,
                                md.get("Status", md.get("status", "active")) or "active",
                                created_at.strftime("%Y-%m-%d") if created_at else "",
                                md.get("Speaker", "") or "",
                                _json.dumps(md.get("Tags", md.get("tags", []))) or "",
                                md.get("DiaId", "") or "",
                                md.get("ParentId", "") or "",
                                json_blob,
                            ),
                        )
                        # Fix for #525: also populate blocks_fts so `mm recall`
                        # finds these rows via FTS5 (the recall path queries the
                        # virtual table, not `blocks`).  Statement is the primary
                        # search field; fall back to content for blocks whose
                        # metadata only carries unstructured prose.
                        statement = md.get("Statement") or md.get("statement") or content or ""
                        title = md.get("Title") or md.get("Name") or ""
                        description = md.get("Description") or md.get("Summary") or ""
                        tags_str_fts = _json.dumps(md.get("Tags") or md.get("Keywords") or md.get("tags") or [])
                        context = md.get("Context") or md.get("Rationale") or ""
                        all_text = " ".join(str(v) for v in (statement, title, description, tags_str_fts, context) if v)
                        # idempotent: clear any prior FTS row for this bid first
                        sq.execute("DELETE FROM blocks_fts WHERE block_id = ?", (bid,))
                        sq.execute(
                            "INSERT INTO blocks_fts (block_id, statement, title, name, "
                            "description, tags, context, all_text) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (bid, statement, title, title, description, tags_str_fts, context, all_text),
                        )
                        written += 1
                    except _sqlite3.OperationalError:
                        errors += 1
            sq.commit()
            sq.close()
            report["actions"].append({"rebuild_cache": {"written": written, "errors": errors}})
        except Exception as exc:
            report["actions"].append({"rebuild_cache": {"error": str(exc)}})

    print(json.dumps(report, indent=2, default=str))
    # A malformed vocabulary declaration counts against health: the write path
    # skips it silently, so the affected field stops being enforced and nothing
    # else in the product will ever say so. Absent key (flag off) reads as
    # ``True`` here, so the exit code is unchanged for every workspace that has
    # not opted in.
    healthy = report.get("in_sync", False) and not report.get("fts_index_empty", False) and report.get("vocabularies", {}).get("ok", True)
    return 0 if healthy or args.rebuild_cache or args.migrate_recall_log else 1


def _cmd_token_rotate(args: argparse.Namespace) -> int:
    """Mint a new federation/HTTP transport token and emit the rotation hint.

    Token rotation primitive (roadmap v4.0.x federation hardening). The
    HTTP transport reads ``MIND_MEM_TOKENS`` (comma-separated) on every
    request after the server process receives an environment update. This
    command emits expiry-bearing entries for retiring credentials, so the
    grace window is enforced server-side. The command itself cannot update an
    already-running server's process environment.

    Output:
        ``new_token``  — the freshly minted token (192-bit url-safe)
        ``shell``      — the export statement the operator pastes to
                          ROTATE NOW (appends new token; keeps old(s)
                          for the grace window)
        ``shell_final`` — the export statement after the grace window
                          (drops the previous tokens)
        ``configured_tokens_after_rotate`` — raw expiry-bearing entries used
                          by ``shell``
        ``grace_seconds`` — the configured / default grace window

    The token itself is generated via ``secrets.token_urlsafe(24)`` —
    24 url-safe bytes = 192 bits of entropy. Operators with stricter
    requirements can pass ``--length`` (in url-safe bytes).
    """
    import json as _json
    import os as _os
    import secrets as _secrets
    import shlex as _shlex
    import time as _time

    from .token_expiry import is_expired, parse_token_entry

    length = max(16, int(args.length))
    grace_seconds = int(args.grace_seconds)
    if grace_seconds < 0:
        print("mm token rotate: --grace-seconds must be non-negative", file=sys.stderr)
        return 2
    now = _time.time()
    deadline = int(now) + grace_seconds
    new_token = _secrets.token_urlsafe(length)

    current_multi = _os.environ.get("MIND_MEM_TOKENS", "").strip()
    current_single = _os.environ.get("MIND_MEM_TOKEN", "").strip()

    existing: list[str] = []
    if current_multi:
        existing = [t.strip() for t in current_multi.split(",") if t.strip()]
    elif current_single:
        existing = [current_single]

    # Rotation set: new token canonical FIRST. Retiring credentials receive a
    # deadline no later than the requested grace period. Existing earlier
    # deadlines are preserved, and expired/malformed entries are discarded so
    # the command cannot resurrect a credential that has already died.
    configured_old: list[str] = []
    active_old: list[str] = []
    seen_values: set[str] = {new_token}
    for entry in existing:
        value, previous_expiry = parse_token_entry(entry)
        if not value or is_expired(entry, now=now):
            continue
        if value in seen_values:
            continue
        seen_values.add(value)
        if previous_expiry is None:
            expiry = deadline
        else:
            expiry = min(previous_expiry, deadline)
        configured_old.append(f"{value}|exp={expiry}")
        active_old.append(value)

    configured_set = [new_token, *configured_old]
    rotated_set = [new_token, *active_old]
    final_set = [new_token]

    report = {
        "new_token": new_token,
        "active_tokens_after_rotate": rotated_set,
        "active_tokens_after_grace": final_set,
        "configured_tokens_after_rotate": configured_set,
        "grace_seconds": grace_seconds,
        "shell": f"export MIND_MEM_TOKENS={_shlex.quote(','.join(configured_set))}",
        "shell_final": f"export MIND_MEM_TOKENS={_shlex.quote(','.join(final_set))}",
        "instructions": (
            "1. Apply the 'shell' export in the server process environment "
            "to authorise the new token "
            "while old tokens stay valid through the grace window.  "
            "2. Distribute the new_token to clients.  "
            "3. After grace_seconds, apply 'shell_final' in that same "
            "server environment to drop the old tokens.  A child `mm "
            "token rotate` process cannot update an already-running "
            "server's environment; reconfigure or restart the server "
            "process as required.  The HTTP transport reads "
            "MIND_MEM_TOKENS on each request after the process receives "
            "the change."
        ),
    }
    print(_json.dumps(report, indent=2))
    return 0


def _cmd_anchor(args: argparse.Namespace) -> int:
    """Report — and optionally admit — corpus blocks the ledger never landed.

    The operator door for the ``unanchored_blocks`` verify row. A corpus
    written before write scopes existed, or edited by hand, holds blocks
    that recall serves and no chain entry accounts for; this admits them
    in one governed batch rather than leaving the choice between a
    permanently-red verifier and deleting real content.

    Reports by default and writes only with ``--apply``, because the
    batch it opens is a real governed write over real content and an
    operator should see the id list before it lands.
    """
    from mind_mem.anchoring import restamp_unanchored, unanchored_report

    ws = args.workspace
    report = unanchored_report(ws)
    limit = args.limit if args.limit and args.limit > 0 else None

    if not args.apply:
        # Hand the already-computed ids back rather than letting the dry run
        # walk the corpus a second time to reach the same answer.
        planned = restamp_unanchored(ws, ids=report.unanchored, limit=limit, dry_run=True)
        payload = {
            "applied": False,
            "unanchored": len(report.unanchored),
            "corpus_blocks": report.corpus_blocks,
            "files_scanned": report.files_scanned,
            "truncated_scopes": report.truncated_scopes,
            "would_anchor": list(planned.anchored),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"{len(report.unanchored)} of {report.corpus_blocks} corpus block(s) "
                f"are not anchored ({report.files_scanned} file(s) scanned)"
            )
            if report.over_reports:
                print(f"note: {report.truncated_scopes} close record(s) listed their ids truncated, so this count is an upper bound")
            for bid in planned.anchored[:20]:
                print(f"  {bid}")
            if len(planned.anchored) > 20:
                print(f"  … and {len(planned.anchored) - 20} more")
            print("\nre-run with --apply to admit them under a restamp batch")
        return 0

    result = restamp_unanchored(ws, actor=args.actor, limit=limit)
    payload = {
        "applied": True,
        "anchored": list(result.anchored),
        "skipped": list(result.skipped),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"anchored {len(result.anchored)} block(s); {len(result.skipped)} could not be resolved in the store")
    # A block the store could not resolve is a corpus id with no block
    # behind it — reported, never invented, and worth a non-zero exit so
    # a script does not read a partial pass as a full one.
    return 1 if result.skipped else 0


# ---------------------------------------------------------------------------
# chain — evidence-chain damage census and re-anchor recovery
# ---------------------------------------------------------------------------

#: The recovery declined and nothing on disk changed. Distinct from
#: argparse's usage exit (2) so a script can tell "you asked wrong" from
#: "there was nothing to do".
_CHAIN_REFUSED: Final[int] = 3

#: The recovery tried and could not finish — an unwritable archive, a lock
#: nobody released. Separate from a refusal: something went wrong rather
#: than being declined.
_CHAIN_BAD_REQUEST: Final[int] = 2

#: A damage census found breaks. ``chain survey`` exits with this so it can
#: be used as a gate; ``chain recover`` never does.
_CHAIN_DAMAGED: Final[int] = 1


def _chain_store_path(args: argparse.Namespace) -> str:
    """The evidence store the ``chain`` verbs act on.

    ``--store`` wins so a recovery can be rehearsed against a copy before
    it is run against the workspace — the only safe way to try this, since
    the operation retires a ledger.
    """
    store: str = getattr(args, "store", "") or ""
    if store:
        return os.path.realpath(os.path.expanduser(store))
    workspace: str = getattr(args, "workspace", "") or "."
    return os.path.join(os.path.realpath(os.path.expanduser(workspace)), "memory", "evidence_chain.jsonl")


def _print_damage_census(survey: Any, store: str, limit: int = 20) -> None:
    """Print what a survey found, in line order, most useful facts first."""
    print(f"store: {store}")
    if survey.records == 0:
        print("  no evidence record found")
        return
    print(f"  records:  {survey.records} ({survey.byte_size} bytes, sha256 {survey.sha256})")
    print(f"  head:     {survey.head_hash}")
    if not survey.is_damaged:
        print("  verdict:  intact — links unbroken from genesis to head")
        return
    print(
        f"  verdict:  DAMAGED — {len(survey.breaks)} break(s), "
        f"first at line {survey.first_break_line}, last at line {survey.last_break_line}"
    )
    for kind, count in survey.census.items():
        if count:
            print(f"    {kind:<22} {count}")
    print("  breaks:")
    for brk in survey.breaks[:limit]:
        print(f"    line {brk.line:<6} {brk.kind:<22} expected {brk.expected_previous[:16]}… got {brk.found_previous[:16]}…")
    if len(survey.breaks) > limit:
        print(f"    … and {len(survey.breaks) - limit} more (--limit 0 for all)")


def _cmd_chain_survey(args: argparse.Namespace) -> int:
    """``mm chain survey`` — read the evidence store and report every break.

    Read-only in the strict sense: it opens the file, takes no lock,
    creates nothing, and writes nothing. Safe on a live workspace and safe
    on a store no ``EvidenceChain`` can load, which is the case it exists
    for — a forked store loads zero records, so ``mind-mem-verify`` can say
    only "compromised" while this says how much and where.

    Exits 1 when the chain is damaged so it can be used as a gate.
    """
    from mind_mem.evidence_recovery import survey_chain_file

    store = _chain_store_path(args)
    if not os.path.isfile(store):
        print(f"error: no evidence store at {store}", file=sys.stderr)
        return _CHAIN_REFUSED

    survey = survey_chain_file(store)
    if args.json:
        payload = survey.to_dict()
        if args.limit:
            payload["breaks"] = payload["breaks"][: args.limit]
        print(json.dumps(payload, indent=2))
    else:
        _print_damage_census(survey, store, limit=args.limit if args.limit else len(survey.breaks))
    return _CHAIN_DAMAGED if survey.is_damaged else 0


def _cmd_chain_verify_archive(args: argparse.Namespace) -> int:
    """``mm chain verify-archive`` — re-hash every archive the anchors attest.

    Recovery records an archive's sha256 in a tamper-evident record, and until
    this verb existed nothing ever read it back: deleting the archive left
    ``verify_chain`` returning clean and a survey reporting "intact", because
    the anchor named a file that was gone and no code looked. Recorded evidence
    with no check behind it is a note, not tamper-evidence.

    Read-only. Exits 1 if any archive is missing, unreadable or does not hash
    to what its anchor committed to, so it can be used as a gate.

    A store with NO anchors exits 1 as well, and says so: reporting "nothing to
    check" as success is how a vacuous pass gets read as a clean bill.
    """
    from mind_mem.evidence_recovery import ARCHIVE_OK, verify_archives

    store = _chain_store_path(args)
    if not os.path.isfile(store):
        print(f"error: no evidence store at {store}", file=sys.stderr)
        return _CHAIN_REFUSED

    checks = verify_archives(store)
    if args.json:
        print(json.dumps([dataclasses.asdict(c) for c in checks], indent=2))
    else:
        if not checks:
            print(f"no recovery anchors in {store} — nothing attests an archive, so nothing was checked")
        for c in checks:
            print(f"  {c.status:10} {c.archive_name or '(unnamed)'}")
            if c.status != ARCHIVE_OK:
                print(f"             {c.detail}")
                print(f"             expected sha256 {c.expected_sha256[:32]}...")
                if c.actual_sha256:
                    print(f"             actual   sha256 {c.actual_sha256[:32]}...")
    if not checks:
        return _CHAIN_DAMAGED
    return 0 if all(c.status == ARCHIVE_OK for c in checks) else _CHAIN_DAMAGED


def _cmd_chain_witness(args: argparse.Namespace) -> int:
    """``mm chain witness`` — the canonical governed baseline-witness writer.

    A legacy recovery anchor minted before the baseline keys existed carries no
    companion baseline, so the cross-ledger check convicts it. The boundary that
    would bind it CANNOT be inferred from the clock: a row appended after the
    seal and stamped before it inverts a timestamp bracket, making it refuse the
    true boundary and accept N+1. So the boundary is fixed by an operator, on the
    record, and this is the only writer that does it.

    Two steps, deliberately separate, because the operator must be the one who
    pins the trust root:

      1. WITHOUT --confirm: read the live companion prefix, build the witness,
         print it and its digest. Nothing is written. The operator reviews the
         count against an independently established receipt and pins the digest
         into mind-mem.json under recovery.boundary_witness_pins.
      2. WITH --confirm: append the attestation carrying that witness content
         plus both denials. The verifier will later re-derive everything and
         check the content against the PINNED digest -- so an attestation that
         quietly changed the count cannot pass, because it cannot reproduce a
         digest it did not author.

    The writer never pins its own digest. If it did, the attestation would be
    supplying its own trust root and the whole exercise would be circular.
    """

    from mind_mem import boundary_witness as bw
    from mind_mem.cross_ledger import _archive_matches
    from mind_mem.evidence_objects import EvidenceAction, EvidenceChain
    from mind_mem.evidence_recovery import (
        ATTESTS_ANCHOR_HASH_KEY,
        ATTESTS_ANCHOR_ID_KEY,
        BASELINE_VERB,
        COMPANION_ENTRIES_KEY,
        COMPANION_PRESENT_KEY,
        COMPANION_TAIL_KEY,
        DENIES_PREDECESSOR_KEY,
        RECOVERY_ACTION,
        RECOVERY_VERB,
        RECOVERY_VERB_KEY,
        TRUST_RESTORED_KEY,
    )
    from mind_mem.mind_filelock import FileLock, LockTimeout

    store = _chain_store_path(args)
    if not os.path.isfile(store):
        print(f"error: no evidence store at {store}", file=sys.stderr)
        return _CHAIN_REFUSED

    status, length, _tail = bw.companion_status(store)
    if status == bw.COMPANION_CORRUPT:
        print("error: the companion hash chain will not open; refusing to witness a boundary over it", file=sys.stderr)
        return _CHAIN_REFUSED
    if status == bw.COMPANION_ABSENT:
        print("error: no companion hash chain beside this store; there is no prefix to bind", file=sys.stderr)
        return _CHAIN_REFUSED

    count = int(args.entries) if args.entries is not None else length
    if count < 0 or count > length:
        print(f"error: --entries {count} is outside the companion chain (length {length})", file=sys.stderr)
        return _CHAIN_REFUSED
    tail = bw._prefix_tail(store, count)
    if tail is None:
        print("error: the companion prefix could not be read", file=sys.stderr)
        return _CHAIN_REFUSED

    # Prepare the witness from an anchor read under the store lock. This first
    # lock covers only the lookup. Identity and chain checks below validate the
    # preparation; the transaction at confirmation revalidates the anchor,
    # archive, companion prefix and governed pin before appending under one lock.
    anchor_rec = None
    try:
        with FileLock(store, timeout=30.0):
            with open(store, encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if isinstance(rec, dict) and rec.get("evidence_id") == args.anchor_id:
                        anchor_rec = rec
                        break
    except LockTimeout:
        print("error: the evidence store is locked by another writer; try again", file=sys.stderr)
        return _CHAIN_REFUSED
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"error: the evidence store could not be read ({exc.__class__.__name__})", file=sys.stderr)
        return _CHAIN_REFUSED
    if anchor_rec is None:
        print(f"error: no record {args.anchor_id} in this store", file=sys.stderr)
        return _CHAIN_REFUSED
    if anchor_rec.get("evidence_hash") != args.anchor_hash:
        print("error: --anchor-hash does not match that record's evidence hash", file=sys.stderr)
        return _CHAIN_REFUSED
    if anchor_rec.get("action") != RECOVERY_ACTION.value:
        print(
            f"error: that record's action is {anchor_rec.get('action')!r}, not a recovery action",
            file=sys.stderr,
        )
        return _CHAIN_REFUSED
    meta = anchor_rec.get("metadata")
    if not isinstance(meta, dict):
        # A list or scalar here is malformed, not empty. `or {}` would have
        # normalised it into "no verb" and produced a misleading refusal.
        print("error: that record's metadata is malformed", file=sys.stderr)
        return _CHAIN_REFUSED
    if meta.get(RECOVERY_VERB_KEY) != RECOVERY_VERB:
        print("error: that record is not a recovery anchor; only an anchor can be witnessed", file=sys.stderr)
        return _CHAIN_REFUSED
    anchor_archive = {k: meta.get(k) for k in ("archived_chain", "archived_sha256", "archived_bytes")}
    if not anchor_archive.get("archived_chain"):
        print(f"error: anchor {args.anchor_id} names no archive", file=sys.stderr)
        return _CHAIN_REFUSED
    _ok, _bad = EvidenceChain(store_path=store).verify_chain()
    if not _ok:
        print(f"error: the evidence chain does not verify ({_bad}); refusing to append", file=sys.stderr)
        return _CHAIN_REFUSED

    content = {
        "anchor_id": args.anchor_id,
        "anchor_hash": args.anchor_hash,
        "prefix_count": count,
        "prefix_tail": tail,
        "authority": args.authority,
        "trust_assumption": args.trust_assumption,
    }
    digest = bw.witness_digest(content)
    if not digest:
        print("error: the witness is malformed; every field is required", file=sys.stderr)
        return _CHAIN_REFUSED

    def _receipt(written: bool) -> None:
        """Describe what HAPPENED, never what was requested.

        This emitted written=bool(args.confirm) BEFORE the pin check and before
        chain.create, so a refusal published a successful-write receipt for an
        attestation that does not exist. Any consumer of that JSON would record
        a write that never occurred.
        """
        print(json.dumps({"witness": content, "digest": digest, "written": written}, indent=2))

    if not args.json:
        print(f"  anchor            {args.anchor_id}")
        print(f"  companion prefix  {count} of {length} entries")
        print(f"  prefix tail       {tail[:32]}...")
        print(f"  authority         {args.authority}")
        print(f"  witness digest    {digest}")
        print()
        print("  Pin this digest under governance before it means anything:")
        print(f'    mind-mem.json -> {{"recovery": {{"boundary_witness_pins": {{"{args.anchor_id}": "{digest}"}}}}}}')

    if not args.confirm:
        if args.json:
            _receipt(False)
        else:
            print("\n  (nothing written; re-run with --confirm to append the attestation)")
        return 0

    pinned = bw.governed_witness_pin(store, args.anchor_id)
    if not pinned:
        print("\nerror: no governed pin for this anchor; pin the digest first, then --confirm", file=sys.stderr)
        if args.json:
            _receipt(False)
        return _CHAIN_REFUSED
    if pinned != digest:
        print("\nerror: the governed pin does not match this witness; refusing to write", file=sys.stderr)
        if args.json:
            _receipt(False)
        return _CHAIN_REFUSED

    # AUTHORITATIVE REVALIDATION, inside the same held lock as the append.
    # Everything checked above was checked against state that could since have
    # moved: root reproduced exactly that, mutating the governed pin between its
    # read and the append and getting rc=0 with written=true while both
    # verifiers rejected the result. The checks below are re-derived against the
    # state this record will actually link to.
    #
    # LIMIT: this binds writers that take this lock. No current writer of
    # mind-mem.json does (baseline_snapshot, accountability_views,
    # accountability_dashboard, event_fanout all write it lock-free), so the pin
    # re-read here is last-moment DETECTION, not mutual exclusion. Stated rather
    # than promised.
    def _revalidate(txn) -> str:
        # Uses the transaction's own validated snapshot rather than re-reading
        # the file: re-reading asks a different question than "what will this
        # record link to", and the earlier version took txn and ignored it.
        rec = next(
            (r for r in txn.records() if r.evidence_id == args.anchor_id),
            None,
        )
        if rec is None:
            return "the anchor is no longer in the chain"
        if rec.evidence_hash != args.anchor_hash:
            return "the anchor's evidence hash changed"
        if rec.action != RECOVERY_ACTION:
            return "the anchor's action changed"
        m = rec.metadata
        if not isinstance(m, dict) or m.get(RECOVERY_VERB_KEY) != RECOVERY_VERB:
            return "the anchor is no longer a recovery anchor"
        for key in ("archived_chain", "archived_sha256", "archived_bytes"):
            if m.get(key) != anchor_archive.get(key):
                return "the anchor's archive binding changed"
        # ONE archive contract. The previous version re-hashed here by hand and
        # checked the digest only, so it could drift from the canonical rule
        # that also rejects a non-basename path and a malformed byte length.
        ok, why = _archive_matches(store, m)
        if not ok:
            return why
        st, ln, _t = bw.companion_status(store)
        if st != bw.COMPANION_PRESENT:
            return f"the companion hash chain is {st}"
        if count > ln or bw._prefix_tail(store, count) != tail:
            return "the companion prefix changed"
        now = bw.governed_witness_pin(store, args.anchor_id)
        if not now:
            return "the governed pin disappeared"
        if now != digest:
            return "the governed pin changed after validation"
        return ""

    chain = EvidenceChain(store_path=store)
    try:
        with chain.transaction() as txn:
            why = _revalidate(txn)
            if why:
                print(f"error: {why}; refusing to append", file=sys.stderr)
                if args.json:
                    _receipt(False)
                return _CHAIN_REFUSED
            txn.create(
                action=EvidenceAction.ROLLBACK,
                actor=args.authority,
                target_block_id=args.anchor_id,
                target_file="",
                metadata={
                    RECOVERY_VERB_KEY: BASELINE_VERB,
                    ATTESTS_ANCHOR_ID_KEY: args.anchor_id,
                    ATTESTS_ANCHOR_HASH_KEY: args.anchor_hash,
                    COMPANION_PRESENT_KEY: True,
                    COMPANION_ENTRIES_KEY: count,
                    COMPANION_TAIL_KEY: tail,
                    DENIES_PREDECESSOR_KEY: True,
                    TRUST_RESTORED_KEY: False,
                    bw.WITNESS_CONTENT_KEY: content,
                    **anchor_archive,
                },
            )
    except Exception as exc:  # noqa: BLE001 -- ANY append failure must not report success
        print(f"error: the attestation could not be appended ({exc.__class__.__name__})", file=sys.stderr)
        if args.json:
            _receipt(False)
        return _CHAIN_REFUSED
    if args.json:
        _receipt(True)  # only now: the record is persisted
    else:
        print("\n  attestation appended. The sealed history remains untrusted and unverifiable.")
    return 0


def _cmd_chain_recover(args: argparse.Namespace) -> int:
    """``mm chain recover`` — seal a damaged chain and re-anchor it.

    Prints the damage census first, every time, including on the run that
    acts: an operator retiring a governance ledger sees what is being
    retired before it happens, not in a summary afterwards.

    Without ``--confirm`` this is a report and nothing else. With it, the
    damaged file is archived byte-for-byte and the store is replaced by a
    single anchor record naming that archive and its sha256. No stored
    hash is rewritten, no record is dropped, and the archive keeps failing
    to verify — the break is made permanent, not repaired.
    """
    from mind_mem.evidence_recovery import ChainRecoveryRefused, recover_chain, survey_chain_file
    from mind_mem.mind_filelock import LockTimeout

    store = _chain_store_path(args)
    if not os.path.isfile(store):
        print(f"error: no evidence store at {store}", file=sys.stderr)
        return _CHAIN_REFUSED

    survey = survey_chain_file(store)
    if not args.json:
        _print_damage_census(survey, store)

    if not survey.is_damaged:
        print(
            "refused: this chain verifies clean — recovery seals a broken history, it is not a tidy-up",
            file=sys.stderr,
        )
        return _CHAIN_REFUSED

    if not args.confirm:
        print(
            f"\nnothing was written. Re-run with --confirm to archive these {survey.records} record(s) "
            f"beside the store and start a new segment anchored to their sha256.",
        )
        return 0

    try:
        result = recover_chain(
            store,
            actor=args.actor,
            reason=args.reason,
            confirm=True,
            expected_sha256=args.expect_sha256,
        )
    except ChainRecoveryRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return _CHAIN_REFUSED
    except (OSError, LockTimeout) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _CHAIN_BAD_REQUEST

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"\narchived {result.archived_records} record(s) to {result.archive_path}")
        print(f"  sha256:  {result.archive_sha256}")
        print("  mode:    read-only; the archive still fails to verify, which is the point")
        print(f"anchored a new segment at {store}")
        print(f"  anchor:  {result.anchor.evidence_id}")
        print("  links from genesis; its payload_hash IS the archive digest above")
    return 0


def _cmd_verify_model(args: argparse.Namespace) -> int:
    from mind_mem.model_signing import ED25519_PUBLIC_KEY_BYTES, verify_model

    pk: bytes | None = None
    if args.pubkey:
        try:
            pk = _read_keyfile(args.pubkey, ED25519_PUBLIC_KEY_BYTES, "public key")
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    try:
        result = verify_model(args.path, public_key=pk)
    except NotADirectoryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        out = {
            "passed": result.passed,
            "manifest_sha256": result.manifest_sha256,
            "error_kind": result.error_kind,
            "error_detail": result.error_detail,
        }
        print(json.dumps(out, indent=2))
    else:
        if result.passed:
            print(f"OK  manifest sha256: {result.manifest_sha256}")
        else:
            print(f"FAIL [{result.error_kind}] {result.error_detail}", file=sys.stderr)
    return 0 if result.passed else 1


def _cmd_self_update(args: argparse.Namespace) -> int:
    """Check PyPI for a newer mind-mem and upgrade this install (thin wrapper).

    Delegates entirely to :mod:`mind_mem.self_update`, which is stdlib-only
    and has zero coupling to the recall/evidence/scoring layers.
    """
    from mind_mem import self_update

    return self_update.cmd_self_update(args)


# ---------------------------------------------------------------------------
# Compliance — redaction, provenance policy, deterministic export
#
# Exit codes across this family:
#   0  the surface ran and the corpus satisfied the policy
#   1  the corpus does NOT satisfy a `required` policy (a finding, not an error)
#   2  the caller asked for something that does not exist (policy, format, date)
#   3  the feature is off for this workspace
#   4  a `reject`-mode workspace refused the text
# ---------------------------------------------------------------------------

#: Mirror of :data:`mind_mem.compliance.export.FORMATS`, held as a literal so
#: that building the parser does not import the compliance package on every
#: ``mm`` invocation — an OFF feature must not cost the CLI an import. The two
#: are asserted equal by ``tests/test_compliance_export.py``, so the mirror
#: cannot drift silently.
_EXPORT_FORMATS: tuple[str, ...] = ("jsonl", "markdown")

_COMPLIANCE_DISABLED = 3
_COMPLIANCE_BAD_REQUEST = 2
_COMPLIANCE_REFUSED = 4


def _compliance_detector_refusal(*, json_output: bool, target: str = "") -> int:
    """Report a detector execution failure without exposing plugin details."""
    if json_output:
        payload: dict[str, object] = {
            "error": "compliance_detector_failed",
            "reason": "Configured detector could not complete valid screening; operation refused.",
        }
        if target:
            payload["target"] = target
        print(json.dumps(payload, indent=2))
    else:
        print(
            "error: compliance_detector_failed: configured detector could not complete valid screening; operation refused.",
            file=sys.stderr,
        )
    return _COMPLIANCE_REFUSED


def _compliance_text(args: argparse.Namespace) -> tuple[str, str]:
    """``(text, label)`` for the ``--file`` / ``--text`` pair.

    ``--text`` is labelled ``(stdin)``-style rather than given a path, so
    an audit entry never claims a file that does not exist.
    """
    if getattr(args, "file", ""):
        path = os.path.expanduser(args.file)
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read(), path
    return str(args.text or ""), "(inline)"


def _compliance_mode_or_refuse(workspace: str) -> tuple[str, int]:
    """Resolve the redaction mode, or explain how to turn the surface on."""
    from mind_mem.compliance.redaction import MODE_OFF, RedactionConfigError, resolve_mode

    try:
        mode = resolve_mode(workspace)
    except RedactionConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return "", _COMPLIANCE_BAD_REQUEST
    if mode == MODE_OFF:
        print(
            'error: redaction is disabled for this workspace. Enable via mind-mem.json: "v4": { "redaction": { "enabled": true } }',
            file=sys.stderr,
        )
        return "", _COMPLIANCE_DISABLED
    return mode, 0


def _cmd_compliance_detectors(args: argparse.Namespace) -> int:
    """``mm compliance detectors`` — what the chain would run, and why it is complete.

    Reads the registry, which every concrete detector joins by existing.
    A detector missing from this list is a detector that does not exist.
    """
    from mind_mem.compliance.detectors import registered_detectors

    rows = [{"name": d.name, "category": d.category, "class": type(d).__qualname__} for d in registered_detectors()]
    if args.json:
        print(json.dumps({"detectors": rows, "count": len(rows)}, indent=2))
    else:
        for row in rows:
            print(f"{row['name']:<20} {row['category']:<8} {row['class']}")
        print(f"\n{len(rows)} registered detector(s)")
    return 0


def _cmd_compliance_scan(args: argparse.Namespace) -> int:
    """``mm compliance scan`` — report findings without changing or recording anything."""
    from mind_mem.compliance.detectors import DetectorSpecError
    from mind_mem.compliance.redaction import MODE_FLAG, RedactionConfigError, redact, redaction_chain_for_workspace

    workspace = _workspace()
    mode, code = _compliance_mode_or_refuse(workspace)
    if code:
        return code
    try:
        chain = redaction_chain_for_workspace(workspace)
    except RedactionConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_BAD_REQUEST
    try:
        text, label = _compliance_text(args)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_BAD_REQUEST

    # Always MODE_FLAG: `scan` is the read-only verb, so it never rewrites
    # and never appends to the ledger, whatever the workspace's own mode is.
    try:
        result = redact(text, mode=MODE_FLAG, detectors=chain)
    except DetectorSpecError:
        return _compliance_detector_refusal(json_output=args.json, target=label)
    if args.json:
        print(json.dumps({"target": label, "workspace_mode": mode, **result.to_dict()}, indent=2))
    else:
        print(result.summary())
        for finding in result.findings:
            print(f"  {finding.detector:<20} {finding.category:<8} [{finding.start}:{finding.end}]")
    return 0


def _cmd_compliance_redact(args: argparse.Namespace) -> int:
    """``mm compliance redact`` — rewrite, and record the rewrite in the ledger.

    The redaction half only. The provenance policy is deliberately not
    consulted here: this verb takes a document, not a pending block, so it
    has no attribution to judge and refusing it for missing ``ActorId``
    would be refusing the wrong thing. ``mm compliance screen`` is the verb
    that runs both controls.
    """
    from mind_mem.compliance.audit import record_redaction
    from mind_mem.compliance.detectors import DetectorSpecError
    from mind_mem.compliance.redaction import MODE_REDACT, RedactionConfigError, RedactionRefused, redact, redaction_chain_for_workspace

    workspace = _workspace()
    mode, code = _compliance_mode_or_refuse(workspace)
    if code:
        return code
    try:
        chain = redaction_chain_for_workspace(workspace)
    except RedactionConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_BAD_REQUEST
    try:
        text, label = _compliance_text(args)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_BAD_REQUEST

    target = args.target or label
    try:
        result = redact(text, mode=mode, detectors=chain)
    except DetectorSpecError:
        return _compliance_detector_refusal(json_output=args.json, target=target)
    except RedactionRefused as exc:
        # A `reject` workspace refused the text. The refusal is still an
        # event worth a ledger entry -- "we were asked to store this and
        # said no" is exactly the record a compliance reviewer wants.
        record_redaction(workspace, exc.result, target=target, agent=args.agent)
        print(f"error: {exc}", file=sys.stderr)
        if args.json:
            print(json.dumps({"target": target, "refused": True, **exc.result.to_dict()}, indent=2))
        return _COMPLIANCE_REFUSED

    entry = record_redaction(workspace, result, target=target, agent=args.agent)

    if args.in_place and mode == MODE_REDACT:
        if not getattr(args, "file", ""):
            print("error: --in-place needs --file", file=sys.stderr)
            return _COMPLIANCE_BAD_REQUEST
        with open(os.path.expanduser(args.file), "w", encoding="utf-8") as handle:
            handle.write(result.text)

    if args.json:
        payload = {"target": target, "in_place": bool(args.in_place), "audit_seq": entry.seq if entry else None, **result.to_dict()}
        print(json.dumps(payload, indent=2))
    elif args.in_place:
        print(result.summary())
    else:
        sys.stdout.write(result.text)
    return 0


def _cmd_compliance_screen(args: argparse.Namespace) -> int:
    """``mm compliance screen`` — the full pre-write door, provenance first.

    This is the verb a hook or an agent runs before writing: it refuses on
    missing attribution under a ``required`` policy, refuses on a finding
    under a ``reject`` policy, and otherwise prints the text that may be
    written, having recorded the pass in the ledger.
    """
    from mind_mem.compliance.detectors import DetectorSpecError
    from mind_mem.compliance.prewrite import PreWritePolicy, screen
    from mind_mem.compliance.provenance_policy import ProvenanceConfigError, ProvenanceRequired
    from mind_mem.compliance.redaction import RedactionConfigError, RedactionRefused

    workspace = _workspace()
    try:
        policy = PreWritePolicy.resolve(workspace)
    except (ProvenanceConfigError, RedactionConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_BAD_REQUEST
    if policy.inert:
        print(
            'error: no compliance control is on for this workspace. Enable via mind-mem.json: "v4": { "redaction": { "enabled": true } } '
            'and/or { "provenance": { "enabled": true, "policy": "required" } }',
            file=sys.stderr,
        )
        return _COMPLIANCE_DISABLED
    try:
        text, label = _compliance_text(args)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_BAD_REQUEST

    provenance = {
        "ActorId": args.actor_id,
        "ActorRole": args.actor_role,
        "SessionId": args.session_id,
        "ToolId": args.tool_id,
        "Purpose": args.purpose,
    }
    target = args.target or label
    try:
        screening = screen(text, policy=policy, provenance=provenance, target=target, agent=args.agent, record=True)
    except ProvenanceRequired as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.json:
            print(json.dumps({"target": target, "refused": "provenance", **exc.decision.to_dict()}, indent=2))
        return _COMPLIANCE_REFUSED
    except RedactionRefused as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.json:
            print(json.dumps({"target": target, "refused": "redaction", **exc.result.to_dict()}, indent=2))
        return _COMPLIANCE_REFUSED
    except DetectorSpecError:
        return _compliance_detector_refusal(json_output=args.json, target=target)

    if args.json:
        print(json.dumps({"target": target, "policy": policy.to_dict(), **screening.to_dict()}, indent=2))
    else:
        for warning in screening.provenance.warnings:
            print(warning, file=sys.stderr)
        sys.stdout.write(screening.text)
    return 0


def _cmd_compliance_provenance(args: argparse.Namespace) -> int:
    """``mm compliance provenance`` — how much of the admitted corpus is attributed.

    Exit 1 when the policy is ``required`` and any admitted block is
    missing a required field: a policy that reports a violation and exits
    0 is a report, not a policy.
    """
    from mind_mem.compliance.export import load_admitted_blocks
    from mind_mem.compliance.provenance_policy import (
        POLICY_OFF,
        POLICY_REQUIRED,
        ProvenanceConfigError,
        evaluate_provenance,
        resolve_policy,
        resolve_required_fields,
    )

    workspace = _workspace()
    try:
        policy = resolve_policy(workspace)
        required = resolve_required_fields(workspace) if policy != POLICY_OFF else ()
    except ProvenanceConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_BAD_REQUEST
    if policy == POLICY_OFF:
        print(
            "error: the provenance policy is off for this workspace. Enable via mind-mem.json: "
            '"v4": { "provenance": { "enabled": true, "policy": "required" } }',
            file=sys.stderr,
        )
        return _COMPLIANCE_DISABLED

    admitted, withheld = load_admitted_blocks(workspace)
    rows: list[dict[str, Any]] = []
    for block in admitted:
        decision = evaluate_provenance(block, policy=policy, required=required)
        if decision.missing:
            rows.append({"id": str(block.get("_id") or ""), "source": str(block.get("_source") or ""), "missing": list(decision.missing)})
    rows.sort(key=lambda r: (r["source"], r["id"]))

    listed = rows if args.verbose else rows[:20]
    report: dict[str, Any] = {
        "policy": policy,
        "required": list(required),
        "admitted_blocks": len(admitted),
        "withheld_count": withheld,
        "blocks_missing_provenance": len(rows),
        "blocks": listed,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"policy={policy} required={','.join(required)} admitted={len(admitted)} withheld={withheld} missing={len(rows)}")
        for row in listed:
            print(f"  {row['source']}::{row['id']} missing {','.join(row['missing'])}")
    return 1 if (policy == POLICY_REQUIRED and rows) else 0


def _cmd_receipt_export(args: argparse.Namespace) -> int:
    """Capture the local served-ledger receipt to a new file."""
    from mind_mem.retrieval_receipts import RECEIPT_SCHEMA, ReceiptError, write_receipt

    try:
        written = write_receipt(
            _workspace(),
            args.out,
            max_bytes=args.max_bytes,
            max_rows=args.max_rows,
        )
    except (ReceiptError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"bytes": written, "schema": RECEIPT_SCHEMA, "status": "exported"}, sort_keys=True, separators=(",", ":")))
    return 0


def _cmd_receipt_verify(args: argparse.Namespace) -> int:
    """Verify a receipt package from a regular file or bounded stdin."""
    from mind_mem.retrieval_receipts import DEFAULT_MAX_PACKAGE_BYTES, ReceiptError, verify_receipt

    try:
        if not isinstance(args.max_package_bytes, int) or args.max_package_bytes <= 0 or args.max_package_bytes > DEFAULT_MAX_PACKAGE_BYTES:
            report = {
                "checks": {},
                "reason": f"max_package_bytes must be a positive integer no greater than {DEFAULT_MAX_PACKAGE_BYTES}",
                "scope": "local",
                "status": "malformed",
            }
        else:
            if args.stdin:
                source: bytes | Path = sys.stdin.buffer.read(args.max_package_bytes + 1)
            else:
                source = Path(args.input)
            report = verify_receipt(
                source,
                expected_manifest_sha256=args.expected_manifest_sha256,
                max_package_bytes=args.max_package_bytes,
            )
    except (ReceiptError, OSError, ValueError) as exc:
        report = {"checks": {}, "reason": str(exc), "scope": "local", "status": "unavailable"}
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return 0 if report.get("status") == "locally_consistent" else 1


def _cmd_export(args: argparse.Namespace) -> int:
    """``mm export`` — write a deterministic compliance bundle.

    Two runs over an unchanged corpus produce byte-identical output; that
    is the property that makes the bundle evidence rather than a dump, and
    ``tests/test_compliance_export.py`` asserts it against a positive
    control that shows the comparison can fail.
    """
    from datetime import date as _date

    from mind_mem.compliance.detectors import DetectorSpecError
    from mind_mem.compliance.export import UnknownExportPolicyError, build_bundle, render_bundle
    from mind_mem.compliance.redaction import RedactionConfigError, redaction_chain_for_workspace
    from mind_mem.v4.feature_flags import FeatureDisabledError

    workspace = _workspace()
    since = None
    if args.since:
        try:
            since = _date.fromisoformat(args.since)
        except ValueError:
            print(f"error: --since {args.since!r} is not an ISO date (YYYY-MM-DD)", file=sys.stderr)
            return _COMPLIANCE_BAD_REQUEST
    try:
        chain = redaction_chain_for_workspace(workspace)
    except RedactionConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_BAD_REQUEST

    try:
        bundle = build_bundle(workspace, policy=args.policy, since=since, fmt=args.format, detectors=chain)
    except FeatureDisabledError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_DISABLED
    except DetectorSpecError:
        return _compliance_detector_refusal(json_output=False)
    except (UnknownExportPolicyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _COMPLIANCE_BAD_REQUEST

    payload = render_bundle(bundle)
    if args.out and args.out != "-":
        out_path = os.path.expanduser(args.out)
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "wb") as handle:
            handle.write(payload)
        print(json.dumps({"out": out_path, "bytes": len(payload), **bundle.envelope}, indent=2))
    else:
        sys.stdout.write(payload.decode("utf-8"))
    return 0


def _cmd_recompact(args: argparse.Namespace) -> int:
    """Build a bounded H1 proposal; staging still requires operator review."""
    from mind_mem.recompact_cli import RecompactError, compressor_for, make_recompact_proposal, stage_recompact_proposal
    from mind_mem.recompaction import RecompactionConfig

    workspace = os.path.realpath(args.workspace or _workspace())
    try:
        payload = make_recompact_proposal(
            workspace,
            args.block_id,
            compressor=compressor_for(args.compressor, args.model),
            config=RecompactionConfig(max_iterations=args.max_iterations, min_retention_ratio=args.min_retention_ratio),
            limit=args.limit,
            dream=args.dream,
        )
        if args.stage:
            provenance = {
                key: value
                for key, value in {
                    "actor_id": args.actor_id,
                    "actor_role": args.actor_role,
                    "session_id": args.session_id,
                    "tool_id": args.tool_id,
                    "purpose": args.purpose,
                }.items()
                if value
            }
            payload = stage_recompact_proposal(workspace, payload, provenance=provenance)
    except (RecompactError, OSError, ValueError) as exc:
        print(json.dumps({"status": "refused", "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 1 if payload.get("write") == "refused" else 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _add_tls_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach the shared TLS listener flags to a ``serve``-style parser.

    Both server commands take the same three, and both refuse a
    half-configured listener rather than starting a plain-HTTP one under
    a name the operator will read as encrypted. Passing none of them
    leaves the plain listener exactly as it was.

    There is deliberately no ``--tls-key-password``: an argv value is
    readable by every process on the machine. Set
    ``MIND_MEM_TLS_KEYFILE_PASSWORD`` instead.
    """
    parser.add_argument(
        "--tls-certfile",
        default=None,
        help=("Serve TLS with this certificate chain. The listener is floored at TLS 1.3 — a TLS 1.2 peer cannot complete a handshake."),
    )
    parser.add_argument("--tls-keyfile", default=None, help="Private key for --tls-certfile (when not bundled in it).")
    parser.add_argument(
        "--tls-client-ca",
        default=None,
        help="Require client certificates signed by this CA (mutual TLS). Requires --tls-certfile.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mm",
        description="Unified mind-mem CLI for non-MCP coding agents.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # recall
    p_recall = sub.add_parser("recall", help="Search memory and print JSON results.")
    p_recall.add_argument("query")
    p_recall.add_argument("--limit", type=int, default=10)
    p_recall.add_argument("--active-only", action="store_true")
    p_recall_output = p_recall.add_mutually_exclusive_group()
    p_recall_output.add_argument(
        "--receipt-envelope",
        action="store_true",
        help="Wrap the ranked result and its existing serving receipt in an opt-in JSON envelope.",
    )
    p_recall.add_argument(
        "--since",
        default=None,
        help="ISO-8601 lower bound on block Date (inclusive). E.g. --since 2026-01-01.",
    )
    p_recall.add_argument(
        "--until",
        default=None,
        help="ISO-8601 upper bound on block Date (inclusive). E.g. --until 2026-12-31.",
    )
    p_recall_output.add_argument(
        "--kernel",
        default=None,
        help=(
            "Route through a v4 cognitive-kernel strategy instead of plain "
            "recall: default, surprise_weighted, lineage_first, "
            "contradicts_first, graph_walk. Requires v4.cognitive_kernel in "
            "mind-mem.json. Omit for unchanged v3 recall."
        ),
    )
    p_recall_output.add_argument(
        "--intended-use",
        choices=["summary", "answer", "governed_write"],
        default=None,
        help=(
            "Print the ranked hits plus an 'abstention' verdict (act / proceed_with_caution / "
            "do_not_act) for what the answer will be used for; a governed write needs more "
            "separation than a summary. Changes the output from a bare list to an object. "
            "The verdict is recorded so report_outcome can score it."
        ),
    )
    p_recall.set_defaults(func=_cmd_recall)

    # abstention-eval
    p_abst = sub.add_parser(
        "abstention-eval",
        help="Measure whether computed abstention separates present from absent answers on this workspace.",
    )
    p_abst.add_argument("--labelled", required=True, help='JSONL file of {"query": str, "present": bool} rows.')
    p_abst.add_argument("--limit", type=int, default=10)
    p_abst.add_argument("--intended-use", choices=["summary", "answer", "governed_write"], default=None)
    p_abst.add_argument("--scoring-instant", default=None, help="UTC date (YYYY-MM-DD) to pin the recency layer for a reproducible run.")
    p_abst.set_defaults(func=_cmd_abstention_eval)

    # context
    p_ctx = sub.add_parser(
        "context",
        help="Recall + token-budget pack into a context snippet (JSON).",
    )
    p_ctx.add_argument("query")
    p_ctx.add_argument("--limit", type=int, default=20)
    p_ctx.add_argument("--max-tokens", type=int, default=2000)
    p_ctx.add_argument(
        "--receipt-envelope",
        action="store_true",
        help="Wrap the packed result with its ranked receipt and projection IDs; rendered text is not sealed.",
    )
    p_ctx.set_defaults(func=_cmd_context)

    # inject
    p_inj = sub.add_parser(
        "inject",
        help="Render a context snippet in the format a specific agent expects.",
    )
    p_inj.add_argument("query")
    p_inj.add_argument(
        "--agent",
        default="generic",
        help="Target agent (claude-code, codex, gemini, cursor, windsurf, aider, generic)",
    )
    p_inj.add_argument("--limit", type=int, default=10)
    p_inj.add_argument(
        "--receipt-envelope",
        action="store_true",
        help="Emit JSON with the ranked receipt and injection projection IDs; rendered text is not sealed.",
    )
    p_inj.set_defaults(func=_cmd_inject)

    # resume — TASK-FRAME continuity (v4.10.1)
    p_resume = sub.add_parser(
        "resume",
        help="Print the resume brief for the active task frame, with dead-end warnings.",
    )
    p_resume.add_argument("--frame", default="", help="A specific TF-... frame id (default: the active frame).")
    p_resume.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    p_resume.set_defaults(func=_cmd_resume)

    # resume-on-start — the query-free SessionStart hook verb (5.0.2)
    p_resume_start = sub.add_parser(
        "resume-on-start",
        help="Print the active task frame's resume brief, data-framed, for a SessionStart hook. Takes no arguments and always exits 0.",
    )
    p_resume_start.set_defaults(func=_cmd_resume_on_start)

    # dead-ends — negative action-space memory (v4.10.1)
    p_dead = sub.add_parser(
        "dead-ends",
        help="List recorded dead ends (JSON), optionally filtered by an about-to-happen action.",
    )
    p_dead.add_argument("--tool", default="", help="Tool the action would invoke.")
    p_dead.add_argument("--command", default="", help="Command line the tool would run.")
    p_dead.add_argument("--intent", default="", help="Intent class for the action.")
    p_dead.add_argument("--path", action="append", default=[], help="File the action would touch (repeatable).")
    p_dead.set_defaults(func=_cmd_dead_ends)

    # status
    from mind_mem.review_cli import add_review_parser

    add_review_parser(sub)

    p_status = sub.add_parser("status", help="Print workspace status as JSON.")
    p_status.set_defaults(func=_cmd_status)

    # index — auto-generated hierarchical index (Group C)
    p_index = sub.add_parser(
        "index",
        help="Regenerate index.md (hierarchical, by category/kind) + log.md (chronological) from the block corpus.",
    )
    p_index.add_argument(
        "--out-dir",
        default=None,
        dest="out_dir",
        metavar="DIR",
        help="Directory to write index.md / log.md into (default: the workspace root).",
    )
    p_index.set_defaults(func=_cmd_index)

    # usage — local per-day token counter for model calls
    p_usage = sub.add_parser(
        "usage",
        help="Model-call token counts per day (local ledger; no egress).",
    )
    p_usage.add_argument(
        "--daily-cap",
        type=int,
        default=None,
        metavar="TOKENS",
        help="Report + exit 3 once today's counted tokens reach this ceiling.",
    )
    p_usage.add_argument("--json", action="store_true", help="Emit the report as JSON.")
    p_usage.add_argument("--reset", action="store_true", help="Clear the workspace token ledger.")
    p_usage.set_defaults(func=_cmd_usage)

    # tool-run / tool-recall — context-offload for large command output (§5)
    p_toolrun = sub.add_parser(
        "tool-run",
        help="Run a command; keep its large output out of context, print a summary+handle.",
    )
    p_toolrun.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="the command to run, after `--` (e.g. mm tool-run -- cargo test)",
    )
    p_toolrun.set_defaults(func=_cmd_tool_run)

    p_toolrecall = sub.add_parser("tool-recall", help="Print the full stored output for a tool-run handle.")
    p_toolrecall.add_argument("handle", help="the to-… handle from a prior tool-run")
    p_toolrecall.set_defaults(func=_cmd_tool_recall)

    # migrate-store — markdown <-> postgres backend migration
    p_migrate = sub.add_parser(
        "migrate-store",
        help="Migrate the workspace block corpus between storage backends.",
    )
    p_migrate.add_argument("--from", dest="from_backend", choices=["markdown"], required=True)
    p_migrate.add_argument("--to", dest="to_backend", choices=["postgres"], required=True)
    p_migrate.add_argument(
        "--dsn",
        help='Postgres DSN, e.g. "postgresql://mindmem:***@127.0.0.1:5432/mindmem".',
    )
    p_migrate.add_argument(
        "--schema",
        default="mind_mem",
        help='Postgres schema name (default: "mind_mem").',
    )
    p_migrate.add_argument("--dry-run", action="store_true", dest="dry_run")
    p_migrate.add_argument("--execute", action="store_true")
    p_migrate.add_argument(
        "--with-embeddings",
        action="store_true",
        dest="with_embeddings",
        help="Backfill embedding vectors after the row insert (requires pgvector + Ollama).",
    )
    p_migrate.add_argument(
        "--embed-model",
        default="mxbai-embed-large",
        dest="embed_model",
        help="Ollama embedding model name (default: mxbai-embed-large, dim 1024).",
    )
    p_migrate.set_defaults(func=_cmd_migrate_store)

    # migrate — workspace layout migrations (distinct from migrate-store,
    # which moves the block corpus between storage backends)
    p_wsmigrate = sub.add_parser(
        "migrate",
        help="Run a workspace layout migration.",
    )
    p_wsmigrate.add_argument(
        "--maintenance",
        action="store_true",
        required=True,
        help="Split a flat maintenance/ directory into tracked/ and append-only/ (v3.2.0 §2.2). Requires v4.maintenance_layout.",
    )
    p_wsmigrate.set_defaults(func=_cmd_migrate)

    # lint — deterministic corpus lint + one-finding governed repair
    p_lint = sub.add_parser(
        "lint",
        help="Report deterministic corpus defects; --fix stages one repair proposal.",
    )
    p_lint.add_argument(
        "--fix",
        metavar="LF-ID",
        default=None,
        help="Stage a repair PROPOSAL for one finding id (never writes the corpus). Requires v4.lint.",
    )
    p_lint.set_defaults(func=_cmd_lint)

    # detect — list AI coding clients present on the machine
    p_detect = sub.add_parser(
        "detect",
        help="Auto-detect installed AI coding clients for this workspace.",
    )
    p_detect.set_defaults(func=_cmd_detect)

    # install — configure a single agent
    p_install = sub.add_parser(
        "install",
        help="Configure mind-mem for one named AI coding client.",
    )
    p_install.add_argument(
        "agent",
        help=(
            "Agent key: claude-code, codex, opencode, gemini, cursor, "
            "windsurf, aider, openclaw, nanoclaw, nemoclaw, continue, "
            "cline, roo, zed, copilot, cody, qodo."
        ),
    )
    p_install.add_argument("--dry-run", action="store_true")
    p_install.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing config instead of non-destructive merge.",
    )
    p_install.set_defaults(func=_cmd_install)

    # install-all — auto-detect + configure everything
    p_install_all = sub.add_parser(
        "install-all",
        help="Auto-detect + configure every installed AI coding client.",
    )
    p_install_all.add_argument(
        "--agent",
        action="append",
        help=("Restrict installation to these named agents. Repeat flag for multiple. Default = auto-detect every installed client."),
    )
    p_install_all.add_argument("--dry-run", action="store_true")
    p_install_all.add_argument("--force", action="store_true")
    p_install_all.add_argument(
        "--no-mcp",
        action="store_true",
        help=(
            "Skip native MCP server registration. Default: write both "
            "the text hook AND the MCP registration for every agent "
            "with an MCP config file (see `mm detect` and "
            "docs/client-integrations.md); clients without one get "
            "printed manual steps."
        ),
    )
    p_install_all.set_defaults(func=_cmd_install_all)

    # uninstall-all — remove only the mind-mem MCP entry
    p_uninstall_all = sub.add_parser(
        "uninstall-all",
        help="Remove the mind-mem MCP entry from every detected (or named) AI client; other entries are kept.",
    )
    p_uninstall_all.add_argument(
        "--agent",
        action="append",
        help="Restrict to these named agents. Repeat flag for multiple. Default = auto-detect.",
    )
    p_uninstall_all.add_argument("--dry-run", action="store_true")
    p_uninstall_all.set_defaults(func=_cmd_uninstall_all)

    # install-model — pull mind-mem-4b GGUF from HF + import to Ollama
    p_install_model = sub.add_parser(
        "install-model",
        help=("Download `mind-mem-4b` GGUF (~2.5GB) from HuggingFace and import into Ollama as `mind-mem:4b`. Idempotent."),
    )
    p_install_model.add_argument(
        "--model",
        default="mind-mem-4b-Q4_K_M.gguf",
        help="GGUF filename on HF. Default: mind-mem-4b-Q4_K_M.gguf",
    )
    p_install_model.add_argument(
        "--name",
        default="mind-mem:4b",
        help="Ollama tag to register. Default: mind-mem:4b",
    )
    p_install_model.add_argument(
        "--dest",
        default=os.path.expanduser("~/.cache/mind-mem/mind-mem-4b-Q4_K_M.gguf"),
        help="Local path to download into. Default: ~/.cache/mind-mem/",
    )
    p_install_model.add_argument(
        "--keep-alive",
        default="-1",
        help="Ollama keep-alive value. -1 = forever (default), 30m, etc.",
    )
    p_install_model.add_argument("--dry-run", action="store_true")
    p_install_model.set_defaults(func=_cmd_install_model)

    # doctor — diagnose + repair common workspace drifts
    p_doctor = sub.add_parser(
        "doctor",
        help=(
            "Diagnose workspace state (block-store parity, recall-log "
            "schema drift). Add --rebuild-cache or --migrate-recall-log "
            "to actually repair."
        ),
    )
    p_doctor.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Copy Postgres-only blocks into the SQLite recall cache.",
    )
    p_doctor.add_argument(
        "--migrate-recall-log",
        action="store_true",
        help="Add v2-schema columns (intent_type, stage_counts) to the SQLite retrieval_log.",
    )
    p_doctor.set_defaults(func=_cmd_doctor)

    # token namespace — rotation primitive (roadmap v4.0.x federation hardening)
    p_token = sub.add_parser(
        "token",
        help="Federation/HTTP transport token management (rotation primitive).",
    )
    tsub = p_token.add_subparsers(dest="token_cmd", required=True)
    t_rotate = tsub.add_parser(
        "rotate",
        help="Mint a new token and emit expiry-bearing exports (apply them to the server process environment).",
    )
    t_rotate.add_argument(
        "--length",
        type=int,
        default=24,
        help="Token entropy in url-safe bytes (default 24 = 192 bits).",
    )
    t_rotate.add_argument(
        "--grace-seconds",
        type=int,
        default=86_400,
        help="Grace window during which old tokens remain valid (default 24 h).",
    )
    t_rotate.set_defaults(func=_cmd_token_rotate)

    # ---- import (roadmap Group G — migration importers, file-based subset) ----
    p_import = sub.add_parser(
        "import",
        help="Import memory from another system into the corpus (local dumps and note directories).",
        description=(
            "Import foreign agent memory into memory/IMPORTED.md as IMP- blocks, each stamped with an "
            "'imported:<system>' provenance token. Imported blocks arrive QUARANTINED: they are withheld "
            "from recall until a governed release proposal is approved, so untrusted external "
            "content is never silently authoritative. Sources are a local JSON "
            "dump (chatjson/mem0/letta/chroma) or a local directory of markdown notes "
            "(markdown/agentmem). Qdrant is an explicit endpoint-only scroll import using "
            "--endpoint/--collection/--api-key-env and a declared --text-field; Pinecone and "
            "Weaviate remain deferred. Re-running the same import is idempotent (block ids are derived from "
            "the record content, so nothing is duplicated). "
            "Exit codes: 0 ok, 2 unsupported/deferred system, 3 unreadable or malformed source."
        ),
    )
    p_import.add_argument(
        "--from",
        dest="source_system",
        required=True,
        choices=_import_system_choices(),
        help=(
            "Source format. Note directories: markdown (vault / note tree), agentmem (auto-memory "
            "directory). JSON dumps: chatjson (session transcript), mem0, letta, chroma (low value — "
            "a vector store keeps embeddings, not source text). Qdrant requires explicit endpoint mode; "
            "pinecone/weaviate remain deferred."
        ),
    )
    p_import.add_argument(
        "path",
        nargs="?",
        help="Path to a local dump/tree; omit for endpoint-backed Qdrant imports.",
    )
    p_import.add_argument("--endpoint", help="Qdrant REST endpoint (required for --from qdrant).")
    p_import.add_argument("--collection", help="Qdrant collection (required for --from qdrant).")
    p_import.add_argument("--api-key-env", help="Environment variable containing the Qdrant API key.")
    p_import.add_argument("--text-field", default=None, help="Declared Qdrant payload field containing text (default: text).")
    p_import.add_argument("--page-size", type=int, default=None, help="Qdrant page size, bounded to 100 (default: 100).")
    p_import.add_argument("--max-pages", type=int, default=None, help="Qdrant page bound (default: 1000).")
    p_import.add_argument("--max-records", type=int, default=None, help="Qdrant record bound (default: 100000).")
    p_import.add_argument("--max-response-bytes", type=int, default=None, help="Qdrant response-byte bound (default: 8 MiB).")
    p_import.add_argument(
        "--max-total-response-bytes", type=int, default=None, help="Qdrant cumulative response-byte bound (default: 64 MiB)."
    )
    p_import.add_argument("--timeout", type=float, default=None, help="Qdrant per-request timeout in seconds (default: 30).")
    p_import.add_argument(
        "--dedup-near",
        action="store_true",
        help=(
            "Opt-in (default OFF): collapse near-duplicate records inside the incoming dump "
            "using the existing recall dedup cosine layer. Off by default so an import stays "
            "a pure function of the dump."
        ),
    )
    p_import.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.85,
        help="Cosine threshold used by --dedup-near (default 0.85).",
    )
    p_import.add_argument(
        "--link-edges",
        action="store_true",
        help=(
            "Opt-in (default OFF): also materialize [[wikilink]] targets as 'cites' lineage edges. "
            "Link names are always kept as the block's Links field; this flag only decides whether "
            "the lineage graph is written too, so the imported blocks are identical either way."
        ),
    )
    p_import.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and plan the import without writing any block.",
    )
    p_import.add_argument(
        "--chunk-documents",
        action="store_true",
        help=(
            "Opt-in (default OFF): deterministically chunk markdown/agentmem note trees and stamp "
            "UTF-8 source anchors; chunks remain quarantined until governed release."
        ),
    )
    p_import.set_defaults(func=_cmd_import)

    # kinds namespace — the v4 block-kind taxonomy's operator surface.
    # `backfill` is the WRITER v4/block_kinds shipped without; `list` is the
    # reader that proves the write landed.
    p_kinds = sub.add_parser(
        "kinds",
        help="v4 block-kind taxonomy (requires v4.block_kinds in mind-mem.json).",
    )
    ksub = p_kinds.add_subparsers(dest="kinds_cmd", required=True)

    k_backfill = ksub.add_parser(
        "backfill",
        help=(
            "Classify every admitted block into the v4 kind index, and "
            "(per their own flags) refresh kind summaries, derive "
            "embeddings, and register them for kind-filtered kNN."
        ),
    )
    k_backfill.set_defaults(func=_cmd_kinds_backfill)

    k_list = ksub.add_parser("list", help="List block ids of one kind, with their full tag sets.")
    k_list.add_argument(
        "--kind",
        default="entity",
        help="Kind to list: entity, concept, source, synthesis, image, audio, code, structured, unspecified.",
    )
    k_list.add_argument("--limit", type=int, default=100, help="Maximum block ids to return (default 100).")
    k_list.set_defaults(func=_cmd_kinds_list)

    # vault namespace
    p_vault = sub.add_parser("vault", help="Vault sync subcommands.")
    vsub = p_vault.add_subparsers(dest="vault_cmd", required=True)

    v_scan = vsub.add_parser("scan", help="Walk a vault and print parsed blocks.")
    v_scan.add_argument("vault_root")
    v_scan.add_argument(
        "--sync-dirs",
        nargs="*",
        help="Restrict scan to these subdirectories (relative).",
    )
    v_scan.set_defaults(func=_cmd_vault_scan)

    v_write = vsub.add_parser("write", help="Write a block to a vault.")
    v_write.add_argument("vault_root")
    v_write.add_argument("relative_path")
    v_write.add_argument("--id", required=True)
    v_write.add_argument("--type", default="note")
    v_write.add_argument("--title", default="")
    v_write.add_argument("--body", default="")
    v_write.add_argument("--overwrite", action="store_true")
    v_write.set_defaults(func=_cmd_vault_write)

    # ---- lineage ----
    p_lineage = sub.add_parser(
        "lineage",
        help="Block-lineage subcommands (v3.11.0 typed edges + v3.12 staleness).",
    )
    lsub = p_lineage.add_subparsers(dest="lineage_cmd", required=True)

    l_flag = lsub.add_parser(
        "flag",
        help=("Add a typed lineage edge from <src> to <dst> and propagate kind-aware staleness across the dependent subgraph."),
    )
    l_flag.add_argument("src", help="Source block id (the new/contradicting block).")
    l_flag.add_argument("dst", help="Destination block id (the existing block).")
    l_flag.add_argument(
        "--kind",
        default="contradicts",
        # `supersedes` belongs here: the library accepts it (block_lineage's kind
        # weights) and the contradiction set treats it as staleness-firing, so
        # omitting it from the parser made a supported edge kind unreachable from
        # the CLI -- a surface gap, not a capability gap.
        choices=(
            "cites",
            "implements",
            "refines",
            "contradicts",
            "supersedes",
            "cooccurrence",
        ),
        help="Edge kind. Default 'contradicts' (the staleness-firing kind).",
    )
    l_flag.add_argument("--weight", type=float, default=1.0, help="Edge weight (default 1.0).")
    l_flag.set_defaults(func=_cmd_lineage_flag)

    # skill namespace
    p_skill = sub.add_parser(
        "skill",
        help="Agent skills: install the bundled CLI user-manual skill, and self-improving skill optimization.",
    )
    ssub = p_skill.add_subparsers(dest="skill_cmd", required=True)

    s_list = ssub.add_parser("list", help="List all discovered skills across systems.")
    s_list.set_defaults(func=_cmd_skill_list)

    s_test = ssub.add_parser("test", help="Generate + run synthetic tests for a skill.")
    s_test.add_argument("skill_id", help="Skill ID (e.g. openclaw:coding-agent, claude:code-reviewer)")
    s_test.set_defaults(func=_cmd_skill_test)

    s_analyze = ssub.add_parser("analyze", help="Cross-model critique of a skill.")
    s_analyze.add_argument("skill_id")
    s_analyze.set_defaults(func=_cmd_skill_analyze)

    s_optimize = ssub.add_parser("optimize", help="Full optimization loop: test → analyze → mutate → validate.")
    s_optimize.add_argument("skill_id")
    s_optimize.set_defaults(func=_cmd_skill_optimize)

    s_history = ssub.add_parser("history", help="Show optimization run history for a skill.")
    s_history.add_argument("skill_id")
    s_history.add_argument("--limit", type=int, default=10)
    s_history.set_defaults(func=_cmd_skill_history)

    s_score = ssub.add_parser("score", help="Show current score for a skill.")
    s_score.add_argument("skill_id")
    s_score.set_defaults(func=_cmd_skill_score)

    s_install = ssub.add_parser(
        "install",
        help="Install the bundled mind-mem skill (CLI user manual + reference files) into an agent skills directory.",
    )
    s_install.add_argument(
        "--target",
        default="~/.claude/skills",
        help="Skills directory to install into; the skill lands in <target>/mind-mem (default: ~/.claude/skills).",
    )
    s_install.add_argument("--force", action="store_true", help="Replace an existing, different copy.")
    s_install.add_argument("--dry-run", action="store_true", help="Report what would be copied without writing.")
    s_install.set_defaults(func=_cmd_skill_install)

    # serve — launch the REST API
    p_serve = sub.add_parser(
        "serve",
        help="Launch the mind-mem REST API server (requires mind-mem[api]).",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8080, help="TCP port (default: 8080)")
    p_serve.add_argument(
        "--allow-unauthenticated-localhost",
        action="store_true",
        help=(
            "v3.7.0 H4: explicit operator opt-in to start the REST API without "
            "authentication. Requires a loopback bind (127.0.0.1 / localhost / ::1)."
        ),
    )
    _add_tls_arguments(p_serve)
    p_serve.set_defaults(func=_cmd_serve)

    # http-serve — stdlib-only HTTP transport (v3.9 candidate)
    p_http = sub.add_parser(
        "http-serve",
        help="Launch the v3.9 stdlib HTTP transport (zero dependencies; minimal endpoint surface).",
    )
    p_http.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_http.add_argument("--port", type=int, default=8765, help="TCP port (default: 8765)")
    p_http.add_argument(
        "--allow-unauthenticated-localhost",
        action="store_true",
        help=(
            "Bypass token auth when the bind host is loopback. Required for "
            "non-token operators; refuses to start without it when no MIND_MEM_TOKEN is set."
        ),
    )
    _add_tls_arguments(p_http)
    p_http.set_defaults(func=_cmd_http_serve)

    # view — local, read-only visual viewer
    p_view = sub.add_parser(
        "view",
        help="Launch a read-only local viewer for admitted memory and graph data.",
        description="Launch a read-only local viewer for admitted memory and graph data.",
    )
    p_view.add_argument("--host", default="127.0.0.1", help="Loopback bind host (remote hosts are unsupported).")
    p_view.add_argument("--port", type=int, default=8765, help="TCP port (default: 8765; 0 selects an ephemeral port).")
    p_view.add_argument("--agent-id", default=None, help="Optional existing agent identity for namespace-aware reads.")
    p_view.set_defaults(func=_cmd_view)

    # daemon — v3.9 background scheduler (set-and-forget mode)
    p_daemon = sub.add_parser(
        "daemon",
        help="Launch the v3.9 background daemon — runs configured jobs on internal intervals.",
    )
    p_daemon.add_argument("--dry-run", action="store_true", help="Log what would run, do not execute.")
    p_daemon.add_argument("--once", action="store_true", help="Run every enabled task once and exit.")
    p_daemon.set_defaults(func=_cmd_daemon)

    # inbox-watch — v3.9 inbox folder ingestion
    p_inbox = sub.add_parser(
        "inbox-watch",
        help="Watch an inbox directory; route files by extension into the workspace.",
    )
    p_inbox.add_argument("directory", help="Path to the inbox directory (created if absent).")
    p_inbox.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds (>=0.5).")
    p_inbox.add_argument("--once", action="store_true", help="Drain inbox once and exit.")
    p_inbox.set_defaults(func=_cmd_inbox_watch)

    # ingest-serve — 5.0.1 webhook ingest door + governed drain consumer
    p_ingest = sub.add_parser(
        "ingest-serve",
        help=(
            "Serve POST /ingest and drain accepted events into QUARANTINED blocks. "
            "Requires v4.ingest_serve in mind-mem.json; off by default."
        ),
    )
    p_ingest.add_argument("--port", type=int, default=8788, help="TCP port to listen on (default: 8788).")
    p_ingest.add_argument("--host", default="127.0.0.1", help="Bind address (default: loopback).")
    p_ingest.add_argument("--wal", default=None, help="WAL path (default: <workspace>/memory/ingest-wal.jsonl).")
    p_ingest.add_argument(
        "--no-wal",
        action="store_true",
        help="Run without a write-ahead log. At-most-once: a kill loses un-drained events.",
    )
    p_ingest.add_argument("--interval", type=float, default=1.0, help="Seconds between drain passes (default: 1.0).")
    p_ingest.add_argument("--capacity", type=int, default=1024, help="Queue capacity before backpressure (default: 1024).")
    p_ingest.add_argument(
        "--replay-only",
        action="store_true",
        help="Apply the WAL backlog through the gate and exit; bind no socket.",
    )
    p_ingest.set_defaults(func=_cmd_ingest_serve)

    # send — v4.0.19 agent-to-agent messaging (write an MSG- block)
    p_send = sub.add_parser(
        "send",
        help="Send a message to another agent (writes an MSG- block to shared memory).",
    )
    p_send.add_argument("text", help="Message body.")
    p_send.add_argument("--to", default=None, help="Recipient agent id (e.g. S1). Omit for a broadcast.")
    p_send.add_argument("--from", dest="from_agent", default=None, help="Sender agent id (e.g. U1).")
    p_send.add_argument("--subject", default=None, help="Optional subject line.")
    p_send.set_defaults(func=_cmd_send)

    # inbox — v4.0.19 receive agent messages (recall over MSG- blocks)
    p_inbox_msg = sub.add_parser(
        "inbox",
        help="Read agent messages addressed to you (recall over MSG- blocks).",
    )
    p_inbox_msg.add_argument("--to", default=None, help="Filter to messages addressed to this agent id (plus broadcasts).")
    p_inbox_msg.add_argument("--since", default=None, help="ISO-8601 lower bound on message date.")
    p_inbox_msg.add_argument("-n", "--limit", type=int, default=20, help="Max messages to return.")
    p_inbox_msg.set_defaults(func=_cmd_inbox)

    # graph-backfill — corpus → typed-knowledge-graph extraction (HITL-gated)
    p_gbf = sub.add_parser(
        "graph-backfill",
        help=(
            "Extract typed relations from a corpus slice into staged SIGNALS.md "
            "proposals. Dry-run by default: prints edges-per-block + predicate "
            "histogram (the yield measurement)."
        ),
    )
    p_gbf.add_argument("--limit", type=int, default=25, help="Max blocks to scan (default: 25).")
    p_gbf.add_argument("--offset", type=int, default=0, help="Skip the first N corpus blocks.")
    p_gbf.add_argument(
        "--write",
        action="store_true",
        help=(
            "Stage extracted edges as pending SIGNALS.md entries for operator "
            "review. Without this flag the run is a pure yield measurement. The "
            "knowledge graph itself is only written on --approve."
        ),
    )
    p_gbf.add_argument(
        "--approve",
        nargs="+",
        default=[],
        metavar="SIG-ID",
        help="Apply the named staged relation signal(s) to the knowledge graph.",
    )
    p_gbf.add_argument("--list-pending", action="store_true", help="List staged relation signals awaiting approval.")
    p_gbf.add_argument(
        "--schema",
        action="store_true",
        help=(
            "Report the live graph schema id, the inputs it is derived from, and how many stored edges were extracted under an older one."
        ),
    )
    p_gbf.add_argument(
        "--reextract-stale",
        action="store_true",
        help=("Scan only the blocks behind edges whose schema id is not the live one. On an up-to-date graph this scans nothing."),
    )
    p_gbf.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_gbf.set_defaults(func=_cmd_graph_backfill)

    # graph-answer — answer from the governed edges only, citing each one
    p_gans = sub.add_parser(
        "graph-answer",
        help=(
            "Answer about an entity using ONLY the k-hop subgraph of governed "
            "edges: every claim cites its edge and provenance block, and what "
            "the graph does not contain is listed explicitly."
        ),
    )
    p_gans.add_argument("entity", help="Seed entity (any alias; never created if unknown).")
    p_gans.add_argument("--hops", type=int, default=2, help="Subgraph radius (default: 2, max 8).")
    p_gans.add_argument(
        "--predicate",
        action="append",
        default=[],
        metavar="NAME",
        help="Restrict to this predicate (repeatable). A predicate with no edges is reported as a gap.",
    )
    p_gans.add_argument(
        "--direction",
        default="both",
        choices=["outgoing", "incoming", "both"],
        help="Edge direction to follow (default: both).",
    )
    p_gans.add_argument("--max-triples", type=int, default=128, help="Cap on served triples (default: 128).")
    p_gans.add_argument(
        "--include-expired",
        action="store_true",
        help="Ignore the validity window: also serve edges past their valid_until or not yet at their valid_from.",
    )
    p_gans.add_argument(
        "--as-of",
        default="",
        metavar="ISO8601",
        help="Evaluate both validity bounds at this instant instead of now (valid-time replay; edges written since still appear).",
    )
    p_gans.add_argument("--context", action="store_true", help="Print the serialised triple context instead of the answer.")
    p_gans.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_gans.add_argument(
        "--semantic-required",
        action="store_true",
        help="Require semantic entailment verification; abstain when no verifier is available.",
    )
    p_gans.set_defaults(func=_cmd_graph_answer)

    # pipeline-status — v3.9 hash-of-code invalidation inspection
    p_pipeline = sub.add_parser(
        "pipeline-status",
        help="Show current extractor pipeline hash + count of dirty (re-extract) blocks.",
    )
    p_pipeline.add_argument("--list-dirty", action="store_true", help="List the block ids whose transform_hash is stale.")
    p_pipeline.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_pipeline.set_defaults(func=_cmd_pipeline_status)

    # accountability — RA.2 precision + waste, derived views over stored rows
    p_acct = sub.add_parser(
        "accountability",
        help=(
            "RA.2 retrieval accountability: precision (credited/served per intent) "
            "and waste (admitted blocks with no serve evidence). Derived views, "
            "recomputed on every call and never stored."
        ),
    )
    p_acct.set_defaults(func=_cmd_accountability)

    # dashboard — RA.5 the one lifecycle tier axis, rendered, + the ledger verdict
    p_dash = sub.add_parser(
        "dashboard",
        help=(
            "RA.5 lifecycle-tier dashboard: the one MemoryTier ladder crossed with "
            "retention class, the served-set ledger's chain verdict, and RA.2's "
            "precision / waste / serve counts. Read-only; exits 1 on a broken chain."
        ),
    )
    p_dash.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of the text panels.")
    p_dash.set_defaults(func=_cmd_dashboard)

    # replay-check — does the ledger corroborate one recall attestation?
    p_replay = sub.add_parser(
        "replay-check",
        help=(
            "Check a recall attestation against the served-set ledger: same run id, "
            "and the recorded id count agrees with the attested result_count. "
            "Exits 1 unless the ledger corroborates it."
        ),
    )
    p_replay.add_argument(
        "--attestation",
        default="-",
        help="Path to a JSON attestation or recall envelope; '-' reads stdin (default).",
    )
    p_replay.set_defaults(func=_cmd_replay_check)

    # audit-model — static security scan of any local model checkpoint
    p_audit = sub.add_parser(
        "audit-model",
        help=(
            "Static security scan of a local model checkpoint. Flags remote-code "
            "hooks, unsafe pickle, tokenizer injection. Outputs SHA-256 manifest."
        ),
    )
    p_audit.add_argument(
        "path",
        help="Path to a local model directory (HF checkpoint layout).",
    )
    p_audit.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of text report.")
    p_audit.add_argument(
        "--include-manifest",
        action="store_true",
        help="Include SHA-256 per-file manifest in output.",
    )
    p_audit.add_argument(
        "--manifest-out",
        default="",
        help="Write SHA-256 manifest to this path (shasum-compatible format).",
    )
    p_audit.add_argument(
        "--allow-publisher",
        action="append",
        default=[],
        metavar="HF_ORG_SLUG",
        help=(
            "Augment the default provenance allowlist with this HF org slug "
            "(repeatable). Use for internal fine-tune orgs that aren't in "
            "the canonical publisher list."
        ),
    )
    p_audit.set_defaults(func=_cmd_audit_model)

    # sign-model — Ed25519 manifest signing on a local checkpoint
    p_sign = sub.add_parser(
        "sign-model",
        help=("Sign every file in a local model checkpoint with Ed25519. Writes MODEL_MANIFEST.txt + .sig + MODEL_PUBKEY.pub sidecars."),
    )
    p_sign.add_argument("path", help="Path to a local model directory.")
    sign_key_group = p_sign.add_mutually_exclusive_group()
    sign_key_group.add_argument(
        "--key-file",
        default="",
        help="Path to a raw 32-byte Ed25519 private key file.",
    )
    sign_key_group.add_argument(
        "--generate-key",
        default="",
        metavar="PREFIX",
        help="Generate a new keypair, write PREFIX.sk (0600) + PREFIX.pub, then sign.",
    )
    p_sign.add_argument(
        "--no-sidecars",
        action="store_true",
        help="Do not write MANIFEST/.sig/.pub files; print result only.",
    )
    p_sign.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of human-readable lines.",
    )
    p_sign.set_defaults(func=_cmd_sign_model)

    # verify-model — Ed25519 verification of a previously-signed checkpoint
    p_verify = sub.add_parser(
        "verify-model",
        help=("Verify a previously-signed checkpoint. Returns nonzero if the manifest, signature, or public key fail."),
    )
    p_verify.add_argument("path", help="Path to a signed model directory.")
    p_verify.add_argument(
        "--pubkey",
        default="",
        help=("Path to a raw 32-byte Ed25519 public key. If omitted, the MODEL_PUBKEY.pub sidecar in the directory is used."),
    )
    p_verify.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of human-readable lines.",
    )
    p_verify.set_defaults(func=_cmd_verify_model)

    # gate — load-gate registry: check / list / remove
    p_gate = sub.add_parser(
        "gate",
        help=("Load-gate registry that tracks which local checkpoints have been audited. Three sub-commands: check, list, remove."),
    )
    gsub = p_gate.add_subparsers(dest="gate_cmd", required=True)

    g_check = gsub.add_parser(
        "check",
        help=(
            "Run gate_check on PATH. Audits the checkpoint if not seen "
            "before; re-audits on file drift; refuses to load a path that "
            "fails any check."
        ),
    )
    g_check.add_argument("path")
    g_check.add_argument(
        "--trust-without-audit",
        action="store_true",
        help=(
            "Force-load even if the audit fails (or hasn't been run). "
            "Recorded in the registry as an explicit override so the "
            "decision is auditable."
        ),
    )
    g_check.add_argument(
        "--allow-publisher",
        action="append",
        default=[],
        metavar="HF_ORG_SLUG",
        help="Augment the provenance allowlist (repeatable).",
    )
    g_check.add_argument(
        "--base-id",
        default=None,
        help="Register an audited checkpoint as base BASE_ID; fine-tunes naming it in config.json base_model must keep its tensor shapes.",
    )
    g_check.add_argument("--json", action="store_true")
    g_check.set_defaults(func=_cmd_gate_check)

    g_list = gsub.add_parser("list", help="Print the registry contents.")
    g_list.add_argument("--json", action="store_true")
    g_list.set_defaults(func=_cmd_gate_list)

    g_remove = gsub.add_parser("remove", help="Remove a path from the registry.")
    g_remove.add_argument("path")
    g_remove.add_argument("--json", action="store_true")
    g_remove.set_defaults(func=_cmd_gate_remove)

    # bind — arm the governance gate's spec-hash check for a workspace
    p_bind = sub.add_parser(
        "bind",
        help=(
            "Attest the current mind-mem.json by writing .spec_binding.json. "
            "Until this runs, GovernanceGate's spec-hash check is inert and "
            "config tampering is not detected. Exits 3 on drift unless --rebind."
        ),
    )
    p_bind.add_argument(
        "--workspace",
        default=None,
        help="Workspace to bind (default: $MIND_MEM_WORKSPACE or cwd).",
    )
    p_bind.add_argument(
        "--config",
        default=None,
        help="Config to bind (default: <workspace>/mind-mem.json).",
    )
    p_bind.add_argument(
        "--rebind",
        action="store_true",
        help=(
            "Replace an existing binding. Required to attest a config that has "
            "drifted — re-binding is an explicit review decision, never automatic."
        ),
    )
    p_bind.add_argument("--json", action="store_true")
    p_bind.set_defaults(func=_cmd_bind)

    # config — the supported way to change a bound config
    p_config = sub.add_parser(
        "config",
        help=(
            "Read/write mind-mem.json. `config set` writes the key and "
            "re-attests .spec_binding.json in one step, so a setting change "
            "is not read back by GovernanceGate as config tampering."
        ),
    )
    config_sub = p_config.add_subparsers(dest="config_action", required=True)
    p_config_set = config_sub.add_parser(
        "set",
        help=(
            "Set KEY (dotted, e.g. v4.multi_modal.enabled) to VALUE and rebind. "
            "VALUE is parsed as JSON when it is valid JSON (true, 500, {...}) and "
            "kept as a string otherwise (enforce). Never arms an unbound workspace."
        ),
    )
    p_config_set.add_argument("key", help="Dotted config key, e.g. governance_mode or proposal_budget.backlog_limit.")
    p_config_set.add_argument("value", help="Value; JSON when parseable, otherwise the literal string.")
    p_config_set.add_argument(
        "--raw-string",
        action="store_true",
        help="Store VALUE verbatim as a string, skipping JSON parsing (for a value like 'true' or '5' that is meant to stay text).",
    )
    p_config_set.add_argument(
        "--workspace",
        default=None,
        help="Workspace to configure (default: $MIND_MEM_WORKSPACE or cwd).",
    )
    p_config_set.add_argument(
        "--config",
        default=None,
        help="Config to write (default: <workspace>/mind-mem.json).",
    )
    p_config_set.add_argument("--json", action="store_true")
    p_config_set.set_defaults(func=_cmd_config_set)

    # audit-pinned — release-CI gate that audits every pinned model
    p_pinned = sub.add_parser(
        "audit-pinned",
        help=(
            "Run the seven-check audit (and optional Ed25519 verify) on every "
            "entry in audit_pinned_models of mind-mem.json. Designed for release "
            "CI — non-zero exit on any HIGH finding or verify failure."
        ),
    )
    p_pinned.add_argument(
        "--config",
        default="mind-mem.json",
        help="Path to mind-mem.json (default: ./mind-mem.json).",
    )
    p_pinned.add_argument(
        "--fail-on-missing",
        action="store_true",
        help=("Treat a missing pinned path as a hard failure (exit 2). By default, missing paths are skipped with a SKIP marker."),
    )
    p_pinned.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of human-readable lines.",
    )
    p_pinned.set_defaults(func=_cmd_audit_pinned)

    # ── anchor — admit corpus blocks the write ledger never landed ────────
    p_anchor = sub.add_parser(
        "anchor",
        help=(
            "Report corpus blocks that no write scope ever landed, and (with --apply) "
            "admit them under a restamp batch. The repair for the unanchored_blocks "
            "row of `mind-mem-verify`; content is rewritten unchanged and no status "
            "is minted, so anchoring cannot escalate a block."
        ),
    )
    p_anchor.add_argument("workspace", nargs="?", default=".", help="Workspace path (default: current directory).")
    p_anchor.add_argument(
        "--apply",
        action="store_true",
        help="Open the governed batch and admit the blocks. Without it, nothing is written.",
    )
    p_anchor.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Anchor at most this many ids, so a large corpus can be admitted in reviewable passes.",
    )
    p_anchor.add_argument("--actor", default="", help="Identity to attribute the anchoring to.")
    p_anchor.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_anchor.set_defaults(func=_cmd_anchor)

    # ── chain — evidence-chain census and re-anchor recovery ─────────────
    p_chain = sub.add_parser(
        "chain",
        help=(
            "Evidence-chain damage census and re-anchor recovery. A store whose links "
            "are broken loads zero records, so `mind-mem-verify` can only say "
            "'compromised'; `survey` says how much and where, and `recover` seals the "
            "damaged history and starts a new segment anchored to its sha256. No stored "
            "hash is ever rewritten. Subcommands: survey, recover."
        ),
    )
    chain_sub = p_chain.add_subparsers(dest="chain_action", required=True)

    ch_survey = chain_sub.add_parser(
        "survey",
        help="Read the evidence store and report every linkage break. Writes nothing. Exits 1 when damaged.",
    )
    ch_survey.add_argument("workspace", nargs="?", default=".", help="Workspace path (default: current directory).")
    ch_survey.add_argument("--store", default="", help="Survey this JSONL file instead of <workspace>/memory/evidence_chain.jsonl.")
    ch_survey.add_argument("--limit", type=int, default=20, help="List at most this many breaks (0 for all).")
    ch_survey.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    ch_survey.set_defaults(func=_cmd_chain_survey)

    ch_verify = chain_sub.add_parser(
        "verify-archive",
        help=(
            "Re-hash every archive a recovery anchor attests and compare against the "
            "sha256 it recorded. Writes nothing. Exits 1 on any missing, unreadable or "
            "altered archive, and on a store with no anchors."
        ),
    )
    ch_verify.add_argument("workspace", nargs="?", default=".", help="Workspace path (default: current directory).")
    ch_verify.add_argument("--store", default="", help="Check this JSONL file instead of <workspace>/memory/evidence_chain.jsonl.")
    ch_verify.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    ch_verify.set_defaults(func=_cmd_chain_verify_archive)

    ch_witness = chain_sub.add_parser(
        "witness",
        help=(
            "Fix a legacy recovery anchor's companion boundary under explicit operator "
            "authority. Prints the witness and its digest; writes nothing until the digest "
            "is pinned in mind-mem.json and --confirm is given."
        ),
    )
    ch_witness.add_argument("workspace", nargs="?", default=".", help="Workspace path (default: current directory).")
    ch_witness.add_argument("--store", default="", help="Act on this JSONL file instead of the workspace ledger.")
    ch_witness.add_argument("--anchor-id", required=True, dest="anchor_id", help="The exact anchor evidence id.")
    ch_witness.add_argument("--anchor-hash", required=True, dest="anchor_hash", help="The exact anchor evidence hash.")
    ch_witness.add_argument(
        "--entries",
        type=int,
        default=None,
        help=(
            "Companion prefix length the boundary fixes. Defaults to the current "
            "chain length; supply it explicitly from an independently established "
            "receipt."
        ),
    )
    ch_witness.add_argument("--authority", default="operator", help="Authority the witness records.")
    ch_witness.add_argument(
        "--trust-assumption",
        dest="trust_assumption",
        default="fixes the boundary under operator authority; restores no historic trust",
        help="The explicit assumption. Required, and recorded verbatim.",
    )
    ch_witness.add_argument("--confirm", action="store_true", help="Append the attestation. Requires the digest already pinned.")
    ch_witness.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    ch_witness.set_defaults(func=_cmd_chain_witness)

    ch_recover = chain_sub.add_parser(
        "recover",
        help=(
            "Archive a damaged chain byte-for-byte and start a new segment whose first "
            "record anchors the archive's sha256. Prints the census first, always. "
            "Refuses on a chain that verifies clean, and writes nothing without --confirm."
        ),
    )
    ch_recover.add_argument("workspace", nargs="?", default=".", help="Workspace path (default: current directory).")
    ch_recover.add_argument(
        "--store",
        default="",
        help="Recover this JSONL file instead of <workspace>/memory/evidence_chain.jsonl. Rehearse on a copy first.",
    )
    ch_recover.add_argument(
        "--confirm",
        action="store_true",
        help="Actually seal and re-anchor. Without it nothing is archived, replaced or written.",
    )
    ch_recover.add_argument("--actor", default="operator", help="Identity recorded in the anchor record.")
    ch_recover.add_argument("--reason", default="", help="Free text recorded in the anchor's metadata.")
    ch_recover.add_argument(
        "--expect-sha256",
        default=None,
        help=("Refuse unless the digest surveyed under the append lock matches this reviewed 64-hex SHA-256 pin."),
    )
    ch_recover.add_argument("--json", action="store_true", help="Emit machine-readable JSON for the result.")
    ch_recover.set_defaults(func=_cmd_chain_recover)

    # ── mic — MIND IR graph serialization (mic@2 / mic-b) ─────────────────
    p_mic = sub.add_parser(
        "mic",
        help=("MIND IR graph serialization (mic@2 text + mic-b binary). Subcommands: convert, inspect."),
    )
    mic_sub = p_mic.add_subparsers(dest="mic_action", required=True)

    p_mic_convert = mic_sub.add_parser(
        "convert",
        help=("Convert a graph between mic@2 (text) and mic-b (binary). Round-trips byte-for-byte."),
    )
    p_mic_convert.add_argument("path", help="Input file (auto-detect format).")
    p_mic_convert.add_argument(
        "--to",
        choices=["mic2", "micb"],
        required=True,
        dest="mic_to",
        help="Output format.",
    )
    p_mic_convert.add_argument(
        "-o",
        "--output",
        default="-",
        dest="mic_out",
        help="Output file (default: stdout). Binary written raw, text as UTF-8.",
    )
    p_mic_convert.set_defaults(func=_cmd_mic_convert)

    p_mic_inspect = mic_sub.add_parser(
        "inspect",
        help=("Print a structural summary of a MIC payload: type/value count, output index, per-value tag (Arg/Param/Node + opcode)."),
    )
    p_mic_inspect.add_argument("path", help="Input file (auto-detect format).")
    p_mic_inspect.add_argument(
        "--json",
        action="store_true",
        dest="mic_json",
        help="Emit JSON instead of human-readable lines.",
    )
    p_mic_inspect.set_defaults(func=_cmd_mic_inspect)

    # ── inspect — full block fields + provenance tree ──────────────────────
    p_inspect = sub.add_parser(
        "inspect",
        help="Print full block fields and provenance tree for a block ID.",
    )
    p_inspect.add_argument("block_id", help="Block ID to inspect (e.g. D-001).")
    p_inspect.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        dest="format",
        help="Output format: human-readable text (default) or structured JSON.",
    )
    p_inspect.set_defaults(func=_cmd_inspect)

    # ── explain — retrieval trace for a query ─────────────────────────────
    p_explain = sub.add_parser(
        "explain",
        help="Show per-stage retrieval scores (BM25 → vector → RRF → rerank) for a query.",
    )
    p_explain.add_argument("query", help="Search query to trace.")
    p_explain.add_argument("--limit", type=int, default=10, help="Number of results to show (default: 10).")
    p_explain.add_argument(
        "--backend",
        choices=["auto", "bm25", "hybrid"],
        default="auto",
        help="Retrieval backend: auto (default), bm25, or hybrid.",
    )
    p_explain.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        dest="format",
        help="Output format: human-readable text (default) or structured JSON.",
    )
    p_explain.set_defaults(func=_cmd_explain)

    # ── trace — MCP call log tail ─────────────────────────────────────────
    p_trace = sub.add_parser(
        "trace",
        help="Display recent MCP tool calls parsed from structured JSON logs.",
    )
    p_trace.add_argument(
        "--live",
        action="store_true",
        help=("Stream new events in real time. Reads MIND_MEM_LOG_FILE if set, otherwise reads stdin."),
    )
    p_trace.add_argument(
        "--last",
        type=int,
        default=20,
        metavar="N",
        help="Show the last N MCP calls (default: 20).",
    )
    p_trace.add_argument(
        "--tool",
        default=None,
        metavar="TOOL_NAME",
        help="Filter output to a single tool name.",
    )
    p_trace.set_defaults(func=_cmd_trace)

    # ── self-update — PyPI check + in-place upgrade ───────────────────────
    # export — deterministic compliance bundle over the ADMITTED corpus
    p_export = sub.add_parser(
        "export",
        help=("Deterministic compliance bundle over the admitted corpus. Two runs over an unchanged corpus produce byte-identical output."),
    )
    p_export.add_argument(
        "--policy",
        default="full",
        help="Export policy: full | redacted | metadata-only (an unknown name is refused and the real ones listed).",
    )
    p_export.add_argument(
        "--since",
        default="",
        metavar="YYYY-MM-DD",
        help="Only blocks dated on or after this date. Undated blocks are excluded and counted.",
    )
    p_export.add_argument("--format", default="jsonl", choices=list(_EXPORT_FORMATS), help="Bundle serialisation.")
    p_export.add_argument(
        "--out", default="-", help="Write the bundle here ('-' for stdout). With a path, the envelope is printed instead."
    )
    p_export.set_defaults(func=_cmd_export)

    # receipt — local RE.1 snapshot export and offline RE.2 verification
    p_receipt = sub.add_parser(
        "receipt",
        help="Capture and verify bounded local served-ledger evidence.",
    )
    rsub = p_receipt.add_subparsers(dest="receipt_cmd", required=True)
    r_export = rsub.add_parser(
        "export",
        help="Capture a non-empty locally consistent served ledger to a new file.",
    )
    r_export.add_argument("--out", required=True, help="New output path; existing files and symlinks are refused.")
    r_export.add_argument("--max-bytes", type=int, default=8 * 1024 * 1024, help="Maximum source ledger bytes.")
    r_export.add_argument("--max-rows", type=int, default=100_000, help="Maximum source ledger rows.")
    r_export.set_defaults(func=_cmd_receipt_export)

    r_verify = rsub.add_parser(
        "verify",
        help="Verify a receipt from --input or bounded stdin and print JSON status.",
    )
    r_verify_source = r_verify.add_mutually_exclusive_group(required=True)
    r_verify_source.add_argument("--input", help="Regular, non-symlink receipt package path.")
    r_verify_source.add_argument("--stdin", action="store_true", help="Read the receipt package from stdin.")
    r_verify.add_argument(
        "--max-package-bytes",
        type=int,
        default=12 * 1024 * 1024,
        help="Maximum package bytes read from the file or stdin.",
    )
    r_verify.add_argument(
        "--expected-manifest-sha256",
        default=None,
        help="Optional independently retained manifest digest; mismatch is integrity_failed.",
    )
    r_verify.set_defaults(func=_cmd_receipt_verify)

    p_recompact = sub.add_parser(
        "recompact",
        help="Build a bounded similarity-cluster recompaction proposal (dry-run by default).",
    )
    p_recompact.add_argument("block_id", help="Active block ID whose similarity cluster should be re-read.")
    p_recompact.add_argument("--workspace", default=None, help="Workspace to read (default: $MIND_MEM_WORKSPACE or cwd).")
    p_recompact.add_argument("--limit", type=int, default=5, help="Maximum similar active blocks to include (1-50).")
    p_recompact.add_argument("--max-iterations", type=int, default=6, help="Fixed-point pass bound.")
    p_recompact.add_argument("--min-retention-ratio", type=float, default=0.25, help="Minimum output/source-body ratio.")
    p_recompact.add_argument(
        "--compressor", choices=("echo", "ollama"), default="echo", help="Local control or explicit local Ollama model."
    )
    p_recompact.add_argument("--model", default=None, help="Local Ollama model (required for --compressor ollama).")
    p_recompact.add_argument("--dream", action="store_true", help="Label this opt-in sleep proposal; it is never auto-applied.")
    p_recompact.add_argument("--stage", action="store_true", help="Stage through propose_update; it is never auto-applied.")
    p_recompact.add_argument("--actor-id", default="", help="Caller-supplied ActorId for a staged proposal.")
    p_recompact.add_argument("--actor-role", default="", help="Caller-supplied ActorRole for a staged proposal.")
    p_recompact.add_argument("--session-id", default="", help="Caller-supplied SessionId for a staged proposal.")
    p_recompact.add_argument("--tool-id", default="", help="Caller-supplied ToolId for a staged proposal.")
    p_recompact.add_argument("--purpose", default="", help="Caller-supplied Purpose for a staged proposal.")
    p_recompact.set_defaults(func=_cmd_recompact)

    # compliance — redaction chain, pre-write door, provenance policy
    p_comp = sub.add_parser("compliance", help="Redaction detectors, the pre-write screening door, and the provenance policy.")
    csub = p_comp.add_subparsers(dest="compliance_cmd", required=True)

    c_det = csub.add_parser("detectors", help="List every registered detector. A detector missing here does not exist.")
    c_det.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    c_det.set_defaults(func=_cmd_compliance_detectors)

    c_scan = csub.add_parser("scan", help="Report findings without rewriting anything and without touching the ledger.")
    c_scan_src = c_scan.add_mutually_exclusive_group(required=True)
    c_scan_src.add_argument("--file", default="", help="Read the text from this path.")
    c_scan_src.add_argument("--text", default="", help="Screen this literal text.")
    c_scan.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    c_scan.set_defaults(func=_cmd_compliance_scan)

    c_red = csub.add_parser("redact", help="Rewrite findings out of the text and record the pass in the audit chain.")
    c_red_src = c_red.add_mutually_exclusive_group(required=True)
    c_red_src.add_argument("--file", default="", help="Read the text from this path.")
    c_red_src.add_argument("--text", default="", help="Redact this literal text.")
    c_red.add_argument("--in-place", action="store_true", help="Write the redacted text back over --file.")
    c_red.add_argument("--target", default="", help="Label recorded in the audit entry (defaults to the file path).")
    c_red.add_argument("--agent", default="", help="Actor recorded in the audit entry.")
    c_red.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    c_red.set_defaults(func=_cmd_compliance_redact)

    c_screen = csub.add_parser("screen", help="The full pre-write door: provenance policy first, then the detector chain, then the ledger.")
    c_screen_src = c_screen.add_mutually_exclusive_group(required=True)
    c_screen_src.add_argument("--file", default="", help="Read the text from this path.")
    c_screen_src.add_argument("--text", default="", help="Screen this literal text.")
    c_screen.add_argument("--actor-id", default="", help="ActorId for the pending write.")
    c_screen.add_argument("--actor-role", default="", help="ActorRole for the pending write.")
    c_screen.add_argument("--session-id", default="", help="SessionId for the pending write.")
    c_screen.add_argument("--tool-id", default="", help="ToolId for the pending write.")
    c_screen.add_argument("--purpose", default="", help="Purpose for the pending write.")
    c_screen.add_argument("--target", default="", help="Label recorded in the audit entry.")
    c_screen.add_argument("--agent", default="", help="Actor recorded in the audit entry.")
    c_screen.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    c_screen.set_defaults(func=_cmd_compliance_screen)

    c_prov = csub.add_parser("provenance", help="Report the provenance policy and every admitted block that does not satisfy it.")
    c_prov.add_argument("--verbose", action="store_true", help="List every offending block instead of the first 20.")
    c_prov.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    c_prov.set_defaults(func=_cmd_compliance_provenance)

    p_self_update = sub.add_parser(
        "self-update",
        help="Check PyPI for a newer mind-mem and upgrade this install.",
    )
    p_self_update.add_argument("--check", action="store_true", help="Report only; exit 10 if an update is available.")
    p_self_update.add_argument("--yes", "-y", action="store_true", help="Upgrade without prompting.")
    p_self_update.add_argument("--pre", action="store_true", help="Include pre-releases.")
    p_self_update.set_defaults(func=_cmd_self_update)

    return parser


def _run_auto_update_hook(args: argparse.Namespace) -> None:
    """Best-effort, interval-gated auto-update check — belt-and-braces on top
    of :func:`mind_mem.self_update.maybe_auto_check`'s own internal guard.
    Any failure here (network, missing config, import error) must never
    break a normal ``mm`` command.
    """
    try:
        from mind_mem import self_update

        cfg_path = os.path.join(_workspace(), "mind-mem.json")
        config: dict[str, Any] = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, encoding="utf-8") as fh:
                config = json.load(fh)
        self_update.maybe_auto_check(config, getattr(args, "cmd", None))
    except Exception as exc:
        logging.getLogger("mind_mem.mm_cli").debug("auto-update hook skipped: %s", exc)


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _run_auto_update_hook(args)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
