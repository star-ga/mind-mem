# Copyright 2026 STARGA, Inc.
"""Scorecard disclosures of the LongMemEval-S full-run driver.

Moved out of ``longmemeval_full_run.py`` unchanged (that file imports them
back), plus the line for the opt-in recent-window arm.
"""

from __future__ import annotations

from typing import Any

from mind_mem.bench.longmemeval_suite import FINDINGS_REF


def embedder_disclosure(config: dict[str, Any] | None, probe_rows: list[dict[str, Any]]) -> str:
    """Whether the vector leg was actually EXERCISED — measured, not labelled.

    The scorecard's ``Embedder:`` line is free text a caller types on the
    command line. It is not evidence of anything: a run can print
    ``Embedder: mxbai`` while the dense leg never executes. The probe is
    closer but still not the answer — ``vector_available`` records that
    ``sentence_transformers`` *imports*, which on this box is ``True`` even
    for a pure-BM25 run. Reporting deps-present next to a lexical-only number
    is exactly the declared-vs-effective confusion the probe exists to kill.

    So this renders three separate facts and never collapses them:

    * deps importable (from the probe),
    * whether a vector leg was **configured** for this run (from the config
      that was actually handed to the adapter, not from a CLI string),
    * the effective backend the probe reconciled against disk.

    It is derived from config + probe rather than instrumented inside
    ``recall``; the line says so, so nobody upgrades it to a stronger claim
    than it is.
    """
    recall_cfg = (config or {}).get("recall", {}) if isinstance(config, dict) else {}
    recall_cfg = recall_cfg if isinstance(recall_cfg, dict) else {}
    vector_cfg = recall_cfg.get("vector", {})
    vector_cfg = vector_cfg if isinstance(vector_cfg, dict) else {}
    backend = str(recall_cfg.get("backend", "scan"))
    configured = bool(vector_cfg.get("enabled", False)) or backend in {"hybrid", "vector"}

    deps = sorted({bool(p.get("vector_available", False)) for p in probe_rows})
    backends = sorted({str(p.get("effective_backend", "unknown")) for p in probe_rows})

    lines = ["", "## Retrieval legs actually exercised", ""]
    deps_shown = deps if len(deps) != 1 else deps[0]
    lines.append(f"- **Vector deps importable:** `{deps_shown}` — this is a *dependency* fact, not a pipeline fact.")
    lines.append(
        f"- **Vector leg exercised:** `{configured}` "
        + (
            "— a dense/hybrid leg was configured for this run."
            if configured
            else "— **no** dense leg was configured, so this number is lexical-only regardless of what the `Embedder:` line above says."
        )
    )
    lines.append(f"- **Effective backend(s) probed:** `{', '.join(backends) if backends else 'unknown'}`")
    lines.append(f"- **Effective embedder:** `{'see config' if configured else 'none — BM25F lexical only'}`")
    lines.append(
        "- *Basis:* derived from the config handed to the adapter plus the per-question "
        "pipeline probe. It is not instrumentation inside `recall`, and is not evidence "
        "that a configured leg produced every score."
    )
    lines.append("")
    return "\n".join(lines)


def timeout_disclosure(timed_out: int, evaluated: int, qtimeout_s: float) -> str:
    """The paragraph a reader needs to interpret the number above it."""
    lines = ["", "## Unit isolation and timeouts", ""]
    lines.append(
        f"- Each question ran in its own process with a hard `SIGKILL` at "
        f"{qtimeout_s:g}s (process group included). `signal.alarm` cannot preempt a "
        f"native stage, which is why the earlier harness could not skip pathological "
        f"haystacks — see `{FINDINGS_REF}`."
    )
    lines.append(
        f"- **Questions killed or crashed: {timed_out} / {evaluated}.** Each is scored as a "
        "MISS (empty retrieval), the conservative direction for a claim about our own "
        "retrieval. The count is published so the exclude-timeouts variant can be "
        "computed; it is never dropped silently."
    )
    lines.append(
        "- Rows are appended and fsynced per question, so this run is resumable: "
        "re-running with the same `--ndjson` skips question ids already present."
    )
    lines.append("")
    return "\n".join(lines)


def window_disclosure(window: int) -> str:
    """The line that marks a run of the recent-window A/B arm. Empty when the arm is off."""
    if not window:
        return ""
    return (
        f"\n## Recent-window arm (A/B, not the default)\n\n- The last {window} block(s) of the active "
        "session were placed first, unscored; the rest of the budget came only from older blocks. "
        "Each haystack session is one block, so the arm applies only at size 1.\n"
    )
