# Copyright 2026 STARGA, Inc.
"""``mm trace-run`` and ``mm trace-diff``: the recall stage trace verbs.

Not to be confused with ``mm trace``, which reads the MCP call log.
"""

from __future__ import annotations

from typing import Any


def _cmd_trace_run(args: Any) -> int:
    from .stage_trace_run import QueryFileError, TraceTooLarge, run_trace, write_trace
    from .workspace_registry import selected_workspace

    try:
        doc = run_trace(selected_workspace(), args.queries)
    except QueryFileError as exc:
        print(f"unverified: {exc}")
        return 2
    try:
        write_trace(doc, args.out)
    except TraceTooLarge as exc:
        print(f"unverified: {exc}")
        return 2
    except OSError as exc:
        print(f"unverified: the trace cannot be written to {args.out} ({type(exc).__name__})")
        return 2
    counts: dict[str, int] = {}
    for q in doc["queries"]:
        counts[q["status"]] = counts.get(q["status"], 0) + 1
    summary = ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "0 queries"
    print(f"recall stage trace written: {args.out} ({summary}; lexical {doc['lexical']}; arch {doc['arch']})")
    return 0


def _cmd_trace_diff(args: Any) -> int:
    from .stage_trace_diff import compare

    expect: tuple[str, str] | None = None
    if args.expect_arch:
        parts = [p.strip() for p in args.expect_arch.split(",")]
        if len(parts) != 2 or not all(parts):
            print("unverified: --expect-arch takes two names, A,B")
            return 2
        expect = (parts[0], parts[1])
    code, lines = compare(args.a, args.b, expect_arch=expect)
    for line in lines:
        print(line)
    return code


def add_stage_trace_parser(sub: Any) -> None:
    """Register ``trace-run`` and ``trace-diff``."""
    run = sub.add_parser("trace-run", help="Recall stage trace: run a query set through hybrid recall and write its trace.")
    run.add_argument("--queries", required=True, help='JSON {"scoring_instant", "limit", "queries": [{"qid", "text", "vector"?}]}.')
    run.add_argument("--out", required=True, help="Trace file to write.")
    run.set_defaults(func=_cmd_trace_run)
    diff = sub.add_parser("trace-diff", help="Recall stage trace: print the first differing stage of two traces (exit 0, 1 or 2).")
    diff.add_argument("a", help="First trace file.")
    diff.add_argument("b", help="Second trace file.")
    diff.add_argument("--expect-arch", default=None, help="Required arch of A and B, as A,B (for example x86_64,aarch64).")
    diff.set_defaults(func=_cmd_trace_diff)
