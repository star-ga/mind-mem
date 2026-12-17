"""``mm audit-model``: parser registration and command, split out of ``mm_cli``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def _cmd_audit_model(args: argparse.Namespace) -> int:
    from mind_mem.mm_cli import _use_color
    from mind_mem.model_audit import audit_model, format_report_text

    extra = tuple(args.allow_publisher) if args.allow_publisher else None
    try:
        report = audit_model(args.path, allow_extra_publishers=extra, scan_weights=getattr(args, "scan_weights", False))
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


def add_audit_model_parser(sub: Any) -> None:
    """Register ``mm audit-model`` on the subparsers *sub*."""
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
    p_audit.add_argument(
        "--scan-weights",
        action="store_true",
        help=(
            "Also read the weight bytes and report block-sparse regions and extreme gate values "
            "(opt-in; reads the whole checkpoint, report-only, false-positive rate not measured)."
        ),
    )
    p_audit.set_defaults(func=_cmd_audit_model)
