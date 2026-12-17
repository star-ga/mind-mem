# Copyright 2026 STARGA, Inc.
"""``mm receipt identity`` and ``mm receipt occurrences`` verbs.

``identity`` provisions, shows, moves, marks a replica and forks the ledger
identity; ``occurrences`` exports, verifies and compares occurrence packages.
Split out of :mod:`mind_mem.mm_cli`, which calls :func:`register` once on its
``receipt`` subparsers. Every verb prints one JSON object and exits non-zero on
a refusal, so a script can tell a refused step from a recorded one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["register"]


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _run(step: Callable[[], dict[str, Any]], status: str) -> int:
    from mind_mem.receipt_identity import IdentityError

    try:
        record = step()
    except (IdentityError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        _emit({"status": "refused", "reason": str(exc)})
        return 1
    _emit({"status": status, "identity": record})
    return 0


def _identity_handlers(workspace: Callable[[], str]) -> dict[str, Callable[[argparse.Namespace], int]]:
    import mind_mem.receipt_identity as rid

    def show(args: argparse.Namespace) -> int:
        try:
            status = rid.identity_status(workspace())
        except (rid.IdentityError, OSError) as exc:
            _emit({"status": "refused", "reason": str(exc)})
            return 1
        _emit(status)
        return 0 if status["continuity"]["verdict"] in ("continuous", "replica") else 1

    return {
        "provision": lambda a: _run(lambda: rid.provision(workspace(), tenant=a.tenant), "provisioned"),
        "show": show,
        "move": lambda a: _run(lambda: rid.record_move(workspace()), "moved"),
        "replica": lambda a: _run(lambda: rid.mark_replica(workspace()), "replica"),
        "fork": lambda a: _run(lambda: rid.fork(workspace(), reason=a.reason, tenant=a.tenant), "forked"),
    }


def _write_new(path: str, data: bytes) -> None:
    """Create *path*; an existing file or a symlink is refused, never replaced."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _occurrence_handlers(workspace: Callable[[], str]) -> dict[str, Callable[[argparse.Namespace], int]]:
    import mind_mem.receipt_occurrences as occ

    def export(args: argparse.Namespace) -> int:
        try:
            data = occ.export_occurrences(
                workspace(), profile=args.profile, audience=args.audience, purpose=args.purpose, tenant=args.tenant
            )
            _write_new(args.out, data)
        except (occ.ReceiptError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            _emit({"status": "refused", "reason": str(exc)})
            return 1
        package = json.loads(data)
        _emit({"status": "exported", "bytes": len(data), "occurrences": len(package["occurrences"]), "profile": args.profile})
        return 0

    def verify(args: argparse.Namespace) -> int:
        report = occ.verify_occurrences(Path(args.input), expected_package_sha256=args.expected_package_sha256, tenant=args.tenant)
        _emit(report)
        return 0 if report["status"] == "locally_consistent" else 1

    def compare(args: argparse.Namespace) -> int:
        result = occ.compare_occurrences(Path(args.first), Path(args.second))
        _emit(result)
        return 0 if result["verdict"] in ("idempotent", "consistent", "distinct") else 1

    return {"export": export, "verify": verify, "compare": compare}


def _register_occurrences(rsub: Any, workspace: Callable[[], str]) -> None:
    import mind_mem.receipt_occurrences as occ

    handlers = _occurrence_handlers(workspace)
    p_occ = rsub.add_parser("occurrences", help="Export, verify and compare portable occurrence packages.")
    osub = p_occ.add_subparsers(dest="occurrences_cmd", required=True)
    export = osub.add_parser("export", help="Capture an occurrence package to a new file.")
    export.add_argument("--out", required=True, help="New output path; existing files and symlinks are refused.")
    export.add_argument("--profile", choices=occ.PROFILES, default=occ.PROFILES[0], help="Disclosure profile.")
    export.add_argument("--audience", default="local", help="local, or external (digest-only profile).")
    export.add_argument("--purpose", default="audit", help="audit or debugging.")
    export.add_argument("--tenant", default=None, help="Tenant scope; must match the identity's tenant.")
    verify = osub.add_parser("verify", help="Verify a package offline; exit 0 only when locally consistent.")
    verify.add_argument("--input", required=True, help="Regular, non-symlink package path.")
    verify.add_argument("--tenant", default=None, help="Refuse a package scoped to another tenant.")
    verify.add_argument("--expected-package-sha256", default=None, help="Independently retained package digest.")
    compare = osub.add_parser("compare", help="Tell an idempotent redelivery from a conflict or another lineage.")
    compare.add_argument("first", help="First package path.")
    compare.add_argument("second", help="Second package path.")
    for name, parser in (("export", export), ("verify", verify), ("compare", compare)):
        parser.set_defaults(func=handlers[name])


def register(rsub: Any, workspace: Callable[[], str]) -> None:
    """Add ``identity`` and ``occurrences`` to ``mm receipt``; *workspace* resolves the workspace at run time."""
    _register_occurrences(rsub, workspace)
    handlers = _identity_handlers(workspace)
    p_identity = rsub.add_parser("identity", help="Provision and keep the served ledger's portable identity.")
    isub = p_identity.add_subparsers(dest="identity_cmd", required=True)
    helps = {
        "provision": "Mint the ledger id for this ledger file (once).",
        "show": "Print the identity and its continuity verdict; exit 1 unless continuous or replica.",
        "move": "Record an exclusive move of the writer to this file (same ledger id).",
        "replica": "Mark this copy a read-only replica at its current row count.",
        "fork": "Mint a new ledger id that names the old one as predecessor.",
    }
    for name, text in helps.items():
        parser = isub.add_parser(name, help=text)
        if name in ("provision", "fork"):
            parser.add_argument("--tenant", default=None, help="Optional tenant the identity serves.")
        if name == "fork":
            parser.add_argument("--reason", choices=("fork", "recovery"), default="fork", help="Why the lineage forks.")
        parser.set_defaults(func=handlers[name])
