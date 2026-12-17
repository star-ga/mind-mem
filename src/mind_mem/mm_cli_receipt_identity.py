# Copyright 2026 STARGA, Inc.
"""``mm receipt identity`` verbs: provision, show, move, replica and fork the ledger identity.

Split out of :mod:`mind_mem.mm_cli`, which calls :func:`register` once on its
``receipt`` subparsers. Every verb prints one JSON object and exits non-zero on
a refusal, so a script can tell a refused move from a recorded one.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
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


def register(rsub: Any, workspace: Callable[[], str]) -> None:
    """Add ``identity`` to the ``mm receipt`` subcommands; *workspace* resolves the workspace at run time."""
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
