# Copyright 2026 STARGA, Inc.
"""Issue an API key from a shell: the operator's door to a key that is a party of its own.

    python3 -m mind_mem.api.issue_key --agent-id alice --scope admin

A key created over REST belongs to the party that created it, so it does not
approve what that party proposed. A key issued here has no issuer. The key is
printed once and only its hash is stored.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from mind_mem.api.api_keys import APIKeyStore
from mind_mem.api.principals import checked_key_name


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m mind_mem.api.issue_key", description=__doc__.splitlines()[0])
    parser.add_argument("--agent-id", required=True, help="Name of the agent or person that holds the key.")
    parser.add_argument("--scope", action="append", default=[], help="Access scope; repeat for more (user, admin). Default: user.")
    parser.add_argument("--expires-in-days", type=int, default=90, help="Validity in days, 1 to 3650 (default: 90).")
    parser.add_argument("--db", default=os.environ.get("MIND_MEM_API_KEY_DB"), help="Key store path (default: MIND_MEM_API_KEY_DB).")
    args = parser.parse_args(argv)
    try:
        if not args.db:
            raise ValueError("no key store: set MIND_MEM_API_KEY_DB or pass --db")
        if not 1 <= args.expires_in_days <= 3650:
            raise ValueError("--expires-in-days must be 1 to 3650")
        store = APIKeyStore(args.db, production=os.environ.get("MIND_MEM_ENV", "production") == "production")
        print(store.create(checked_key_name(args.agent_id), args.scope or ["user"], args.expires_in_days))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
