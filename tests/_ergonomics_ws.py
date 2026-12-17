# Copyright 2026 STARGA, Inc.
"""Workspace builder shared by the agent-ergonomics tests."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
from typing import Any, Iterator

BLOCKS = (
    ("D-20261201-001", "Use PostgreSQL for the billing ledger.", "active", "billing, storage"),
    ("D-20261201-002", "Billing ledger rows are append-only.", "active", "billing"),
    ("D-20261201-003", "Quarantined import says drop the ledger.", "quarantined", "import"),
    ("T-20261201-001", "Migrate the billing ledger by Friday.", "active", "billing, task"),
)


def make_workspace(root: Path, *, enabled: bool = True, blocks: Any = BLOCKS) -> str:
    """A fresh workspace holding *blocks*, with ``v4.agent_ergonomics`` set to *enabled*."""
    from mind_mem.init_workspace import init

    workspace = str(root / "ws")
    with contextlib.redirect_stdout(io.StringIO()):
        init(workspace)
    decisions = ["# Decisions", ""]
    tasks = ["# Tasks", ""]
    for block_id, statement, status, tags in blocks:
        target = decisions if block_id.startswith("D-") else tasks
        target += [f"[{block_id}]", "Date: 2026-12-01", f"Statement: {statement}", f"Status: {status}", f"Tags: {tags}", ""]
    Path(workspace, "decisions", "DECISIONS.md").write_text("\n".join(decisions), encoding="utf-8")
    Path(workspace, "tasks", "TASKS.md").write_text("\n".join(tasks), encoding="utf-8")
    set_flag(workspace, enabled)
    return workspace


def set_flag(workspace: str, enabled: bool) -> None:
    path = Path(workspace, "mind-mem.json")
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    v4 = config.setdefault("v4", {})
    if enabled:
        v4["agent_ergonomics"] = {"enabled": True}
    else:
        v4.pop("agent_ergonomics", None)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


@contextlib.contextmanager
def workspace_env(workspace: str) -> Iterator[None]:
    old = os.environ.get("MIND_MEM_WORKSPACE")
    os.environ["MIND_MEM_WORKSPACE"] = workspace
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("MIND_MEM_WORKSPACE", None)
        else:
            os.environ["MIND_MEM_WORKSPACE"] = old


def run_mm(workspace: str, *argv: str) -> tuple[int, str, str]:
    """``mm <argv>`` in-process against *workspace*: ``(exit code, stdout, stderr)``."""
    from mind_mem import mm_cli

    out, err = io.StringIO(), io.StringIO()
    with workspace_env(workspace), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = mm_cli.main(list(argv))
        except SystemExit as exc:
            code = int(exc.code or 0)
    return code, out.getvalue(), err.getvalue()


def tree_digest(root: str) -> dict[str, bytes]:
    """Every file under *root* with its bytes, for read-only checks."""
    found: dict[str, bytes] = {}
    for base, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(base, name)
            found[os.path.relpath(path, root)] = Path(path).read_bytes()
    return found
