"""Shared helpers for the sealed-file index tests: a small workspace with a
plain file and a file that is sealed with the store's own cipher."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

PASSPHRASE = "sealed-index-test-passphrase"
PLAIN_TOKEN = "quillfernplain"
SEALED_TOKEN = "zephyrmarrowsealed"
# Planted in the sealed block and never used as a query, so a byte search for it
# cannot be satisfied by a logged query string.
SEALED_SECRET = "obsidianwharfsecret"
PLAIN_ID = "D-20260601-001"
SEALED_ID = "T-20260601-001"


def block(bid: str, statement: str) -> str:
    return f"[{bid}]\nStatement: {statement}\nStatus: active\nDate: 2026-06-01\n\n---\n"


def make_workspace(root: Path, *, backend: str = "encrypted") -> Path:
    ws = root / "ws"
    for sub in ("decisions", "tasks", "entities", "intelligence", "memory"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    config = {"recall": {"backend": "bm25"}, "block_store": {"backend": backend}}
    (ws / "mind-mem.json").write_text(json.dumps(config), encoding="utf-8")
    (ws / "decisions" / "DECISIONS.md").write_text(block(PLAIN_ID, f"the {PLAIN_TOKEN} decision stands"), encoding="utf-8")
    (ws / "tasks" / "TASKS.md").write_text(block(SEALED_ID, f"the {SEALED_TOKEN} task is private {SEALED_SECRET}"), encoding="utf-8")
    return ws


def seal(ws: Path, rel_path: str = "tasks/TASKS.md") -> None:
    """Encrypt one corpus file in place with the store's own cipher."""
    from mind_mem.encryption import EncryptionManager

    EncryptionManager(str(ws), os.environ["MIND_MEM_ENCRYPTION_PASSPHRASE"]).encrypt_file(str(ws / rel_path))


def unseal(ws: Path, rel_path: str = "tasks/TASKS.md") -> None:
    from mind_mem.encryption import EncryptionManager

    EncryptionManager(str(ws), os.environ["MIND_MEM_ENCRYPTION_PASSPHRASE"]).decrypt_file_in_place(str(ws / rel_path))


def derived_files(ws: Path) -> list[Path]:
    """Every file under the workspace that is not a corpus file or the config."""
    corpus = {"decisions", "tasks", "entities", "intelligence", "memory"}
    out = []
    for path in ws.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ws).parts
        if rel[0] in corpus or path.name == "mind-mem.json":
            continue
        out.append(path)
    return out


def hits(ws: Path, token: str) -> list[str]:
    """Derived files whose bytes hold *token*, in any case."""
    needle = token.encode("utf-8")
    return sorted(str(p.relative_to(ws)) for p in derived_files(ws) if needle in p.read_bytes().lower())


def rows_naming(ws: Path, block_id: str) -> dict[str, int]:
    """Count rows that name *block_id* in each table of recall.db."""
    db = ws / ".mind-mem-index" / "recall.db"
    found: dict[str, int] = {}
    conn = sqlite3.connect(str(db))
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table')")]
        for table in tables:
            if table.endswith(("_data", "_idx", "_docsize", "_config", "_content")):
                continue
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]  # nosec B608 - names from sqlite_master
            for col in cols:
                n = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE CAST({col} AS TEXT) LIKE ?", (f"%{block_id}%",)).fetchone()[0]  # nosec B608
                if n:
                    found[f"{table}.{col}"] = found.get(f"{table}.{col}", 0) + n
    finally:
        conn.close()
    return found
