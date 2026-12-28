# Copyright 2026 STARGA, Inc.
"""Shared steps of the census reason-door tests: credential-form canaries, the policy file and the file census.

Each value is built at run time so the source holds no such literal.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

GITHUB = "ghp_" + "censusreason" + "0" * 26
AWS = "AKIA" + "CENSUSREASON" + "7Q2X"
SECRET_KEY = "sk-" + "censusreason" + "1" * 14
PEM_BODY = "MIIEcensus" + "PEMbody" + "Q" * 24
PEM = "-----BEGIN " + "PRIVATE KEY-----\n" + PEM_BODY + "\n-----END " + "PRIVATE KEY-----"
CANARIES = (GITHUB, AWS, SECRET_KEY, PEM_BODY)
REASON = f"sealing: the operator quoted {GITHUB} and {AWS} and {SECRET_KEY}\n{PEM}"
CLEAN = "sealing: the stale writer forked the chain"
LEDGER = os.path.join(".mind-mem-audit", "chain.jsonl")


def set_policy(folder: str, mode: str, *, detectors: list[str] | None = None, plugins: list[str] | None = None) -> None:
    """Write ``mind-mem.json`` in *folder* with the ``v4.redaction`` policy *mode* (every built-in detector by default)."""
    policy: dict = {"enabled": True, "mode": mode}
    if detectors is not None:
        policy["detectors"] = detectors
    if plugins:
        policy["plugins"] = plugins
    Path(folder).mkdir(parents=True, exist_ok=True)
    Path(folder, "mind-mem.json").write_text(json.dumps({"v4": {"redaction": policy}}), encoding="utf-8")


def holders(folder: str) -> dict[str, list[str]]:
    """Each canary that some file under *folder* holds, with the files that hold it."""
    found: dict[str, list[str]] = {}
    for root, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                data = handle.read()
            for canary in CANARIES:
                if canary.encode("utf-8") in data:
                    found.setdefault(canary, []).append(os.path.relpath(path, folder))
    return found


def entries(folder: str, target: str) -> list[dict]:
    """The redaction ledger entries under *folder* filed under *target*."""
    path = os.path.join(folder, LEDGER)
    if not os.path.isfile(path):
        return []
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if row.get("target") == target]


def snapshot(folder: str) -> dict[str, bytes]:
    """Every file under *folder* (the ``mind-mem.json`` policy left out) and its bytes."""
    out: dict[str, bytes] = {}
    for root, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            if name != "mind-mem.json":
                out[os.path.relpath(path, folder)] = Path(path).read_bytes()
    return out
