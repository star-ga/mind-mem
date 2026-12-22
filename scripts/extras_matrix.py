#!/usr/bin/env python3
"""The extras install matrix, read from ``pyproject.toml`` (``.github/workflows/extras-install.yml``).

Every published extra gets one row: the extra, one module that the extra
brings (from a distribution it requires) and whether it needs torch, which the
workflow takes from its CPU index first. A published extra with no row here, or
a row for an extra that is no longer published, or a module whose
distribution the extra does not require, fails, so a new extra cannot be
missed.

Usage::

    python3 scripts/extras_matrix.py          # prints ``extras=<json>`` for $GITHUB_OUTPUT, exit 1 on a gap
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import tomllib

ROOT = Path(__file__).resolve().parent.parent
#: extra -> (distribution the extra requires, module it brings)
MODULES = {
    "test": ("pytest", "pytest"),
    "api": ("fastapi", "fastapi"),
    "postgres": ("psycopg", "psycopg"),
    "mcp": ("fastmcp", "fastmcp"),
    "embeddings": ("onnxruntime", "onnxruntime"),
    "cross-encoder": ("sentence-transformers", "sentence_transformers"),
    "benchmark": ("pytest-benchmark", "pytest_benchmark"),
    "red-team": ("inspect-petri", "inspect_petri"),
    "accelerated": ("cython", "Cython"),
    "otel": ("opentelemetry-sdk", "opentelemetry.sdk"),
    "all": ("sentence-transformers", "sentence_transformers"),
}
#: Distributions that pull torch: torch then comes from its CPU index, never the CUDA build.
TORCH = {"sentence-transformers", "torch"}


def _name(spec: str) -> str:
    match = re.match(r"[A-Za-z0-9._-]+", spec)
    return re.sub(r"[-_.]+", "-", match.group(0)).lower() if match else ""


def matrix(pyproject: Path = ROOT / "pyproject.toml") -> list[dict[str, Any]]:
    """One row for each published extra. Raises ``SystemExit`` on a gap."""
    extras = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    problems = [f"published extra {e!r} has no row" for e in sorted(set(extras) - set(MODULES))]
    problems += [f"row {e!r} names an extra that is not published" for e in sorted(set(MODULES) - set(extras))]
    rows = []
    for extra in sorted(set(extras) & set(MODULES)):
        names = {_name(spec) for spec in extras[extra]}
        distribution, module = MODULES[extra]
        if _name(distribution) not in names:
            problems.append(f"extra {extra!r} does not require {distribution!r}, so it does not bring {module!r}")
        rows.append({"extra": extra, "module": module, "torch": bool(names & TORCH)})
    if problems:
        raise SystemExit("extras matrix: " + "; ".join(problems))
    return rows


def main() -> int:
    print("extras=" + json.dumps(matrix(), separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
