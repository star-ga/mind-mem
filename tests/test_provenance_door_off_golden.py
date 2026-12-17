# Copyright 2026 STARGA, Inc.
"""With the provenance flag absent, the write doors produce the same bytes as before the door acceptance work.

The goldens under ``tests/fixtures/provenance_doors/`` were written by these
same drivers on the base commit c194bdad004c38ecde315ef3ac9fe06eea99a5ce, so
a change that alters what an import or an apply writes with the policy off
fails here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _provenance_doors import FIVE, env_passphrase, make_workspace, mcp_apply, mm_import, write_proposal

GOLDEN = Path(__file__).parent / "fixtures" / "provenance_doors"


def _strip_volatile(text: str) -> str:
    """Drop the per-run lines (a pipeline hash depends on the workspace path; nothing else is dropped)."""
    return "\n".join(line for line in text.splitlines() if not line.startswith("TransformHash:"))


def test_mm_import_with_the_flag_absent_writes_the_base_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_passphrase(monkeypatch, "markdown")
    workspace = make_workspace(tmp_path, "markdown", None)
    code, err = mm_import(workspace, monkeypatch)
    assert code == 0, err
    written = (workspace / "memory" / "IMPORTED.md").read_text(encoding="utf-8")
    assert _strip_volatile(written) == (GOLDEN / "imported_off.md").read_text(encoding="utf-8")


def test_mcp_apply_with_the_flag_absent_writes_the_base_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_passphrase(monkeypatch, "markdown")
    workspace = make_workspace(tmp_path, "markdown", None)
    write_proposal(workspace, "P-20261217-921", "D-20261217-921", FIVE)
    assert mcp_apply(workspace, monkeypatch, "P-20261217-921").get("status") == "applied"
    written = (workspace / "decisions" / "DECISIONS.md").read_text(encoding="utf-8")
    assert _strip_volatile(written) == (GOLDEN / "decisions_off.md").read_text(encoding="utf-8")
