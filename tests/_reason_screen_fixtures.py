# Copyright 2026 STARGA, Inc.
"""Shared steps of the reason-screen tests: the policy, a planted plugin detector, the file census and the ledger.

Every value is a canary of credential form, built at run time so the source holds no such literal.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path

from test_undo_journal_crash_points import _stage

from mind_mem import apply_engine
from mind_mem.spec_binding import SpecBindingManager

GITHUB_CANARY = "ghp_" + "rollbackreason" + "0" * 24
AWS_CANARY = "AKIA" + "REASONSCREEN" + "7Q2X"
PLUGIN_CANARY = "zqx" + "pluginonly" + "canary"
REASON = f"reverting: the change quoted {GITHUB_CANARY} by mistake"
CLEAN = "reverting: the change was wrong"
PROPOSED = os.path.join("intelligence", "proposed", "DECISIONS_PROPOSED.md")
LEDGER = os.path.join(".mind-mem-audit", "chain.jsonl")
PLUGIN = "reasonplug"
PLUGIN_SOURCE = (
    "import re\n"
    "from mind_mem.compliance.detectors import Detector, Finding, CATEGORY_SECRET\n"
    "class ReasonPluginDetector(Detector):\n"
    f"    name = {PLUGIN!r}\n"
    "    category = CATEGORY_SECRET\n"
    "    def scan(self, text):\n"
    "        if 'detector-crash' in text:\n"
    "            raise RuntimeError('provider detail: ' + text)\n"
    f"        hits = re.finditer({PLUGIN_CANARY!r}, text)\n"
    "        return [Finding(start=m.start(), end=m.end(), detector=self.name, category=self.category) for m in hits]\n"
)


def plant_plugin(tmp_path: Path, monkeypatch) -> str:
    """Write the plugin detector module under *tmp_path*, importable; return its ``module:Class`` reference."""
    module = f"reason_plugin_{abs(hash(str(tmp_path))) % 10**8}"
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir(exist_ok=True)
    (plugin_dir / f"{module}.py").write_text(PLUGIN_SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(plugin_dir))
    monkeypatch.delitem(sys.modules, module, raising=False)
    return f"{module}:ReasonPluginDetector"


def set_policy(ws_path: str, mode: str, *, every_detector: bool = False, plugins: list[str] | None = None) -> None:
    """Set the redaction policy (the ``github_token`` subset, or every built-in detector) and re-attest the config."""
    cfg = Path(ws_path, "mind-mem.json")
    data = json.loads(cfg.read_text(encoding="utf-8"))
    policy: dict = {"enabled": True, "mode": mode}
    if not every_detector:
        policy["detectors"] = ["github_token"]
    if plugins:
        policy["plugins"] = plugins
    data.setdefault("v4", {})["redaction"] = policy
    cfg.write_text(json.dumps(data, indent=2), encoding="utf-8")
    SpecBindingManager(str(cfg)).rebind(str(cfg))


def stage(ws_path: str) -> str:
    return _stage(ws_path)


def applied(ws_path: str, monkeypatch) -> tuple[str, str]:
    """Stage and apply one proposal; return ``(proposal id, snapshot id)``."""
    pid = _stage(ws_path)
    monkeypatch.setattr(apply_engine, "check_preconditions", lambda _ws: (True, ["ok"]))
    with contextlib.redirect_stdout(io.StringIO()):
        ok, message = apply_engine.apply_proposal(ws_path, pid)
    assert ok, message
    return pid, os.path.basename(os.path.dirname(message.split("Receipt: ", 1)[1].split(";")[0].strip()))


def rollback(ws_path: str, snap: str, reason: str) -> tuple[bool, str]:
    """The Python door: ``apply_engine.rollback``; returns ``(ok, captured stdout + stderr)``."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        ok = bool(apply_engine.rollback(ws_path, snap, reason=reason))
    return ok, out.getvalue() + err.getvalue()


def files_holding(ws_path: str, needle: str) -> list[str]:
    """Every file under *ws_path* whose bytes hold *needle*."""
    hits = []
    for root, _dirs, files in os.walk(ws_path):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                if needle.encode("utf-8") in handle.read():
                    hits.append(os.path.relpath(path, ws_path))
    return sorted(hits)


def ledger_bytes(ws_path: str) -> bytes:
    path = os.path.join(ws_path, LEDGER)
    return Path(path).read_bytes() if os.path.isfile(path) else b""


def ledger_entries(ws_path: str, target: str) -> list[dict]:
    """The ledger entries filed under *target*."""
    rows = [json.loads(line) for line in ledger_bytes(ws_path).decode("utf-8").splitlines() if line.strip()]
    return [row for row in rows if row.get("target") == target]


def text(ws_path: str, rel: str) -> str:
    return Path(ws_path, rel).read_text(encoding="utf-8")
