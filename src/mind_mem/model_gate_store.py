"""On-disk store of the model load gate: registry path, atomic JSON write, clock.

Shared by :mod:`mind_mem.model_gate` (the load-gate registry) and
:mod:`mind_mem.model_promotion` (the weight-promotion ledger written beside
it), so both files get one crash-safe writer. ``model_gate`` re-exports every
name here; import from there.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_REGISTRY_FILENAME = "model_gate.json"


def _registry_path() -> Path:
    """Return the gate-registry path, honouring ``MIND_MEM_GATE_REGISTRY``."""
    override = os.environ.get("MIND_MEM_GATE_REGISTRY", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    home = Path(os.path.expanduser("~/.mind-mem"))
    return home / DEFAULT_REGISTRY_FILENAME


def _load_registry() -> dict[str, dict[str, Any]]:
    """Read the registry from disk; return empty dict on missing/corrupt."""
    p = _registry_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    # Drop entries with the wrong shape so a hand-edited file can't
    # poison subsequent reads.
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write *payload* as JSON — write-temp + os.replace.

    Extracted from ``_save_registry`` so the promotion ledger added in
    5.0.1 gets the same crash-safety the gate registry has always had,
    rather than a second, weaker writer. Serialisation is unchanged
    (``indent=2, sort_keys=True`` + trailing newline), so the registry
    file is byte-for-byte what it was before the extraction.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".gate.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
    except Exception:
        # Clean up the temp file on any error so we don't leak it.
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _save_registry(reg: dict[str, dict[str, Any]]) -> None:
    """Atomically write the registry — write-temp + os.replace."""
    _atomic_write_json(_registry_path(), reg)


def _now_iso() -> str:
    """Timezone-aware UTC ISO timestamp; the ``Z`` suffix matches the
    rest of the mind-mem evidence chain."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
