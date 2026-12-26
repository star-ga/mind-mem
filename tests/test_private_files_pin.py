# Copyright 2026 STARGA, Inc.
"""Every folder, database and file that the package creates in a store is made for its owner only.

The scan reads the source: a new ``sqlite3.connect``, ``os.makedirs`` or ``open(..., "w")`` takes the helper of
:mod:`mind_mem.private_files`, or it is listed here with the reason why its target is the user's own.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "mind_mem"
#: Folders of tools for the developer of the package: they write no store.
DEVELOPER = ("bench/", "spec/")

#: Where the target is no store of mind-mem, or has another mode on purpose.
USERS_OWN = {
    "agent_bridge.py::VaultBridge.write::os.makedirs": "a folder in the vault of the user",
    "backup_restore.py::backup_workspace::.open": "writes into the open file beside it, which is for its owner only",
    "client_config_io.py::atomic_write_text::os.makedirs": "the config folder of another program",
    "context_core.py::build_core::os.makedirs": "the output path that the caller names, for a bundle that is given away",
    "context_core.py::build_core::open": "the output path that the caller names, for a bundle that is given away",
    "core_export.py::write_okf_bundle::.mkdir": "the output folder that the caller names, for a bundle that is given away",
    "core_export.py::write_okf_bundle::.write_text": "the output folder that the caller names, for a bundle that is given away",
    "mm_cli.py::_cmd_doctor::sqlite3.connect": "the call stands behind a test that the database exists",
    "mm_cli.py::_cmd_audit_model::open": "the output path that the user names, digests only",
    "mm_cli.py::_cmd_compliance_redact::open": "the user's own file, rewritten in place",
    "mm_cli.py::_cmd_export::open": "the output path that the user names",
    "mm_cli.py::_cmd_export::os.makedirs": "the output path that the user names",
    "mm_cli.py::_cmd_install_model::os.makedirs": "the model runner may be another account",
    "mm_cli.py::_cmd_mic_convert::open": "the output path that the user names",
    "model_signing_doors.py::generate_key::.open": "the public half of a key pair",
    "private_files.py::connect_private::sqlite3.connect": "the helper itself",
    "review_preview.py::_seed::os.makedirs": "below a temporary folder of mode 0700",
    "skill_bundle.py::install_skill::.mkdir": "the skill folder of another program",
    "vault_target_guard.py::write_note::open": "a note in the vault of the user, with the mode of the note before it or of the umask",
}


def _writes(call: ast.Call, at: int) -> bool:
    mode = call.args[at] if len(call.args) > at else next((k.value for k in call.keywords if k.arg == "mode"), None)
    return isinstance(mode, ast.Constant) and isinstance(mode.value, str) and bool(set(mode.value) & set("wax"))


def _wide(call: ast.Call) -> str | None:
    """The name of a call that creates an entry with the mode of the umask, or ``None``."""
    name = ast.unparse(call.func)
    given = {keyword.arg for keyword in call.keywords}
    if name.endswith("sqlite3.connect"):
        existing = bool(call.args) and "mode=r" in ast.unparse(call.args[0])  # ro and rw create nothing
        return None if existing or "uri" in given else "sqlite3.connect"
    if name.endswith("os.makedirs") or name.endswith("os.mkdir"):
        return None if "mode" in given or len(call.args) > 1 else name.lstrip("_")
    if name.endswith(".mkdir"):
        return None if "mode" in given else ".mkdir"
    if name == "open" and _writes(call, 1):
        return None if "opener" in given else "open"
    if name.endswith(".open") and not name.startswith(("os.", "tarfile.", "gzip.", "zipfile.")) and _writes(call, 0):
        return ".open"
    if name.endswith((".write_text", ".write_bytes", ".touch")):
        return "." + name.rsplit(".", 1)[1]
    return None


def _scan(root: Path) -> set[str]:
    found: set[str] = set()

    def visit(node: ast.AST, rel: str, qual: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = qual
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = f"{qual}.{child.name}" if qual else child.name
            if isinstance(child, ast.Call) and (name := _wide(child)):
                found.add(f"{rel}::{qual}::{name}")
            visit(child, rel, inner)

    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if not rel.startswith(DEVELOPER):
            visit(ast.parse(path.read_text(encoding="utf-8")), rel, "")
    return found


def test_every_creation_in_a_store_is_for_the_owner_only() -> None:
    found = _scan(ROOT)
    assert found - set(USERS_OWN) == set(), "take make_dirs, connect_private or opener=owner_only of mind_mem.private_files"
    assert set(USERS_OWN) - found == set(), "listed sites that are gone"


def test_positive_control_each_way_to_create_an_entry_is_seen(tmp_path: Path) -> None:
    body = "import os, sqlite3\n\ndef a(p):\n    os.makedirs(p, exist_ok=True)\n\ndef b(p):\n    sqlite3.connect(p, timeout=5)\n\n"
    body += "def c(p):\n    open(p, 'a')\n\ndef d(p):\n    p.mkdir(parents=True)\n\ndef e(p):\n    p.write_text('x')\n\n"
    body += "def fine(p, o):\n    os.makedirs(p, mode=0o700)\n\n"
    body += "    sqlite3.connect(f'file:{p}?mode=ro', uri=True)\n    open(p, 'w', opener=o)\n    open(p)\n"
    (tmp_path / "planted.py").write_text(body, encoding="utf-8")
    assert {site.split("::")[1] for site in _scan(tmp_path)} == set("abcde")
