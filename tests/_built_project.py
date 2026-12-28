# Copyright 2026 STARGA, Inc.
"""A small project with the layout of this one, and the members that a build of it has, for the gate of the built archives."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
from pathlib import Path

INFO, DATA, FOLDER = "mind_mem-1.0.dist-info", "mind_mem-1.0.data/data", "mind_mem-1.0"
CRITICAL = {"recall.py": b"source recall\n", "storage/sharded_pg.py": b"source pg\n"}
_PYPROJECT = """
[project]
name = "mind-mem"
version = "1.0"
description = "Memory."
readme = "README.md"
license = { text = "Apache-2.0" }
requires-python = ">=3.11"
authors = [{ name = "A Name", email = "a@example.org" }]
keywords = ["memory", "recall"]
classifiers = ["Typing :: Typed"]
dependencies = []
[project.optional-dependencies]
test = ["pytest>=7.4,<10.0", "PyJWT[crypto]>=2.13.0"]
[project.urls]
Homepage = "https://example.org"
[project.scripts]
mm = "mind_mem.mm_cli:main"
[tool.setuptools]
py-modules = ["mcp_server"]
package-dir = {"" = "src"}
[tool.setuptools.package-data]
mind_mem = ["_integrity_manifest.json", "templates/*"]
[tool.setuptools.data-files]
"share/mind-mem/kernels" = ["mind/*.mind"]
"""
_SOURCES = {
    "pyproject.toml": _PYPROJECT.encode(),
    "README.md": b"# Memory\n\nThe text.\n",
    "LICENSE": b"the licence\n",
    "setup.py": b"from setuptools import setup\n\nsetup()\n",
    "mind/bm25.mind": b"kernel\n",
    "tests/test_one.py": b"def test_one(): ...\n",
    "src/mcp_server.py": b"import mind_mem\n",
    "src/mind_mem/__init__.py": b"",
    "src/mind_mem/mm_cli.py": b"def main(): ...\n",
    "src/mind_mem/protection.py": b"_CRITICAL_MODULES = ('recall.py', 'storage/sharded_pg.py')\n",
    "src/mind_mem/storage/__init__.py": b"",
    "src/mind_mem/templates/MEMORY.md": b"# Memory\n",
    **{f"src/mind_mem/{name}": data for name, data in CRITICAL.items()},
}
#: The form that setuptools gives it: the parts of a version limit in its own order, and the text at the end.
METADATA = b"""Metadata-Version: 2.4
Name: mind-mem
Version: 1.0
Summary: Memory.
Author-email: A Name <a@example.org>
License: Apache-2.0
Project-URL: Homepage, https://example.org
Keywords: memory,recall
Classifier: Typing :: Typed
Requires-Python: >=3.11
Description-Content-Type: text/markdown
License-File: LICENSE
Provides-Extra: test
Requires-Dist: pytest<10.0,>=7.4; extra == "test"
Requires-Dist: PyJWT[crypto]>=2.13.0; extra == "test"
Dynamic: license-file

# Memory

The text.
"""
_COMMANDS, _TOP = b"[console_scripts]\nmm = mind_mem.mm_cli:main\n", b"mcp_server\nmind_mem\n"


def make(root: Path) -> Path:
    """Write the project below *root*; returns its ``src`` folder."""
    for name, data in _SOURCES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root / "src"


def wheel_members(manifest: bytes) -> dict[str, bytes]:
    """Every member but ``RECORD`` (:func:`record_of`)."""
    code = {name.removeprefix("src/"): data for name, data in _SOURCES.items() if name.startswith("src/")}
    return {
        **code,
        "mind_mem/_integrity_manifest.json": manifest,
        f"{DATA}/share/mind-mem/kernels/bm25.mind": _SOURCES["mind/bm25.mind"],
        f"{INFO}/licenses/LICENSE": _SOURCES["LICENSE"],
        f"{INFO}/METADATA": METADATA,
        f"{INFO}/WHEEL": b"Wheel-Version: 1.0\nGenerator: setuptools (84.2.1)\nRoot-Is-Purelib: true\nTag: py3-none-any\n\n",
        f"{INFO}/entry_points.txt": _COMMANDS,
        f"{INFO}/top_level.txt": _TOP,
    }


def record_of(members: dict[str, bytes]) -> bytes:
    out = io.StringIO()
    rows = csv.writer(out, lineterminator="\n")
    for name, data in members.items():
        rows.writerow([name, "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(), len(data)])
    rows.writerow([f"{INFO}/RECORD", "", ""])
    return out.getvalue().encode()


def sdist_members(manifest: bytes) -> dict[str, bytes]:
    egg = "src/mind_mem.egg-info"
    inside = {
        **_SOURCES,
        "src/mind_mem/_integrity_manifest.json": manifest,
        "PKG-INFO": METADATA,
        "setup.cfg": b"[egg_info]\ntag_build = \ntag_date = 0\n\n",
        f"{egg}/PKG-INFO": METADATA,
        f"{egg}/entry_points.txt": _COMMANDS,
        f"{egg}/requires.txt": b"\n[test]\npytest<10.0,>=7.4\nPyJWT[crypto]>=2.13.0\n",
        f"{egg}/top_level.txt": _TOP,
        f"{egg}/dependency_links.txt": b"\n",
    }
    inside[f"{egg}/SOURCES.txt"] = "\n".join(sorted(_SOURCES)).encode()
    return {f"{FOLDER}/{name}": data for name, data in inside.items()}
