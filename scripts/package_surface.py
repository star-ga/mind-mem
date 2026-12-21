#!/usr/bin/env python3
"""Package surface gate: the shipped wheel and sdist may not grow unseen.

Reads a built wheel and sdist and extracts what the package declares or does at
install time and at run time:

* ``entry_points``: every console script and entry point;
* ``mcp_tools``: every MCP tool name any shipped module registers (``<x>.tool(<fn>)``,
  ``<x>.add_tool``, ``@<x>.tool`` and ``@<x>.tool(...)``, also through a bound name).
  With ``--runtime-tools`` the gate also imports the built wheel's server and adds
  every tool it registers at run time, however the registration is spelled;
* ``dependencies``: every runtime requirement, by name and extra;
* ``install_hooks``: the sdist's ``setup.py`` digest, its build system, any
  other top-level Python file in the sdist, ``.pth`` files and data scripts in
  the wheel;
* ``network_hosts``: every host in a URL string literal in shipped code;
* ``subprocess_targets``: every program that shipped code starts, or the call
  site when the program is not a literal;
* ``dynamic_exec``: every ``eval``/``exec``/``compile`` call site whose code is not a literal;
* ``encoded_blobs``: every base64 or hex literal of ``BLOB_LIMIT`` characters or
  more, and every bytes literal of that size;
* ``vendored``: the SHA-256 of every non-Python file shipped in the package.

The result must equal the allow-list in ``security/package-surface.json``. A
change that grows (or shrinks) the surface fails until the same change updates
the allow-list. Text files are hashed with line endings normalised, so the
result is the same on every host and checkout.

Usage::

    python3 scripts/package_surface.py --check              # build, compare, exit 1 on any difference
    python3 scripts/package_surface.py --check --dist dist  # compare already-built files
    python3 scripts/package_surface.py --write              # rewrite the allow-list
    python3 scripts/package_surface.py --check --runtime-tools  # also list the tools the server registers
"""

from __future__ import annotations

import argparse
import ast
import configparser
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_surface_scan import Scan, mcp_tools  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ALLOW_LIST = ROOT / "security" / "package-surface.json"
#: Written by the release job just before the build and checked by check_built_integrity.py.
GENERATED = {"mind_mem/_integrity_manifest.json"}
_BUILD = (
    "import sys; sys.modules['Cython'] = None; sys.modules['Cython.Build'] = None; "
    "from setuptools import build_meta; print(build_meta.{fn}({out!r}))"
)


def _digest(data: bytes) -> str:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return hashlib.sha256(data).hexdigest()
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def build(out: Path) -> tuple[Path, Path]:
    """Build the sdist from the checkout, then the wheel from the sdist, offline."""
    run = {"check": True, "capture_output": True, "text": True, "encoding": "utf-8"}
    name = subprocess.run([sys.executable, "-c", _BUILD.format(fn="build_sdist", out=str(out))], cwd=ROOT, **run).stdout.split()[-1]  # type: ignore[call-overload]
    sdist = out / name
    unpacked = Path(tempfile.mkdtemp(dir=out))
    with tarfile.open(sdist) as tar:
        tar.extractall(unpacked, filter="data")
    top = next(p for p in unpacked.iterdir() if p.is_dir())
    name = subprocess.run([sys.executable, "-c", _BUILD.format(fn="build_wheel", out=str(out))], cwd=top, **run).stdout.split()[-1]  # type: ignore[call-overload]
    return out / name, sdist


def wheel_members(wheel: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(wheel) as zf:
        return {n: zf.read(n) for n in zf.namelist() if not n.endswith("/")}


def sdist_members(sdist: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    with tarfile.open(sdist) as tar:
        for member in tar.getmembers():
            handle = tar.extractfile(member) if member.isfile() else None
            if handle is not None:
                out[member.name.split("/", 1)[1] if "/" in member.name else member.name] = handle.read()
    return out


def _requirements(metadata: str) -> list[str]:
    out = set()
    for line in metadata.splitlines():
        if not line.startswith("Requires-Dist:"):
            continue
        spec = line.split(":", 1)[1].strip()
        name = re.sub(r"[-_.]+", "-", re.match(r"[A-Za-z0-9._-]+", spec).group(0)).lower()  # type: ignore[union-attr]
        extra = re.search(r"extra\s*==\s*['\"]([^'\"]+)['\"]", spec)
        out.add(f"{name}[{extra.group(1)}]" if extra else name)
    return sorted(out)


def surface(wheel: Path, sdist: Path) -> dict[str, Any]:
    wm, sm = wheel_members(wheel), sdist_members(sdist)
    dist_info = next(n.split("/")[0] for n in wm if n.split("/")[0].endswith(".dist-info"))
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # type: ignore[assignment,method-assign]
    parser.read_string(wm.get(f"{dist_info}/entry_points.txt", b"").decode("utf-8"))
    entry_points = sorted(f"{g}:{k} = {v}" for g in parser.sections() for k, v in parser.items(g))
    code = {n: d for n, d in wm.items() if n.startswith("mind_mem/") and n.endswith(".py")}
    hosts, targets, dynamic, blobs = set(), set(), set(), set()
    for path, data in sorted(code.items()):
        scan = Scan(path[:-3].replace("/", "."))
        scan.visit(ast.parse(data.decode("utf-8"), filename=path))
        hosts |= scan.hosts
        targets |= scan.targets
        dynamic |= scan.dynamic
        blobs |= scan.blobs
    pyproject = tomllib.loads(sm["pyproject.toml"].decode("utf-8"))
    hooks = {
        "sdist_setup_py_sha256": _digest(sm["setup.py"]) if "setup.py" in sm else None,
        "sdist_top_level_python": sorted(n for n in sm if "/" not in n and n.endswith(".py")),
        "build_system": pyproject.get("build-system", {}),
        "wheel_pth_files": sorted(n for n in wm if n.endswith(".pth")),
        "wheel_data_scripts": sorted(n for n in wm if ".data/scripts/" in n),
    }
    vendored = {n: _digest(d) for n, d in sorted(wm.items()) if n.startswith("mind_mem/") and not n.endswith(".py") and n not in GENERATED}
    return {
        "entry_points": entry_points,
        "mcp_tools": mcp_tools(code),
        "dependencies": _requirements(wm[f"{dist_info}/METADATA"].decode("utf-8")),
        "install_hooks": hooks,
        "network_hosts": sorted(hosts),
        "subprocess_targets": sorted(targets),
        "dynamic_exec": sorted(dynamic),
        "encoded_blobs": sorted(blobs),
        "vendored": vendored,
    }


#: Run with the unpacked wheel first on the import path: the tools the shipped server registers.
_LIST_TOOLS = (
    "import asyncio, json, os, mind_mem\n"
    "assert os.path.realpath(mind_mem.__file__).startswith(os.path.realpath(os.getcwd())), mind_mem.__file__\n"
    "from mind_mem.mcp.server import mcp\n"
    "try:\n    tools = asyncio.run(mcp.list_tools(run_middleware=False))\n"
    "except TypeError:\n    tools = asyncio.run(mcp.list_tools())\n"
    "print(json.dumps(sorted(tool.name for tool in tools)))\n"
)


def runtime_tools(wheel: Path, python: str = sys.executable) -> list[str]:
    """Every MCP tool the wheel's server registers when it is imported.

    The wheel is unpacked and put first on the import path of *python*, which
    must have the runtime dependencies installed. This sees a registration the
    source scan cannot read (a computed attribute, a wrapper, a write into the
    server's tool table), so the gate does not rest on the scan for tools.
    """
    with tempfile.TemporaryDirectory(prefix="package-surface-wheel-") as tmp:
        with zipfile.ZipFile(wheel) as zf:
            zf.extractall(tmp)
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "MIND_MEM_WORKSPACE"}}
        env["PYTHONPATH"] = tmp
        run = {"cwd": tmp, "env": env, "check": True, "capture_output": True, "text": True, "encoding": "utf-8"}
        out = subprocess.run([python, "-c", _LIST_TOOLS], **run)  # type: ignore[call-overload]
    return list(json.loads(out.stdout.strip().splitlines()[-1]))


def compare(found: dict[str, Any], allowed: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per check class, what the build has that the allow-list lacks, and the reverse."""
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(set(found) | set(allowed)):
        have, want = found.get(key), allowed.get(key)
        if have == want:
            continue
        if isinstance(have, list) and isinstance(want, list):
            out[key] = {"added": sorted(set(have) - set(want)), "removed": sorted(set(want) - set(have))}
        elif isinstance(have, dict) and isinstance(want, dict):
            out[key] = {"changed": sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))}
        else:
            out[key] = {"found": have, "allowed": want}
    return out


def _artifacts(dist: Path | None, tmp: Path) -> tuple[Path, Path]:
    if dist is None:
        return build(tmp)
    wheels, sdists = sorted(dist.glob("mind_mem-*.whl")), sorted(dist.glob("mind_mem-*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit(f"expected one wheel and one sdist in {dist}")
    return wheels[0], sdists[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    parser.add_argument("--dist", type=Path, help="directory holding one built wheel and one sdist")
    parser.add_argument("--allow-list", type=Path, default=ALLOW_LIST)
    parser.add_argument("--runtime-tools", action="store_true", help="also import the wheel's server and list its tools")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="package-surface-") as tmp:
        wheel, sdist = _artifacts(args.dist, Path(tmp))
        found = surface(wheel, sdist)
        if args.runtime_tools:
            found["mcp_tools"] = sorted(set(found["mcp_tools"]) | set(runtime_tools(wheel)))
    if args.write:
        args.allow_list.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.allow_list}")
        return 0
    diff = compare(found, json.loads(args.allow_list.read_text(encoding="utf-8")))
    stream = io.StringIO()
    json.dump(diff, stream, indent=2, sort_keys=True)
    print(stream.getvalue() if diff else "package surface: matches the allow-list")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
