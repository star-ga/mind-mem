#!/usr/bin/env python3
"""Package surface gate: the shipped wheel and sdist may not grow unseen.

Reads a built wheel and sdist and extracts what the package declares or does at
install time and at run time:

* ``wheel_files``: every wheel member outside ``mind_mem/`` and the dist-info
  folder, by path and digest (a top-level module or package, a native library,
  a ``.pth`` file, a ``.data`` member). An unlisted one is red;

* ``entry_points``: every console script and entry point;
* ``mcp_tools``: every MCP tool name any shipped module registers (``<x>.tool(<fn>)``,
  ``<x>.add_tool``, ``@<x>.tool`` and ``@<x>.tool(...)``, also through a bound name).
  With ``--runtime`` the gate also imports every module of the built wheel and adds
  the tools of every server object, however the registration is spelled;
* ``dependencies``: every runtime requirement, by name and extra;
* ``install_hooks``: the sdist's ``setup.py`` digest, its build system, any
  other top-level Python file in the sdist, ``.pth`` files and data scripts in
  the wheel;
* ``network_hosts``: every host in a URL string literal in shipped code;
* ``subprocess_targets``: every program that shipped code starts, or the call
  site when the program is not a literal;
* ``dynamic_exec``: every ``eval``/``exec``/``compile`` call site whose code is not a literal;
* ``shell_lines``: the exact text of every shell line shipped code starts; a
  computed line (``shell@<site>``) is red whatever the list holds;
* ``star_imports``: every star import from a module of the scan's table, red
  whatever the list holds;
* ``encoded_blobs``: every base64 or hex literal of ``BLOB_LIMIT`` characters or
  more, and every bytes literal of that size;
* ``vendored``: the SHA-256 of every non-Python file shipped in the package.

Every Python file of the wheel is scanned, ``mcp_server.py`` included. The
result must equal the allow-list in ``security/package-surface.json``. A
change that grows (or shrinks) the surface fails until the same change updates
the allow-list. Text files are hashed with line endings normalised, so the
result is the same on every host and checkout.

Usage::

    python3 scripts/package_surface.py --check              # build, compare, exit 1 on any difference
    python3 scripts/package_surface.py --check --dist dist  # compare already-built files
    python3 scripts/package_surface.py --write              # rewrite the allow-list
    python3 scripts/package_surface.py --check --runtime        # also the run-time leg on the built wheel

The run-time leg (``--runtime``, :mod:`package_surface_runtime`) unpacks the
wheel and, under the interpreter audit hook, imports every shipped module, calls
each console entry point with ``--help`` and lists the tools of every server
object. Every program start it records must be declared, every module must
import or be a ``not_imported`` row, and the tools must equal ``mcp_tools``.
``runtime_starts`` and ``not_imported`` are reviewed entries: ``--write`` keeps
them as they are and never writes them from a run.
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
import secrets
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_surface_runtime as runtime  # noqa: E402
from package_surface_scan import Scan  # noqa: E402
from package_surface_tools import mcp_tools  # noqa: E402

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


def _wheel_path(name: str) -> str:
    """A member path with the version out of the ``.data`` folder name, so a release keeps its list."""
    return re.sub(r"^mind_mem-[^/]+\.data/", "mind_mem.data/", name)


def surface(wheel: Path, sdist: Path) -> dict[str, Any]:
    wm, sm = wheel_members(wheel), sdist_members(sdist)
    dist_info = next(n.split("/")[0] for n in wm if n.split("/")[0].endswith(".dist-info"))
    entry_points = surface_entry_points_all(wheel)
    outside = {n: d for n, d in wm.items() if not n.startswith(("mind_mem/", f"{dist_info}/"))}
    code = {n: d for n, d in wm.items() if n.endswith(".py") and not n.startswith(f"{dist_info}/")}
    hosts, targets, dynamic, blobs, shells, stars = set(), set(), set(), set(), set(), set()
    for path, data in sorted(code.items()):
        scan = Scan(_wheel_path(path)[:-3].replace("/", "."))
        scan.visit(ast.parse(data.decode("utf-8"), filename=path))
        hosts |= scan.hosts
        targets |= scan.targets
        dynamic |= scan.dynamic
        blobs |= scan.blobs
        shells |= scan.shells
        stars |= scan.stars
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
        "shell_lines": sorted(shells),
        "star_imports": sorted(stars),
        "vendored": vendored,
        "wheel_files": {_wheel_path(n): _digest(d) for n, d in sorted(outside.items())},
    }


#: Allow-list keys of the run-time leg: never found by the scan, never written by ``--write``.
RUNTIME_KEYS = ("runtime_starts", "not_imported")


def smoke_run(wheel: Path, python: str = sys.executable) -> dict[str, Any]:
    """Run the built wheel under the audit hook: import every module, call every entry point with ``--help``.

    The wheel is unpacked and put first on the import path of *python* (after
    the audit start-up folder), which must have the server's dependencies
    installed. Returns the smoke result of :func:`package_surface_runtime.smoke`
    with the audit records and the entry points whose ``--help`` failed.
    """
    with tempfile.TemporaryDirectory(prefix="package-surface-wheel-") as tmp:
        root, work = Path(tmp, "wheel"), Path(tmp, "work")
        work.mkdir()
        with zipfile.ZipFile(wheel) as zf:
            zf.extractall(root)
        log = str(Path(tmp, "audit.jsonl"))
        drop = {"PYTHONPATH", "MIND_MEM_WORKSPACE", runtime.TESTS_ENV, runtime.PACKAGE_ENV, runtime.CONTROL_ENV}
        env = {k: v for k, v in os.environ.items() if k not in drop}
        env.update({"PYTHONPATH": os.pathsep.join([runtime.STARTUP_DIR, str(root)]), runtime.LOG_ENV: log, "HOME": str(work)})
        run = {"cwd": work, "env": env, "capture_output": True, "text": True, "encoding": "utf-8", "timeout": 900}
        token = secrets.token_hex(8)
        runtime.run_control(env, token, python)  # one known start, recorded only by a child whose start-up installed the hook
        out = subprocess.run([python, "-c", runtime.SMOKE, runtime.__file__, str(root)], check=False, **run)  # type: ignore[call-overload]
        if out.returncode != 0:
            tail = (out.stderr or out.stdout).strip().splitlines()[-1:]
            result: dict[str, Any] = {"failed": {}, "tools": [], "error": f"the smoke run exited {out.returncode}: {tail}"}
        else:
            result = dict(json.loads(out.stdout.strip().splitlines()[-1]))
        failures = []
        for spec in surface_entry_points(wheel):
            name, target = (part.strip() for part in spec.split("=", 1))
            module, _, attr = target.split(" ")[0].partition(":")
            done = subprocess.run([python, "-c", runtime.HELP, module, attr, name], check=False, **{**run, "timeout": 120})  # type: ignore[call-overload]
            if done.returncode != 0:
                failures.append(f"{name}: exit {done.returncode}: {(done.stderr or done.stdout).strip().splitlines()[-1:]}")
        records = runtime.read_log(log)
        result.update(records=records, help_failures=failures, control=token, control_seen=runtime.control_seen(records, token))
    return result


def surface_entry_points(wheel: Path) -> list[str]:
    """The console scripts of the wheel, as ``name = module:attr``."""
    found = [spec.split(":", 1)[1].strip() for spec in surface_entry_points_all(wheel) if spec.startswith("console_scripts:")]
    return sorted(found)


def surface_entry_points_all(wheel: Path) -> list[str]:
    wm = wheel_members(wheel)
    dist_info = next(n.split("/")[0] for n in wm if n.split("/")[0].endswith(".dist-info"))
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # type: ignore[assignment,method-assign]
    parser.read_string(wm.get(f"{dist_info}/entry_points.txt", b"").decode("utf-8"))
    return sorted(f"{g}:{k} = {v}" for g in parser.sections() for k, v in parser.items(g))


def runtime_tools(wheel: Path, python: str = sys.executable) -> list[str]:
    """Every MCP tool that every server object holds once every module of the wheel is imported."""
    return list(smoke_run(wheel, python)["tools"])


def runtime_diff(result: dict[str, Any], allowed: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What the run-time leg saw that the allow-list does not declare, by class."""
    out: dict[str, dict[str, Any]] = {}
    if result.get("error"):
        out["smoke"] = {"error": result["error"]}
    if not result.get("control_seen"):
        out["control"] = {"missing": "no record of the control start: a child's start-up did not install the audit hook"}
    tools, declared = set(result["tools"]), set(allowed.get("mcp_tools", []))
    if tools != declared:  # names and count: a declared name no import registers is listed too
        out["runtime_mcp_tools"] = {"added": sorted(tools - declared), "removed": sorted(declared - tools)}
    starts = runtime.unmatched(result["records"], allowed, control=result.get("control"))
    if starts:
        out["runtime_starts"] = {"undeclared": starts}
    failed = set(result["failed"])
    listed = {entry.split(":", 1)[0] for entry in allowed.get("not_imported", [])}
    if failed != listed:
        out["not_imported"] = {"added": sorted(f"{m}: {result['failed'][m]}" for m in failed - listed), "removed": sorted(listed - failed)}
    if result["help_failures"]:
        out["entry_points_help"] = {"failed": result["help_failures"]}
    return out


def compare(found: dict[str, Any], allowed: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per check class, what the build has that the allow-list lacks, and the reverse."""
    out: dict[str, dict[str, Any]] = {}
    forced = {
        "computed_shell_lines": [x for x in found.get("shell_lines", []) if x.startswith("shell@")],
        "star_import_sites": list(found.get("star_imports", [])),
    }
    out.update({key: {"found": sorted(value)} for key, value in forced.items() if value})  # red whatever the list holds
    for key in sorted((set(found) | set(allowed)) - set(RUNTIME_KEYS)):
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
    parser.add_argument(
        "--runtime",
        "--runtime-tools",
        dest="runtime",
        action="store_true",
        help="also run the built wheel under the audit hook: every module, every entry point, every server's tools",
    )
    args = parser.parse_args(argv)
    allowed = json.loads(args.allow_list.read_text(encoding="utf-8")) if args.allow_list.is_file() else {}
    with tempfile.TemporaryDirectory(prefix="package-surface-") as tmp:
        wheel, sdist = _artifacts(args.dist, Path(tmp))
        found = surface(wheel, sdist)
        result = smoke_run(wheel) if args.runtime else None
    if result is not None:
        found["mcp_tools"] = sorted(set(found["mcp_tools"]) | set(result["tools"]))
    if args.write:  # the run-time keys are reviewed entries, never written from one run
        kept = {key: allowed[key] for key in RUNTIME_KEYS if key in allowed}
        args.allow_list.write_text(json.dumps({**found, **kept}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.allow_list}")
        return 0
    diff = compare(found, allowed)
    if result is not None:
        diff.update(runtime_diff(result, allowed))
    stream = io.StringIO()
    json.dump(diff, stream, indent=2, sort_keys=True)
    print(stream.getvalue() if diff else "package surface: matches the allow-list")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
