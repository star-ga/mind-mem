"""Helpers for the passphrase rotation tests: a child process that rotates
and stops dead at a chosen point, and a child process that opens each file with
a fresh manager, so no test reads a key that a parent process still holds."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

#: A folder that keeps each derived key for the children of one test module (set by the module, never by the product).
KDF_CACHE_ENV = "MIND_MEM_TEST_KDF_CACHE"
#: Run first in a child when :data:`KDF_CACHE_ENV` is set: a key of a (passphrase, salt) pair is derived one time.
_KDF_KEPT = textwrap.dedent(
    """
    import hashlib as _hashlib, os as _os
    from mind_mem import encryption as _encryption
    _derive = _encryption._pbkdf2
    def _kept(passphrase, salt, iterations=_encryption._KDF_ITERATIONS):
        name = _hashlib.sha256(repr((passphrase, bytes(salt), iterations)).encode("utf-8")).hexdigest()
        path = _os.path.join(_os.environ["MIND_MEM_TEST_KDF_CACHE"], name)
        if _os.path.isfile(path):
            with open(path, "rb") as fh:
                return fh.read()
        key = _derive(passphrase, salt, iterations)
        with open(path + f".{_os.getpid()}", "wb") as fh:
            fh.write(key)
        _os.replace(path + f".{_os.getpid()}", path)
        return key
    _encryption._pbkdf2 = _kept
    """
)

NEW_PASSPHRASE = "a-new-passphrase-after-rotation"
THIRD_PASSPHRASE = "a-third-passphrase-never-used"

_ROTATE = textwrap.dedent(
    """
    import builtins, json, os, sys, time
    from mind_mem import encryption
    ws, old, new, point, after = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    paths = json.loads(sys.argv[6])
    real_replace = os.replace
    swaps = [0]
    kind, _, suffix = point.partition(":")

    def replace(src, dst):
        if kind == "raise" and str(src).endswith(".rotate.tmp"):
            swaps[0] += 1
            if swaps[0] == after:
                raise OSError("injected failure at a swap")
        real_replace(src, dst)
        if kind == "swap" and str(src).endswith(".rotate.tmp"):
            swaps[0] += 1
            if swaps[0] == after:
                os._exit(17)

    def hooked(real):
        def write(path, data):
            if kind == "key-before" and str(path).endswith(suffix):
                os._exit(17)
            real(path, data)
            if kind == "key-after" and str(path).endswith(suffix):
                os._exit(17)
            if kind == "key-pause" and str(path).endswith(suffix):  # holds the rotation open for *after* seconds
                open(os.environ["ROTATE_READY"], "w").close()
                time.sleep(after)
        return write

    os.replace = replace
    if kind in ("fsync", "fsync-interrupt"):  # the fsync call numbered *after* fails, as a full disk or a Ctrl-C does
        real_fsync, calls = os.fsync, [0]

        def fsync(fd):
            calls[0] += 1
            if calls[0] == after:
                if kind == "fsync-interrupt":
                    raise KeyboardInterrupt
                raise OSError(28, "No space left on device (injected)")
            real_fsync(fd)

        os.fsync = fsync
    if kind == "deny-staging":  # the staging file numbered *after* cannot be created
        real_open, made = builtins.open, [0]

        def deny(file, *args, **kwargs):
            if str(file).endswith(".rotate.tmp"):
                made[0] += 1
                if made[0] == after:
                    raise PermissionError(13, "Permission denied (injected)", str(file))
            return real_open(file, *args, **kwargs)

        builtins.open = deny
        real_os_open = os.open

        def deny_os(file, *args, **kwargs):  # the staging file is made with os.open (exclusive, no link followed)
            if str(file).endswith(".rotate.tmp"):
                made[0] += 1
                if made[0] == after:
                    raise PermissionError(13, "Permission denied (injected)", str(file))
            return real_os_open(file, *args, **kwargs)

        os.open = deny_os
    encryption._write_key_material = hooked(encryption._write_key_material)
    try:
        from mind_mem import key_rotation
        key_rotation._write_key_material = hooked(key_rotation._write_key_material)
    except ImportError:
        pass
    try:
        count = encryption.EncryptionManager(ws, old).rotate_key(new, paths)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}))
        sys.exit(3)
    print(json.dumps({"count": count}))
    """
)

_OPEN = textwrap.dedent(
    """
    import json, sys
    from mind_mem.encryption import EncryptionManager
    ws, passphrase = sys.argv[1], sys.argv[2]
    em = EncryptionManager(ws, passphrase)
    out = {}
    for path in json.loads(sys.argv[3]):
        with open(path, "rb") as fh:
            data = fh.read()
        try:
            out[path] = em.decrypt(data).decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            out[path] = None
    print(json.dumps(out))
    """
)


_RECORD = textwrap.dedent(
    """
    import base64, json, sys
    from mind_mem.encryption import EncryptionManager
    ws, passphrase, path = sys.argv[1], sys.argv[2], sys.argv[3]
    em = EncryptionManager(ws, passphrase)
    out = []
    with open(path, "rb") as fh:
        for raw in fh.read().splitlines():
            try:
                sealed = base64.b64decode(json.loads(raw)["rows"], validate=True)
                out.append(em.decrypt(sealed).decode("utf-8"))
            except Exception:  # noqa: BLE001
                out.append(None)
    print(json.dumps(out))
    """
)

#: Each point where a rotation may stop: (name, point, after).
KILL_POINTS = (
    ("after the staging", "key-before:salt.previous", 0),
    ("after the pending salt", "key-after:salt.next", 0),
    ("after the first swap", "swap", 1),
    ("after the record swap", "swap", 2),
    ("after the last swap", "swap", 3),
    ("after the salt", "key-after:" + os.sep + "salt", 0),
)


def _kept_keys(code: str) -> str:
    return _KDF_KEPT + code if os.environ.get(KDF_CACHE_ENV) else code


def _child(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    code = _kept_keys(code)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"), env.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, "-c", code, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120
    )


def rotate(ws: Path, old: str, new: str, paths: list[str], point: str = "none", after: int = 0) -> subprocess.CompletedProcess[str]:
    """Rotate in a child; with point "swap" it stops dead after that many phase-3 swaps, with "raise" the swap numbered *after* raises,
    with "fsync" the fsync call numbered *after* raises."""
    return _child(_ROTATE, str(ws), old, new, point, str(after), json.dumps(paths))


def rotate_in_background(ws: Path, old: str, new: str, paths: list[str], point: str, after: int, ready: Path) -> subprocess.Popen[str]:
    """Rotate in a child that runs on while the caller acts; with point "key-pause:<name>" it writes *ready* once it has
    written that key file and holds the rotation open for *after* seconds."""
    env = dict(os.environ, ROTATE_READY=str(ready))
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"), env.get("PYTHONPATH", "")])
    args = [sys.executable, "-c", _kept_keys(_ROTATE), str(ws), old, new, point, str(after), json.dumps(paths)]
    return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env)


def open_all(ws: Path, passphrase: str, paths: list[str]) -> dict[str, str | None]:
    """Each file's text as a fresh manager opens it, or None where it does not open."""
    proc = _child(_OPEN, str(ws), passphrase, json.dumps(paths))
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def open_record(ws: Path, passphrase: str, rel: str) -> list[str | None]:
    """The opened rows of each line of the record *rel*, or None where a line does not open."""
    proc = _child(_RECORD, str(ws), passphrase, str(ws / rel))
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def files_holding(ws: Path, needles: tuple[bytes, ...]) -> list[str]:
    """Each file under *ws*, temporary files included, whose bytes hold any of *needles*."""
    found = []
    for path in sorted(ws.rglob("*")):
        if path.is_file() and any(n in path.read_bytes().lower() for n in needles):
            found.append(path.relative_to(ws).as_posix())
    return found


def leftovers(ws: Path) -> list[str]:
    """Temporary and pending key files a finished rotation must not leave."""
    keys = [p.name for p in (ws / ".mind-mem-keys").iterdir() if p.name in ("salt.next", "salt.previous")]
    return keys + [p.relative_to(ws).as_posix() for p in ws.rglob("*.rotate.tmp")]


def data_tree(ws: Path) -> dict[str, bytes]:
    """Each file under *ws* with its bytes, less lock files: a lock file names a process and holds no data,
    and a rotation that stopped dead leaves its lock file for the next lock holder to clear."""
    return {p.relative_to(ws).as_posix(): p.read_bytes() for p in sorted(ws.rglob("*")) if p.is_file() and p.suffix != ".lock"}
