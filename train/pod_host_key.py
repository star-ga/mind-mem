#!/usr/bin/env python3
"""Pin the SSH host keys of a training pod before the first login.

Usage: ``python3 train/pod_host_key.py IP PORT [--fresh]`` prints the path of the known-hosts file.

Every login and copy then uses that file with ``StrictHostKeyChecking=yes``, so a host with another key, or with a key of
another type, gets nothing. Set ``MM_POD_HOST_KEY`` ("ssh-ed25519 AAAA...", from the web console of the pod) to name the
key in advance. Without it the keys that the pod shows at the first contact are pinned and their fingerprints are printed:
compare them with ``ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`` in the web console.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

KNOWN_HOSTS = Path(os.environ.get("MM_POD_KNOWN_HOSTS", str(Path.home() / ".config" / "mind-mem" / "pod_known_hosts")))
SCAN_ATTEMPTS = 6
SCAN_PAUSE_SECONDS = 10


def ssh_options() -> list[str]:
    """The options that make ``ssh`` and ``scp`` accept a pinned host only."""
    return ["-o", "StrictHostKeyChecking=yes", "-o", f'UserKnownHostsFile="{KNOWN_HOSTS}"', "-o", "GlobalKnownHostsFile=/dev/null"]


def _fingerprint(key: str) -> str:
    digest = hashlib.sha256(base64.b64decode(key, validate=True)).digest()
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def _scan(ip: str, port: int, name: str) -> list[str]:
    """The host keys that *ip* shows, as known-hosts lines. A pod that just started gets some time."""
    for attempt in range(SCAN_ATTEMPTS):
        if attempt:
            time.sleep(SCAN_PAUSE_SECONDS)
        shown = subprocess.run(
            ["ssh-keyscan", "-T", "10", "-p", str(port), ip], capture_output=True, text=True, encoding="utf-8", timeout=60, check=False
        ).stdout
        if lines := [line for line in shown.splitlines() if len(line.split()) == 3 and line.split()[0] == name]:
            return lines
    raise RuntimeError(f"{name} shows no SSH host key; nothing was sent to it")


def pin_host(ip: str, port: int, *, fresh: bool = False) -> None:
    """Write the host keys of *ip* to :data:`KNOWN_HOSTS`. A pinned host stays as it is, except with *fresh* (a new pod)."""
    name = ip if port == 22 else f"[{ip}]:{port}"
    lines = KNOWN_HOSTS.read_text(encoding="utf-8").splitlines() if KNOWN_HOSTS.is_file() else []
    named = os.environ.get("MM_POD_HOST_KEY", "").split()[:2]
    if named and len(named) != 2:
        raise RuntimeError('MM_POD_HOST_KEY has the form "ssh-ed25519 AAAA..."')
    keys = [] if fresh or named else [line for line in lines if line.split()[:1] == [name]]
    keys = keys or ([" ".join([name, *named])] if named else _scan(ip, port, name))
    said = [f"host key of {name}: {line.split()[1]} {_fingerprint(line.split()[2])}" for line in keys]
    KNOWN_HOSTS.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, part = tempfile.mkstemp(prefix=f".{KNOWN_HOSTS.name}.", suffix=".tmp", dir=KNOWN_HOSTS.parent)  # a new file, never a link
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join([*(line for line in lines if line.split()[:1] != [name]), *keys]) + "\n")
        os.replace(part, KNOWN_HOSTS)
    finally:
        if os.path.exists(part):
            os.unlink(part)
    print("\n".join(said), file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pin the SSH host keys of a training pod.")
    parser.add_argument("ip")
    parser.add_argument("port", type=int)
    parser.add_argument("--fresh", action="store_true", help="a new pod: forget the keys that an earlier one had at this address")
    args = parser.parse_args()
    try:
        pin_host(args.ip, args.port, fresh=args.fresh)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"pod host key: {exc}")
    print(KNOWN_HOSTS)


if __name__ == "__main__":
    main()
