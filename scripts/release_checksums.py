#!/usr/bin/env python3
"""Write or verify the SHA-256 checksum file attached to each release.

``--write DIR`` writes ``DIR/SHA256SUMS``: one ``<sha256>  <name>`` line per
regular file in DIR (the checksum file itself excluded), sorted by name, in the
format ``sha256sum -c`` reads. ``--verify DIR`` recomputes every line and exits 1
on a missing file, a changed file, or a file in DIR that the list does not name.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

NAME = "SHA256SUMS"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def listing(directory: Path) -> str:
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.name != NAME)
    if not files:
        raise SystemExit(f"no files to checksum in {directory}")
    return "".join(f"{_sha256(p)}  {p.name}\n" for p in files)


def verify(directory: Path) -> list[str]:
    """Every problem with ``directory/SHA256SUMS``; empty when it holds."""
    recorded: dict[str, str] = {}
    for line in (directory / NAME).read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        recorded[name] = digest
    problems = [f"{name}: missing" for name in recorded if not (directory / name).is_file()]
    problems += [
        f"{name}: checksum differs"
        for name, digest in recorded.items()
        if (directory / name).is_file() and _sha256(directory / name) != digest
    ]
    problems += [f"{p.name}: not listed" for p in sorted(directory.iterdir()) if p.is_file() and p.name != NAME and p.name not in recorded]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path, metavar="DIR")
    mode.add_argument("--verify", type=Path, metavar="DIR")
    args = parser.parse_args(argv)
    if args.write is not None:
        (args.write / NAME).write_text(listing(args.write), encoding="utf-8", newline="\n")
        print(f"wrote {args.write / NAME}")
        return 0
    problems = verify(args.verify)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
