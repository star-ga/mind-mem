#!/usr/bin/env python3
"""Leave in the folder of an upload only the files that the index does not have yet.

An upload can stop between two files: the wheel is on the index and the sdist
is not. The index never takes another file under a name that it has, so a
second run of the publish job stopped at the first file and the release stayed
half done. This step runs before the upload action and asks the index which files
of the version it holds:

* A file with the digest of ours is there already. It is moved to ``--done``.
* A file that the index does not have stays, and the action uploads it.
* A file with another digest, a yanked one, or one that this release did not
  build means that the version number is spent. That is an error, and nothing
  is uploaded. So is every answer that cannot be read.

The action keeps ``skip-existing: false``: a file that it finds on the index
after this step is an error too.

Usage:
    python scripts/pending_uploads.py --version 5.2.0 --dist dist --done dist-on-index
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # shortcut: sibling import, tests load this file by path
from check_index_absence import DEFAULT_API, DEFAULT_PROJECT, DEFAULT_TIMEOUT, GateError, canonical, fetch_payload  # noqa: E402


def files_on_index(payload: Any, version: str) -> dict[str, tuple[str, bool]]:
    """``{file name: (sha256, yanked)}`` of *version* in the project JSON of the index; empty when it never had the version."""
    releases = payload.get("releases") if isinstance(payload, dict) else None
    if not isinstance(releases, dict) or not releases:
        raise GateError("the index payload has no 'releases' mapping")
    spellings = [key for key in releases if canonical(key) == canonical(version)]
    held: dict[str, tuple[str, bool]] = {}
    for key in spellings:
        if not isinstance(releases[key], list) or not releases[key]:
            raise GateError(f"the index has version {key} without files: the number is spent")
        for entry in releases[key]:
            try:
                name, digest, yanked = entry["filename"], entry["digests"]["sha256"], entry["yanked"]
            except (KeyError, TypeError) as exc:
                raise GateError(f"an entry of version {key} has no filename, sha256 or yanked field") from exc
            held[name] = (digest, bool(yanked))
    return held


def already_there(local: dict[str, str], held: dict[str, tuple[str, bool]]) -> list[str]:
    """The names of *local* (``{file name: sha256}``) that the index holds with the same bytes. Raises when the version is spent."""
    problems = [f"{name} is on the index and this release did not build it" for name in sorted(held.keys() - local.keys())]
    for name in sorted(held.keys() & local.keys()):
        digest, yanked = held[name]
        if yanked:
            problems.append(f"{name} is yanked")
        elif digest != local[name]:
            problems.append(f"{name} is on the index with other bytes (sha256 {digest}, ours {local[name]})")
    if problems:
        raise GateError("; ".join(problems))
    return sorted(held)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="version being released, e.g. 5.2.0")
    parser.add_argument("--dist", type=Path, required=True, help="folder that the upload action reads")
    parser.add_argument("--done", type=Path, required=True, help="folder that takes the files that the index has")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help=f"index project name (default: {DEFAULT_PROJECT})")
    parser.add_argument("--api", default=DEFAULT_API, help="JSON API template containing {project}")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="network timeout in seconds")
    args = parser.parse_args(argv)

    try:
        local = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.dist.iterdir() if path.is_file()}
        if not local:
            raise GateError(f"{args.dist} holds no file")
        done = already_there(local, files_on_index(fetch_payload(args.project, args.api, args.timeout), args.version))
        args.done.mkdir(parents=True, exist_ok=True)
        for name in done:
            os.replace(args.dist / name, args.done / name)
    except (GateError, OSError) as exc:
        print(f"FAIL: {args.project} {args.version} is not uploaded: {exc}")
        return 1

    missing = sorted(local.keys() - set(done))
    for name in done:
        print(f"on the index with the same sha256, not sent again: {name}")
    print(f"to upload: {', '.join(missing) or 'nothing, the index has every file'}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"missing={len(missing)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
