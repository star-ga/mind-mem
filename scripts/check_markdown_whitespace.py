#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Fail on a Markdown line that ends in white space, apart from a line break of exactly two spaces.

Usage: ``check_markdown_whitespace.py <folder or file> ...``. Every ``.md``
file under each folder is read. A line that ends in exactly two spaces after
a character that is not white space is a Markdown hard line break and is
allowed; any other trailing space or tab is named as ``path:line`` and the
exit code is 1.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from pathlib import Path

TRAILING = re.compile(r"[ \t]+$")
LINE_BREAK = re.compile(r"\S {2}$")


def faults(lines: Iterable[str]) -> list[int]:
    """The numbers, from 1, of the lines that end in white space other than a two-space line break."""
    found = []
    for number, line in enumerate(lines, 1):
        text = line.rstrip("\r\n")
        if TRAILING.search(text) and not LINE_BREAK.search(text):
            found.append(number)
    return found


def files(paths: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        path = Path(raw)
        out.extend(sorted(path.rglob("*.md")) if path.is_dir() else [path])
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: check_markdown_whitespace.py <folder or file> ...", file=sys.stderr)
        return 2
    bad = [f"{path}:{n}" for path in files(argv) for n in faults(path.read_text(encoding="utf-8").splitlines(True))]
    for where in bad:
        print(f"::error::{where}: trailing white space (only a two-space line break is allowed)")
    print(f"{len(bad)} line(s) with trailing white space")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
