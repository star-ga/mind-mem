#!/usr/bin/env python3
# Copyright 2026 STARGA, Inc.
"""Fail a test job whose run passed fewer tests than its floor, or failed any.

A skip reads as a pass in a green summary, so a set of tests that stops
running (a service that did not start, a variable that is not set) would turn
a job green while it tests nothing. The floor makes that a failure.

    python3 scripts/require_passed_floor.py results.xml 880

Reads the JUnit XML of the same run, with the standard library.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET


def counts(path: str) -> dict[str, int]:
    """Passed, failed, errored and skipped test cases in a JUnit XML report."""
    out = {"passed": 0, "failed": 0, "errored": 0, "skipped": 0}
    for case in ET.parse(path).getroot().iter("testcase"):
        kinds = {child.tag for child in case}
        if "failure" in kinds:
            out["failed"] += 1
        elif "error" in kinds:
            out["errored"] += 1
        elif "skipped" in kinds:
            out["skipped"] += 1
        else:
            out["passed"] += 1
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2 or not argv[1].isdigit():
        print("usage: require_passed_floor.py RESULTS.xml FLOOR", file=sys.stderr)
        return 2
    found = counts(argv[0])
    floor = int(argv[1])
    print(f"passed {found['passed']}, failed {found['failed']}, errors {found['errored']}, skipped {found['skipped']}; floor {floor}")
    if found["failed"] or found["errored"]:
        print("the run has failures or errors", file=sys.stderr)
        return 1
    if found["passed"] < floor:
        print(f"only {found['passed']} tests passed, below the floor of {floor}: a set of tests stopped running", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
