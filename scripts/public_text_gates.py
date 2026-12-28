# Copyright 2026 STARGA, Inc.
"""Public-text gates G-1 to G-8 and G-12 over every tracked text file.

This repository is PUBLIC. ``python3 scripts/public_text_gates.py --check``
exits 1 when a tracked text file carries a fault class that was corrected by
hand before (rules in ``public_text_rules.py``), and also checks:

* **G-1, status form.** Each ROADMAP.md entry dated 2026-11-28 or later holds
  a ``Status:`` and every ``Status:`` has the house form or a measured state.
* **G-2, private names.** A list of private names is read from the file named
  by ``MM_PUBLIC_TEXT_DENY_FILE`` (one name per line, never tracked). A name
  matches with any separator between its parts (none, hyphen, underscore, dot,
  space, slash), in any letter case, also inside a dated path. Two forms are
  exempt: the format tag ``NAME/<integer>`` and a path that ``git ls-files``
  holds. ``--require-deny-list`` makes a missing list an error (CI of the
  home repository sets it).
* **G-3, dangling reference.** In ROADMAP.md, a path in backticks whose first
  directory is a directory of this repository, but which no tracked file holds.
* **G-8, file names.** A tracked file name that holds an assistant or tool name.
* **G-12, tracked data.** A tracked ``.db``, ``.sqlite``, ``.so``, ``.log`` file
  or a run ledger.
* **G-13, compiled code.** A tracked file that is a library, an object file, a
  program, byte code or an archive, by its name or by its first bytes. No pin can
  allow one.

``ALLOW`` pins a rule on a path pattern with a maximum hit count and a reason.
A pin whose hits drop to 0 is stale and fails: pins only go down.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # shortcut: sibling import, tests load this file by path
from native_code import HEAD, is_native  # noqa: E402
from public_text_allow import ALLOW, ALLOW_NAMES, ALLOW_TRACKED  # noqa: E402
from public_text_rules import ASSISTANT_NAME, scan_lines  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SCANNED_SUFFIXES = frozenset(
    {".py", ".md", ".txt", ".toml", ".yml", ".yaml", ".rst", ".sh", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mind", ".cfg", ".json"}
)
SCANNED_NAMES = frozenset({".gitignore", ".gitattributes", ".cursorrules", ".gitleaks.toml"})
#: Generated index and third-party fixtures (importer fixtures, specs). Benchmark code and documents, web and assets are scanned.
SKIPPED_PREFIXES = ("tests/fixtures/", "sdk/spec/", "ANATOMY.md")
#: Generated data: a dependency lock file and the answers of a benchmark run (model output, not our text).
SKIPPED_DATA = (("", "package-lock.json"), ("benchmarks/", ".json"))
MAX_BYTES = 2_000_000

STATUS_OK = re.compile(r"Status:\s*(?:Proposed; implementation and validation pending\.|Implemented|Landed|Shipped|Built)")
_ENTRY = re.compile(r"^## .*\((?P<date>20\d\d-\d\d-\d\d)\b")
_STATUS_ANY = re.compile(r"Status:")
STATUS_FROM = "2026-11-28"
_BACKTICK_PATH = re.compile(r"`((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:py|md|mind|sh|toml|yml|yaml))`")
NATIVE = "tracked-native-code"
TRACKED_DATA = re.compile(r"\.(?:db|sqlite|sqlite3|so|log)$|(?:^|/)\.?run-ledger[^/]*$")

Finding = tuple[str, int, str, str, str]  # path, line, rule, what, text


def tracked_files(root: Path = REPO_ROOT) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True, encoding="utf-8").stdout
    return [p for p in out.split("\0") if p]


def is_scanned(path: str) -> bool:
    if path.startswith(SKIPPED_PREFIXES):
        return False
    name = path.rsplit("/", 1)[-1]
    if any(path.startswith(pre) and (name == tail or name.endswith(tail)) for pre, tail in SKIPPED_DATA):
        return False
    return name in SCANNED_NAMES or Path(path).suffix in SCANNED_SUFFIXES


def deny_patterns(names: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    """One pattern per name, any letter case.

    The parts of a name join with any one separator or none between each two parts: ``-``, ``_``,
    ``.``, space or ``/``. A name matches in prose, in an identifier, in a path and in a dated path
    (``zebra-lab/2026-11-30/note``). The only exempt form is the format tag ``NAME/<integer>`` at a word
    end (``zebra-lab/1``). A path that ``git ls-files`` holds is exempt in ``scan_text``.
    """
    out = []
    for name in (n.strip() for n in names):
        parts = [p for p in re.split(r"[-_ ./]+", name) if p]
        if len(name) >= 3 and parts:
            body = r"[-_./ ]?".join(map(re.escape, parts))
            tag = r"(?!/\d+(?![A-Za-z0-9_/-])(?!\.\w))"
            out.append((name, re.compile(rf"(?<![A-Za-z0-9])(?:{body})(?![A-Za-z0-9]){tag}", re.IGNORECASE)))
    return out


_PATH_RUN = re.compile(r"[A-Za-z0-9_.\-/]+")


def _tracked_path_hit(line: str, hit: re.Match[str], files: frozenset[str]) -> bool:
    """True when the match lies inside a path token that ``git ls-files`` holds."""
    for run in _PATH_RUN.finditer(line):
        if run.start() <= hit.start() and hit.end() <= run.end():
            return run.group().removeprefix("./").rstrip(".,;:") in files
    return False


def load_deny_list(path: str | None) -> list[str] | None:
    if not path:
        return None
    try:
        return [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    except OSError:
        return None


def status_findings(path: str, lines: list[str]) -> list[Finding]:
    if path != "ROADMAP.md":
        return []
    rows: list[Finding] = []
    start = 0
    for n, line in enumerate([*lines, "## (end)"]):
        if not line.startswith("## ") or n == start:
            continue
        head = _late_entry(lines, start)
        if head is not None:
            body = "\n".join(lines[start:n])
            if not _STATUS_ANY.search(body):
                rows.append((path, start + 1, "status-missing", "an entry of 2026-11-28 or later without a Status", lines[start]))
            for k in range(start, n):
                for m in _STATUS_ANY.finditer(lines[k]):
                    if not STATUS_OK.match(lines[k][m.start() :]):
                        rows.append((path, k + 1, "status-form", "a Status that is not the house form or a measured state", lines[k]))
        start = n
    return rows


def _late_entry(lines: list[str], start: int) -> str | None:
    m = _ENTRY.match(lines[start]) if start < len(lines) else None
    return m.group("date") if m and m.group("date") >= STATUS_FROM else None


def dangling_findings(path: str, lines: list[str], files: frozenset[str]) -> list[Finding]:
    if path != "ROADMAP.md":
        return []
    tops = {f.split("/", 1)[0] for f in files if "/" in f}
    rows: list[Finding] = []
    for n, line in enumerate(lines, 1):
        for m in _BACKTICK_PATH.finditer(line):
            ref = m.group(1)
            if ref not in files and ref.split("/", 1)[0] in tops:
                rows.append((path, n, "dangling-reference", f"a path that no tracked file holds ({ref})", line))
    return rows


def name_findings(files: list[str]) -> list[Finding]:
    rows: list[Finding] = []
    for p in files:
        if ASSISTANT_NAME.search(p.rsplit("/", 1)[-1]):
            rows.append((p, 0, "file-name-assistant", "a tracked file name that holds an assistant or tool name", p))
        if TRACKED_DATA.search(p):
            rows.append((p, 0, "tracked-data-file", "a tracked data, native or ledger file", p))
    return rows


def native_findings(root: Path, files: list[str]) -> list[Finding]:
    """Each tracked file that is compiled code or an archive; one that can not be read counts too, so the gate fails closed."""
    rows: list[Finding] = []
    for p in files:
        full = root / p
        if not full.is_symlink() and not full.exists():
            continue  # a file that a change removed holds nothing
        try:
            head = b""  # a link holds only a path: its name decides
            if not full.is_symlink():
                with open(full, "rb") as fh:
                    head = fh.read(HEAD)
        except OSError:
            rows.append((p, 0, NATIVE, "a tracked file that can not be read", p))
            continue
        if is_native(p, head):
            rows.append((p, 0, NATIVE, "a tracked file that is compiled code or an archive", p))
    return rows


def scan_text(path: str, text: str, files: frozenset[str], deny: list[tuple[str, re.Pattern[str]]] = ()) -> list[Finding]:
    lines = text.splitlines()
    rows: list[Finding] = [(path, n, rid, what, line) for n, rid, what, line in scan_lines(path, lines)]
    rows += status_findings(path, lines) + dangling_findings(path, lines, files)
    for name, pat in deny:
        for n, line in enumerate(lines, 1):
            hits = [h for h in pat.finditer(line) if not _tracked_path_hit(line, h, files)]
            if hits:
                rows.append((path, n, "private-name", "a name from the private list", line))
    return rows


def _pinned_as(path: str) -> str:
    """The name under which a pin counts ``path``: the changelog and its release files are one history."""
    return "CHANGELOG.md" if path.startswith("changelog/") else path


def apply_allow(rows: list[Finding], list_loaded: bool = True) -> tuple[list[Finding], list[str]]:
    """Return ``(findings left, problems with the pins)``.

    A pin on ``private-name`` can show 0 hits only because the private list is absent (a fork has no
    secret), so it is not stale then."""
    tables = (("text", ALLOW), ("name", ALLOW_NAMES), ("tracked", ALLOW_TRACKED))
    kept, used = list(rows), {}
    for _, table in tables:
        for (glob, rid), (limit, reason) in table.items():
            assert reason.strip(), f"pin {glob} {rid} has no reason"
            if rid == NATIVE:
                raise ValueError(f"pin {glob}: compiled code has no pin")
            hit = [r for r in rows if r[2] == rid and fnmatch.fnmatchcase(_pinned_as(r[0]), glob)]
            used[(glob, rid)] = len(hit)
            if len(hit) <= limit:
                kept = [r for r in kept if r not in hit]
    problems = [
        f"stale pin {glob} {rid}: {n} hit(s) -- remove it"
        for table in (ALLOW, ALLOW_NAMES, ALLOW_TRACKED)
        for (glob, rid) in table
        if (n := used.get((glob, rid), 0)) == 0 and (list_loaded or rid != "private-name")
    ]
    return kept, problems


def run(
    root: Path = REPO_ROOT, deny_file: str | None = None, require_list: bool = False, pins: bool = True
) -> tuple[list[Finding], list[str]]:
    files = tracked_files(root)
    fileset = frozenset(files)
    names = load_deny_list(deny_file)
    problems: list[str] = []
    if names is None and require_list:
        problems.append("the private-name list is missing (set MM_PUBLIC_TEXT_DENY_FILE); the gate fails closed")
    deny = deny_patterns(names or [])
    rows = name_findings(files) + native_findings(root, files)
    for p in files:
        full = root / p
        if not is_scanned(p) or not full.is_file() or full.stat().st_size > MAX_BYTES:
            continue
        try:
            text = full.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rows += scan_text(p, text, fileset, deny)
    kept, pin_problems = apply_allow(rows, names is not None) if pins else (rows, [])
    return kept, problems + pin_problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 on a finding")
    ap.add_argument("--deny-file", default=os.environ.get("MM_PUBLIC_TEXT_DENY_FILE"))
    ap.add_argument("--require-deny-list", action="store_true", default=os.environ.get("MM_PUBLIC_TEXT_REQUIRE_LIST") == "1")
    args = ap.parse_args(argv)
    rows, problems = run(REPO_ROOT, args.deny_file, args.require_deny_list)
    for path, line, rid, what, text in rows:
        print(f"{path}:{line}: [{rid}] {what} -- {text.strip()[:100]}")
    for p in problems:
        print(f"gate: {p}")
    print(f"public-text gates: {len(rows)} finding(s), {len(problems)} problem(s)")
    return 1 if args.check and (rows or problems) else 0


if __name__ == "__main__":
    sys.exit(main())
