# Copyright 2026 STARGA, Inc.
"""Static pin: every shell or text file that starts a Python child uses ``-P`` and the PYTHONPATH rule.

The Python side is pinned by ``tests/test_module_spawn_pin.py``. Shell files
start children too: the ``validate.sh`` shim that ``init_workspace`` copies
into each workspace, the session hooks (they run in each project folder), the
``mm`` fallback of the installers, ``bin/mm-run``, the Docker images, and the
crontab lines that ``cron_runner --install-cron`` prints. ``python -m``,
``python -c`` and a script on stdin put the working directory first on
``sys.path``, so each such call needs ``-P`` right before ``-m``, ``-c`` or
``-``. A joined or combined flag (``-mmind_mem.x``, ``-Bc``, ``-Em``) needs a
``-P`` among the flags before it, and a backslash line continuation is joined
before the scan. The interpreter is a Python name, or any ``$var`` where a
command starts (also after ``env``, ``nice -n 5`` or ``timeout 9``), and the
scan steps over the values of ``-X``, ``-W`` and ``-Q``. A ``-c`` whose code is
a variable, or calls ``__import__``, is a finding.
A ``-c`` whose code imports nothing but ``sys`` is exempt: ``sys`` is
built in and loaded before the code runs, and a version probe must also run
on an interpreter that is too old to know ``-P``.

An empty ``PYTHONPATH`` entry is the working directory too (``-P`` keeps it),
and ``.`` or any other relative entry is read from it, so each bash file that
starts a child keeps only the absolute entries first, with
:data:`PYTHONPATH_RULE` (the rule of ``mind_mem.module_spawn.child_env``).
"""

from __future__ import annotations

import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

import pytest
from _platform_compat import minimal_child_env

ROOT = pathlib.Path(__file__).resolve().parent.parent
#: Every shipped or installed file that can start a Python child; a new file under these globs is scanned at once.
GLOBS = (
    "src/mind_mem/**/*.sh",
    "src/mind_mem/validate.sh.pre-forwarder",
    "hooks/*",
    "bin/*",
    "*.sh",
    "Dockerfile",
    "deploy/**/Dockerfile*",
)
PYTHONPATH_RULE = (
    r"""PYTHONPATH="$(printf '%s' "${PYTHONPATH:-}" | awk 'BEGIN { RS = ":" } /^\// { printf "%s%s", s, $0; s = ":" }')";"""
    " export PYTHONPATH"
)
#: Files with a child but no PYTHONPATH rule line -> reason.
NO_RULE = {
    "Dockerfile": "the image runs no shell that inherits a PYTHONPATH",
    "deploy/docker/Dockerfile": "the image runs no shell that inherits a PYTHONPATH",
}

_MODULES = re.compile(r"['\"]?(?:mind_mem\b|pip\b|venv\b|pytest\b|mypy\b|ensurepip\b)")
#: One flag of the interpreter before its run flag: a short-flag cluster, or ``-X``, ``-W`` or ``-Q`` with its value.
_PY_FLAGS = r"""(?:\s+(?:-[XWQ]\s*[^\s-]\S*|-[bBdEhiIOPqsSuvVx]+))"""
#: The interpreter: a Python name anywhere, or any ``$var`` where a command starts (also after a launcher:
#: ``env``, ``nice -n 5``, ``timeout 9``), so that ``find "$dir" -mmin 5`` is no interpreter call.
_INTERPRETER = (
    r"""(?:(?:^|[\s"'=(;|&`])(?:\S*/)?python[0-9.]*(?:\.exe)?"""
    r"""|(?:^|[;&|(`{=!]|\b(?:if|then|do|else|while|until|exec|env|nohup|command|sudo|time)|\bnice(?:\s+-n)?(?:\s+-?\d+)?"""
    r"""|\btimeout\s+\S+)\s*["']?\$\{?\w+\}?)["')]?"""
)
#: An interpreter, its flags, then ``-`` (a script on stdin).
_PYTHON = re.compile(_INTERPRETER + r"""(""" + _PY_FLAGS + r"""*)\s+-(?=\s|$)""")
_CALL = re.compile(r"""(?P<prev>\S+)\s+-(?P<flag>[mc])\s+(?P<arg>\S+)""")
_IMPORT = re.compile(r"(?:^|;|\n)\s*(?:import\s+([\w., ]+)|from\s+([\w.]+)\s+import)")
#: An interpreter, its other flags, then a JOINED run flag: ``-Bc``, ``-Em``, ``-mmind_mem.x``, ``-cimport x``.
_JOINED = re.compile(_INTERPRETER + r"""(?P<flags>""" + _PY_FLAGS + r"""*?)\s+(?P<run>-(?P<lead>[bBdEhiIOPqsSuvVx]*)[cm]\S*)""")
_CONTINUATION = re.compile(r"\\\r?\n")


def _is_interpreter(token: str) -> bool:
    token = token.strip("\"'")
    return bool(re.fullmatch(r"(?:\S*/)?python[0-9.]*(?:\.exe)?|\$\{?\w+\}?", token))


def _code_after(text: str, start: int) -> str:
    """The quoted ``-c`` code that starts at *start* (the opening quote), up to its closing quote."""
    quote = text[start]
    end = text.find(quote, start + 1)
    return text[start + 1 : end if end >= 0 else len(text)]


def _imports(code: str) -> set[str]:
    mods: set[str] = set()
    for plain, source in _IMPORT.findall(code):
        mods.update(m.strip().split()[0].split(".")[0] for m in plain.split(",") if m.strip()) if plain else mods.add(source.split(".")[0])
    return mods | ({"__import__"} if "__import__" in code else set())


def strays(text: str) -> list[str]:
    """Each call of *text* that starts a Python child without ``-P`` right before ``-m``, ``-c`` or ``-``.

    A backslash line continuation is joined first: the call is one command line for the shell.
    """
    text = _CONTINUATION.sub(" ", text)
    found = []
    offset = 0
    for line in text.split("\n"):
        if not line.lstrip().startswith("#"):
            for m in _CALL.finditer(line):
                prev, flag, arg = m.group("prev"), m.group("flag"), m.group("arg")
                if prev == "-P":
                    continue
                if flag == "m" and (_MODULES.match(arg) or _is_interpreter(prev)):
                    found.append(line.strip())
                elif flag == "c" and arg[:1] in "'\"" and _imports(_code_after(text, offset + m.start("arg"))) - {"sys"}:
                    found.append(line.strip())
                elif flag == "c" and _is_interpreter(prev) and arg.lstrip("\"'").startswith("$"):
                    found.append(line.strip())  # code in a variable: what it imports is not known here
            for m in _PYTHON.finditer(line):
                if not any(re.fullmatch(r"-[A-Za-z]*P[A-Za-z]*", f) for f in m.group(1).split()):
                    found.append(line.strip())
            for m in _JOINED.finditer(line):
                run, lead = m.group("run"), m.group("lead")
                if run in ("-m", "-c"):
                    continue  # the plain flag: the rule above
                if "P" not in lead and not any(re.fullmatch(r"-[A-Za-z]*P[A-Za-z]*", f) for f in m.group("flags").split()):
                    found.append(line.strip())
        offset += len(line) + 1
    return found


def _files() -> list[pathlib.Path]:
    seen = {p for pattern in GLOBS for p in ROOT.glob(pattern) if p.is_file()}
    return sorted(seen)


def _starts_python(text: str) -> bool:
    return bool(re.search(r"(?:^|\s|[\"'(])(?:\S*/)?(?:python[0-9.]*|\"?\$\{?\w*PY\w*\}?\"?)\s+-P\s", text))


def test_the_globs_find_the_known_files() -> None:
    rels = {p.relative_to(ROOT).as_posix() for p in _files()}
    known = {"src/mind_mem/validate.sh", "src/mind_mem/validate.sh.pre-forwarder", "src/mind_mem/smoke_test.sh", "hooks/session-start.sh"}
    assert (
        known | {"hooks/session-end.sh", "bin/mm-run", "install.sh", "install-bootstrap.sh", "uninstall.sh", "deploy/docker/Dockerfile"}
        <= rels
    )


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_child_uses_safe_path(path: pathlib.Path) -> None:
    assert strays(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("path", _files(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_bash_file_with_a_child_drops_empty_pythonpath_entries(path: pathlib.Path) -> None:
    rel, text = path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")
    if not _starts_python(text) or rel in NO_RULE:
        return
    first_call = re.search(r"\s-P\s+-[mc-]", text)
    rule = text.find(PYTHONPATH_RULE)
    assert first_call is not None and 0 <= rule < first_call.start(), f"{rel}: the PYTHONPATH rule line must come before the first child"


def test_every_no_rule_row_is_still_needed() -> None:
    for rel in NO_RULE:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert _starts_python(text) and PYTHONPATH_RULE not in text, rel


def test_the_printed_crontab_lines() -> None:
    out = subprocess.run(
        [sys.executable, "-P", "-c", "import sys; from mind_mem.cron_runner import print_cron_instructions as p; p(sys.argv[1])", "/w s"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        env={"PYTHONPATH": str(ROOT / "src")},
    ).stdout
    jobs = [line for line in out.splitlines() if not line.startswith("#")]
    assert len(jobs) == 3 and strays(out) == []
    # The line is shell text, quoted with shlex: on Windows a backslash path is quoted and "/w s" gains a drive.
    run = shlex.join([sys.executable, "-P", "-m", "mind_mem.cron_runner", os.path.abspath("/w s"), "--job"])
    for line in jobs:
        assert f"PYTHONPATH={shlex.quote(str(ROOT / 'src'))} {run} " in line


def test_the_printed_crontab_lines_carry_only_the_package_parent() -> None:
    # cron runs in HOME: an extra or relative entry of the shell that printed the line must not reach it.
    src = str(ROOT / "src")
    given = os.pathsep.join([src, "src", ".", "/opt/x", "", "rel"])
    out = subprocess.run(
        [sys.executable, "-P", "-c", "import sys; from mind_mem.cron_runner import print_cron_instructions as p; p(sys.argv[1])", "/w"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        cwd=ROOT,
        env={"PYTHONPATH": given},
    ).stdout
    jobs = [line for line in out.splitlines() if not line.startswith("#")]
    assert len(jobs) == 3
    for line in jobs:
        assert line.split()[5] == f"PYTHONPATH={shlex.quote(src)}", line


def _bash() -> str:
    """The bash that runs the rule: on Windows that is Git Bash (``install.sh`` runs there).

    A bare ``bash`` there finds ``System32\\bash.exe`` (the WSL launcher, exit 1 with no distribution)
    before any PATH entry, and ``shutil.which`` can too, so take the one beside ``git`` first.
    """
    if os.name != "nt":
        return "bash"
    git = shutil.which("git")
    beside_git = os.path.join(os.path.dirname(os.path.dirname(git)), "bin", "bash.exe") if git else ""
    for found in (beside_git, shutil.which("bash") or ""):
        if os.path.isfile(found) and not found.lower().endswith(("\\system32\\bash.exe", "\\windowsapps\\bash.exe")):
            return found
    raise AssertionError("Git Bash is required to run install.sh on Windows")


def test_the_pythonpath_rule_keeps_only_absolute_entries(tmp_path: pathlib.Path) -> None:
    cases = ((":/a::/b:", "/a:/b"), (":", ""), ("", ""), ("/a", "/a"), (".:/a:rel:../up:./x:/b", "/a:/b"), ("rel", ""))
    for given, kept in cases:
        out = subprocess.run(
            [_bash(), "-c", f"{PYTHONPATH_RULE}; printf '%s' \"$PYTHONPATH\""],
            env=minimal_child_env(tmp_path, PYTHONPATH=given),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
        assert out == kept, given


@pytest.mark.parametrize(
    "planted",
    [
        'python3 -m mind_mem.capture "$WS"',
        'exec "$PY" -m mind_mem.validate_py "$@"',
        '"$PYTHON" -m pip install x',
        'PIP_CMD="$PYTHON -m pip"',
        'x=$(python3 -c "\nimport json, os\nprint(1)\n")',
        "_mm_can_import() { \"$1\" -c 'import mind_mem' >/dev/null 2>&1; }",
        "python3 - \"$A\" <<'PY'\nimport mind_mem\nPY",
        "CMD python3 -c \"import mind_mem; print('ok')\" || exit 1",
        "0 3 * * * python3 -m mind_mem.cron_runner /w --job intel_scan",
        "/usr/bin/python3 -u -m mind_mem.x",
        # Joined or combined flags, and a call split over lines.
        "python3 -mmind_mem.x ws",
        "python3 -Bc 'import mind_mem'",
        "python3 -Em mind_mem.x",
        "python3 -cimport\\ mind_mem",
        '"$PY" -Im mind_mem.x',
        "python3 -X utf8 -Bm mind_mem.x",
        "python3 \\\n  -m mind_mem.x",
        "python3 -B \\\n  -c 'import mind_mem'",
        # Any variable as the interpreter, a valued flag before stdin, code that is not visible, a launcher.
        '"$interp" -Bc "import mind_mem"',
        "python3 -W ignore - <<'PY'\nimport mind_mem\nPY",
        "\"$interp\" -W ignore -X utf8 - <<'PY'",
        'nice -n 5 "$py" -X utf8 -Em mind_mem.x',
        "env python3 - < x.py",
        "if \"$cand\" -Bc 'import mind_mem'; then :; fi",
        "python3 -c \"__import__('mind_mem')\"",
        'python3 -c "$CODE"',
        '$(command -v python3) -Bc "import mind_mem"',
    ],
)
def test_control_a_planted_call_without_safe_path_is_found(planted: str) -> None:
    assert strays(planted)


@pytest.mark.parametrize(
    "clean",
    [
        'ver=$(python3 -c "import sys; print(sys.version_info.minor)")',
        'python3 -P -m mind_mem.capture "$WS"',
        "bash -c 'echo hi'",
        "grep -c x file",
        "# python3 -m mind_mem.validate_py (a comment)",
        "python3 -PBc 'import mind_mem'",
        "python3 -B -P -Em mind_mem.x",
        "python3 -P \\\n  -m mind_mem.x",
        "tar -czf out.tgz dir",
        # A variable that is an argument, not the command.
        'find "$dir" -mmin -5 -name x',
        'grep -c "$pattern" file',
        'cut -f2- "$f" - | sort',
        "\"$interp\" -P -W ignore - <<'PY'",
    ],
)
def test_control_a_safe_or_unrelated_line_is_clean(clean: str) -> None:
    assert strays(clean) == []
