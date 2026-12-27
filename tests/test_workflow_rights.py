# Copyright 2026 STARGA, Inc.
"""The rights of the CI jobs: read by default, and a job with a write right, an identity or a secret runs only pinned tools."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
INSTALL = re.compile(r"\bpip3? install\b|\bpipx install\b|\buv pip install\b")
#: A build with isolation fetches its backend itself.
ISOLATED_BUILD = re.compile(r"-m build\b(?!.*--no-isolation)")
#: A secret of the repository. The job's own token is left out: the rights of a job decide what it can do.
SECRET = re.compile(r"\bsecrets\s*(?:\.\s*(?!GITHUB_TOKEN\b)\w+|\[)")


def _jobs() -> Iterator[tuple[str, dict, dict]]:
    for file in FILES:
        flow = yaml.safe_load(file.read_text(encoding="utf-8"))
        for name, job in flow["jobs"].items():
            yield f"{file.name}:{name}", job.get("permissions", flow.get("permissions")), job


def _commands(job: dict) -> list[str]:
    text = "\n".join(str(step.get("run", "")) for step in job.get("steps", []))
    return [line.strip() for line in text.replace("\\\n", " ").splitlines() if not line.strip().startswith("#")]


def _unpinned(job: dict) -> list[str]:
    return [c for c in _commands(job) if (INSTALL.search(c) and "--require-hashes" not in c) or ISOLATED_BUILD.search(c)]


def test_every_workflow_names_its_rights() -> None:
    assert len(FILES) > 5
    assert [name for name, rights, _job in _jobs() if not isinstance(rights, dict)] == []


def test_a_job_that_can_write_or_sign_runs_no_tool_without_a_hash() -> None:
    strong = {n: _unpinned(job) for n, rights, job in _jobs() if "write" in (rights or {}).values()}
    assert strong, "no job signs or publishes: this test would see nothing"
    assert {name: found for name, found in strong.items() if found} == {}


def _secret_jobs() -> dict[str, dict]:
    found = {}
    for file in FILES:
        flow = yaml.safe_load(file.read_text(encoding="utf-8"))
        for name, job in flow["jobs"].items():
            if job.get("secrets") == "inherit" or SECRET.search(f"{flow.get('env')} {job}"):
                found[f"{file.name}:{name}"] = job
    return found


def test_a_job_that_holds_a_secret_runs_no_tool_without_a_hash() -> None:
    held = _secret_jobs()
    assert set(held) >= {"red-team.yml:petri-audit", "pr-review.yml:review", "public-text-gates.yml:public-text"}
    assert {name: found for name, job in held.items() if (found := _unpinned(job))} == {}


def test_no_script_holds_the_text_of_a_secret() -> None:
    """A secret reaches a step through ``env``: an expression in ``run`` is pasted into the script."""
    pasted = [(n, line) for n, _rights, job in _jobs() for line in _commands(job) if SECRET.search(line)]
    assert pasted == []


def test_the_jobs_that_build_the_wheel_only_read_and_keep_no_credential() -> None:
    builders = {name: (rights, job) for name, rights, job in _jobs() if any("-m build" in c for c in _commands(job))}
    assert set(builders) >= {"release.yml:build", "security.yml:sbom"}
    for name, (rights, job) in builders.items():
        assert rights == {"contents": "read"}, name
        [checkout] = [s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/checkout@")]
        assert checkout["with"]["persist-credentials"] is False, name
        assert not [c for c in _commands(job) if ISOLATED_BUILD.search(c)], name


def test_every_action_is_a_commit() -> None:
    uses = [(name, str(step["uses"])) for name, _rights, job in _jobs() for step in job.get("steps", []) if "uses" in step]
    assert len(uses) > 50
    assert [(n, u) for n, u in uses if not u.startswith("./") and not re.search(r"@[0-9a-f]{40}$", u)] == []


def test_the_build_tools_are_locked_with_hashes_at_the_floor_of_the_project() -> None:
    lock = (ROOT / "requirements-build.txt").read_text(encoding="utf-8")
    blocks = re.split(r"\n(?=[a-z])", "\n" + "\n".join(line for line in lock.splitlines() if not line.startswith("#")))[1:]
    pinned = {m[1]: m[2] for b in blocks if (m := re.match(r"([a-z\-]+)==(\S+) \\", b)) and "--hash=sha256:" in b}
    assert set(pinned) == {"build", "packaging", "pyproject-hooks", "setuptools"} and len(blocks) == 4
    floor = re.search(r'requires = \["setuptools>=(\d+)"\]', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert floor and int(pinned["setuptools"].split(".")[0]) >= int(floor[1])
    roots = re.findall(r"^([a-z\-]+)==(\S+)$", (ROOT / "requirements-build.in").read_text(encoding="utf-8"), re.MULTILINE)
    assert dict(roots) == {name: pinned[name] for name in ("build", "setuptools")}


def test_the_red_team_tools_are_locked_with_hashes() -> None:
    lock = (ROOT / "requirements-red-team.txt").read_text(encoding="utf-8")
    body = "\n".join(line for line in lock.splitlines() if not line.startswith("#"))
    blocks = re.split(r"\n(?=[a-z0-9])", "\n" + body)[1:]
    pinned = {m[1]: m[2] for b in blocks if (m := re.match(r"([a-z0-9._-]+)==([^\s;]+)", b)) and "--hash=sha256:" in b}
    assert blocks and len(pinned) == len(blocks)
    roots = re.findall(r"^([a-z0-9._-]+)==(\S+)$", (ROOT / "requirements-red-team.in").read_text(encoding="utf-8"), re.MULTILINE)
    assert dict(roots) == {name: pinned[name] for name in ("inspect-petri", "pytest", "fastmcp")}
    [job] = [job for name, _rights, job in _jobs() if name == "red-team.yml:petri-audit"]
    [install] = [c for c in _commands(job) if INSTALL.search(c)]
    assert "--require-hashes" in install and "--only-binary=:all:" in install and "-r requirements-red-team.txt" in install


def test_the_code_scanner_is_locked_with_hashes() -> None:
    lock = (ROOT / "requirements-sast.txt").read_text(encoding="utf-8")
    blocks = re.split(r"\n(?=[a-z0-9])", "\n" + "\n".join(line for line in lock.splitlines() if not line.startswith("#")))[1:]
    assert blocks and all("--hash=sha256:" in block for block in blocks)
    [root] = re.findall(r"^bandit\[sarif\]==(\S+)$", (ROOT / "requirements-sast.in").read_text(encoding="utf-8"), re.MULTILINE)
    assert any(block.startswith(f"bandit=={root} ") for block in blocks)


def test_no_installer_mixes_two_package_indexes() -> None:
    scripts = [*ROOT.glob("*.sh"), *(ROOT / "scripts").rglob("*.sh"), *(ROOT / "deploy").rglob("*Dockerfile*"), ROOT / "Dockerfile", *FILES]
    assert ROOT / "install-bootstrap.sh" in scripts
    rule = re.compile(r"--extra-index-url|PIP_EXTRA_INDEX_URL|test\.pypi\.org")
    assert [str(s.relative_to(ROOT)) for s in scripts if s.is_file() and rule.search(s.read_text(encoding="utf-8"))] == []
