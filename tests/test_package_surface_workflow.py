"""The package surface job, as ``.github/workflows/package-surface.yml`` runs it.

ci.yml and release.yml both call the one reusable workflow; the release's
sign, sbom and publish-pypi jobs need it. The job installs the wheel with the
extras that the CI test job installs, and its gate command is run here with this test
environment's interpreter, which holds those requirements (as the job's own
environment does after its install step), beside a wheel and an sdist built
from the checkout. The install step itself runs in CI.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT / "scripts"))

import package_surface as ps  # noqa: E402


def _text(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def _job(name: str, job: str) -> str:
    """The text of one top-level job of a workflow (no YAML library: the test runs on every CI row)."""
    found = re.search(rf"^  {re.escape(job)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", _text(name), re.S | re.M)
    assert found, f"{name} has no job {job!r}"
    return found.group(1)


def _job_steps() -> dict[str, str]:
    """``{step name: run command}`` of the package surface job."""
    steps: dict[str, str] = {}
    for block in re.split(r"^      - ", _job("package-surface.yml", "package-surface"), flags=re.M)[1:]:
        name = re.match(r"name: (.+)", block)
        run = re.search(r"^        run: (?:\|\n((?:          .*\n?)+)|(.+))", block, re.M)
        if name and run:
            steps[name.group(1).strip()] = (run.group(1) or run.group(2) or "").replace("\n          ", "\n").strip()
    return steps


def test_ci_and_the_release_call_the_one_workflow() -> None:
    assert _job("ci.yml", "package-surface").strip() == "uses: ./.github/workflows/package-surface.yml"
    release = _job("release.yml", "package-surface")
    assert "needs: build" in release and "uses: ./.github/workflows/package-surface.yml" in release
    for job in ("sign", "sbom", "publish-pypi"):
        needs = re.search(r"^    needs: (.+)$", _job("release.yml", job), re.M)
        assert needs and "package-surface" in needs.group(1), job
    assert "package_surface" not in _job("release.yml", "build")


def test_the_job_is_read_only_and_fail_closed() -> None:
    text = _text("package-surface.yml")
    assert "\npermissions:\n  contents: read\n" in text
    assert "    permissions:\n      contents: read\n" in _job("package-surface.yml", "package-surface")
    assert "continue-on-error" not in text and "id-token" not in text
    assert "--check --dist dist --runtime" in _job_steps()["Package surface gate"]


def test_the_job_installs_the_extras_the_ci_test_job_installs() -> None:
    install = _job_steps()["Install the wheel with the test extras in a new environment"]
    ci_extra = re.search(r'pip install -e "\.\[(\w+)\]"', _job("ci.yml", "test"))
    wheel_extra = re.search(r"mind_mem-\*\.whl\)\[(\w+)\]", install)
    assert ci_extra and wheel_extra and wheel_extra.group(1) == ci_extra.group(1)


def test_the_gate_command_of_the_job_runs_green(tmp_path: Path) -> None:
    command = _job_steps()["Package surface gate"].strip().strip("'")
    python = tmp_path / "surface" / "bin" / "python"  # this test environment holds the CI test job's requirements
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    (tmp_path / "dist").mkdir()
    ps.build(tmp_path / "dist")
    (tmp_path / "scripts").symlink_to(ROOT / "scripts")
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV", "MIND_MEM_WORKSPACE"}}
    env["RUNNER_TEMP"] = str(tmp_path)
    done = subprocess.run(["bash", "-c", command], cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=1500)
    assert done.returncode == 0, (done.stdout[-2000:], done.stderr[-3000:])
    assert "package surface: matches the allow-list" in done.stdout
