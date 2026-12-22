"""The package surface and extras workflows, read as YAML and judged by their properties.

ci.yml and release.yml both call the one package surface workflow; the
release's sign, sbom and publish-pypi jobs need it. In the release the gate
checks the ``dist`` artifact that it publishes and never a rebuild; the gate
step runs in every caller; no command swallows a failure, and no job or call
runs on push only. The extras workflow reads its matrix from pyproject.toml,
and ci.yml calls it. Each property is checked on the real files and on a
planted change that breaks it; a change that keeps it (a ``permissions`` block
on the call, another flag order) stays green. The gate command of the job also
runs green beside a wheel and an sdist built from the checkout.
"""

from __future__ import annotations

import copy
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml  # brought by the test extra through transformers and huggingface-hub

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT / "scripts"))

import extras_matrix  # noqa: E402
import package_surface as ps  # noqa: E402

SURFACE = "./.github/workflows/package-surface.yml"
EXTRAS = "./.github/workflows/extras-install.yml"


def _load(name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8")))


@pytest.fixture()
def docs() -> dict[str, dict[str, Any]]:
    return {name: _load(name) for name in ("ci.yml", "release.yml", "package-surface.yml", "extras-install.yml")}


def _triggers(doc: dict[str, Any]) -> Any:
    return doc.get("on", doc.get(True))  # YAML 1.1 reads a bare ``on`` key as true


def _runs(doc: dict[str, Any]) -> list[str]:
    return [str(step.get("run", "")) for job in doc["jobs"].values() for step in job.get("steps", [])]


def _runs_in(step: dict[str, Any], workflow: str) -> bool:
    """Whether *step* runs in the workflow named *workflow*; a condition outside the two known forms runs nowhere."""
    condition = str(step.get("if", "")).replace("${{", "").replace("}}", "").strip()
    if not condition:
        return True
    found = re.fullmatch(r"github\.workflow\s*(==|!=)\s*'([^']+)'", condition)
    if found is None:
        return False
    return (found.group(2) == workflow) == (found.group(1) == "==")


def _gate_step(doc: dict[str, Any]) -> dict[str, Any]:
    steps = doc["jobs"]["package-surface"]["steps"]
    return next(s for s in steps if "package_surface.py" in str(s.get("run", "")))


def problems(docs: dict[str, dict[str, Any]]) -> list[str]:
    """Every property of the two workflows and their callers that *docs* breaks."""
    out: list[str] = []
    ci, release, surface, extras = (docs[n] for n in ("ci.yml", "release.yml", "package-surface.yml", "extras-install.yml"))
    for name, job, uses in (("ci.yml", ci["jobs"].get("package-surface"), SURFACE), ("ci.yml", ci["jobs"].get("extras-install"), EXTRAS)):
        if not job or job.get("uses") != uses:
            out.append(f"{name} does not call {uses}")
        elif "if" in job:
            out.append(f"{name} calls {uses} only when {job['if']}")
    ci_on = _triggers(ci)
    if not (isinstance(ci_on, dict) and "pull_request" in ci_on and "push" in ci_on):
        out.append("ci.yml does not run on pull requests and pushes")
    job = release["jobs"].get("package-surface", {})
    if job.get("uses") != SURFACE or "build" not in str(job.get("needs")) or "if" in job:
        out.append("release.yml does not call the gate after build in every run")
    for name in ("sign", "sbom", "publish-pypi"):
        if "package-surface" not in str(release["jobs"][name].get("needs")):
            out.append(f"release.yml {name} does not need the gate")
    if _triggers(surface) != {"workflow_call": None} or surface.get("permissions") != {"contents": "read"}:
        out.append("package-surface.yml is not a read-only reusable workflow")
    for name, doc in (("package-surface.yml", surface), ("extras-install.yml", extras)):
        for job_name, body in doc["jobs"].items():
            if "if" in body or body.get("continue-on-error") or body.get("permissions") != {"contents": "read"}:
                out.append(f"{name} {job_name} is conditional, not fail-closed or not read-only")
            for step in body.get("steps", []):
                if "checkout" in str(step.get("uses", "")) and (step.get("with") or {}).get("persist-credentials") is not False:
                    out.append(f"{name} {job_name} checks out with credentials kept")
                if step.get("continue-on-error"):
                    out.append(f"{name} {job_name} lets a step fail")
        for run in _runs(doc):
            if re.search(r"\|\|\s*(true|:)\b|set \+e", run):
                out.append(f"{name} swallows a failure: {run!r}")
    steps = surface["jobs"]["package-surface"]["steps"]
    if any(_runs_in(s, "Release") and "-m build" in str(s.get("run", "")) for s in steps):
        out.append("the release run rebuilds the distributions instead of checking the dist it publishes")
    if not any(_runs_in(s, "Release") and (s.get("with") or {}).get("name") == "dist" for s in steps):
        out.append("the release run does not download the dist it publishes")
    gate = _gate_step(surface)
    argv = shlex.split(str(gate["run"]).strip().strip("'"))
    flags = set(argv[2:])
    if "if" in gate or not {"--check", "--runtime"} <= flags or "--dist" not in argv or argv[argv.index("--dist") + 1] != "dist":
        out.append("the gate step does not check the dist with the run-time leg in every run")
    include = extras["jobs"]["extras-install"]["strategy"]["matrix"].get("include")
    if include != "${{ fromJSON(needs.extras-matrix.outputs.extras) }}":
        out.append("the extras matrix is not the one read from pyproject.toml")
    if not any("scripts/extras_matrix.py" in r for r in _runs(extras)):
        out.append("the extras workflow does not read the matrix from pyproject.toml")
    return out


def test_the_workflows_keep_every_property(docs: dict[str, dict[str, Any]]) -> None:
    assert problems(docs) == []


def _steps(docs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return list(docs["package-surface.yml"]["jobs"]["package-surface"]["steps"])


def _gate_run(docs: dict[str, dict[str, Any]], run: str) -> None:
    _gate_step(docs["package-surface.yml"])["run"] = run


GREEN = {
    "permissions_on_the_call": lambda d: d["ci.yml"]["jobs"]["package-surface"].update(permissions={"contents": "read"}),
    "another_flag_order": lambda d: _gate_run(
        d, '"$RUNNER_TEMP/surface/bin/python" scripts/package_surface.py --runtime --dist dist --check'
    ),
}
RED = {
    "release_rebuilds": lambda d: next(s for s in _steps(d) if "-m build" in str(s.get("run", ""))).pop("if"),
    "gate_only_in_release": lambda d: _gate_step(d["package-surface.yml"]).update({"if": "github.workflow == 'Release'"}),
    "or_true": lambda d: _gate_run(d, '"$RUNNER_TEMP/surface/bin/python" scripts/package_surface.py --check --dist dist --runtime || true'),
    "call_on_push_only": lambda d: d["ci.yml"]["jobs"]["package-surface"].update({"if": "github.event_name == 'push'"}),
    "job_on_push_only": lambda d: d["package-surface.yml"]["jobs"]["package-surface"].update({"if": "github.event_name == 'push'"}),
    "matrix_cut": lambda d: d["extras-install.yml"]["jobs"]["extras-install"]["strategy"]["matrix"].update(include=[{"extra": "mcp"}]),
    "extras_call_removed": lambda d: d["ci.yml"]["jobs"].pop("extras-install"),
    "extras_credentials_kept": lambda d: d["extras-install.yml"]["jobs"]["extras-install"]["steps"][0].pop("with"),
    "no_runtime_leg": lambda d: _gate_run(d, '"$RUNNER_TEMP/surface/bin/python" scripts/package_surface.py --check --dist dist'),
}


@pytest.mark.parametrize("case", sorted(GREEN))
def test_a_change_that_keeps_the_properties_stays_green(docs: dict[str, dict[str, Any]], case: str) -> None:
    changed = copy.deepcopy(docs)
    GREEN[case](changed)
    assert problems(changed) == []


@pytest.mark.parametrize("case", sorted(RED))
def test_a_change_that_breaks_a_property_is_red(docs: dict[str, dict[str, Any]], case: str) -> None:
    changed = copy.deepcopy(docs)
    RED[case](changed)
    assert problems(changed), case


def test_the_extras_matrix_has_one_row_for_each_published_extra(tmp_path: Path) -> None:
    rows = extras_matrix.matrix()
    assert {r["extra"] for r in rows} == set(extras_matrix.MODULES)
    assert [r["extra"] for r in rows if r["torch"]] == ["all", "cross-encoder", "test"]
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    added = tmp_path / "pyproject.toml"
    added.write_text(
        text.replace("[project.optional-dependencies]\n", '[project.optional-dependencies]\nrv-new = ["x"]\n', 1), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="rv-new"):
        extras_matrix.matrix(added)


def test_the_job_installs_the_extras_the_ci_test_job_installs(docs: dict[str, dict[str, Any]]) -> None:
    install = next(
        str(s["run"]) for s in docs["package-surface.yml"]["jobs"]["package-surface"]["steps"] if "whl)[" in str(s.get("run", ""))
    )
    ci_extra = re.search(r'pip install -e "\.\[(\w+)\]"', " ".join(str(s.get("run", "")) for s in docs["ci.yml"]["jobs"]["test"]["steps"]))
    wheel_extra = re.search(r"mind_mem-\*\.whl\)\[(\w+)\]", install)
    assert ci_extra and wheel_extra and wheel_extra.group(1) == ci_extra.group(1)


def test_the_gate_command_of_the_job_runs_green(tmp_path: Path) -> None:
    command = str(_gate_step(_load("package-surface.yml"))["run"]).strip().strip("'")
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
