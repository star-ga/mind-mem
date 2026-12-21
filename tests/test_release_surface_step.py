"""The release job's package surface step, run as the release runs it.

The step's command is read from ``.github/workflows/release.yml`` and run with
bash in a fresh virtual environment that holds nothing but pip, next to a
wheel and an sdist built from this checkout. It must install what the gate
needs and end with the gate matching the allow-list, run-time tool list
included.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import package_surface as ps  # noqa: E402

STEP = "Package surface gate"


def step_command() -> str:
    """The ``run:`` line of the release step named :data:`STEP`."""
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    found = re.search(rf"- name: {re.escape(STEP)}\n(?:\s+#.*\n)*\s+run: (.+)\n", text)
    assert found, f"release.yml has no step named {STEP!r} with a one-line run"
    return found.group(1).strip()


def _index_reachable(python: Path, tmp: Path) -> bool:
    probe = [str(python), "-m", "pip", "download", "--no-deps", "--quiet", "-d", str(tmp / "probe"), "fastmcp"]
    return subprocess.run(probe, capture_output=True, timeout=180).returncode == 0


def test_the_release_surface_step_runs_green_in_a_bare_environment(tmp_path: Path) -> None:
    command = step_command()
    assert "--runtime-tools" in command
    env_dir = tmp_path / "venv"
    venv.EnvBuilder(with_pip=True, system_site_packages=False).create(env_dir)
    python = env_dir / "bin" / "python"
    if not _index_reachable(python, tmp_path):
        pytest.skip("the package index is not reachable, so the step's install cannot run")
    work = tmp_path / "work"
    (work / "dist").mkdir(parents=True)
    ps.build(work / "dist")
    (work / "scripts").symlink_to(ROOT / "scripts")
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV", "MIND_MEM_WORKSPACE"}}
    env["PATH"] = f"{env_dir / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    proc = subprocess.run(["bash", "-c", command], cwd=work, env=env, capture_output=True, text=True, encoding="utf-8", timeout=1500)
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-4000:])
    assert "package surface: matches the allow-list" in proc.stdout
