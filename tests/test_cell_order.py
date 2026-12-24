# Copyright 2026 STARGA, Inc.
"""Cells that passed alone and failed after other files: each order is run for real, in a pytest of its own.

- The ontology cells after a file that made the ontology registry, as the work-count files do with their ontology
  rows: their fixture put the same object back, so one cell's in-place change reached the next.
- The PostgreSQL shadow cell after the two kernel files: these put a stub in place of the recall core and then
  removed it from ``sys.modules``, so a later file patched one copy of the module while recall ran another.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAKES_THE_REGISTRY = """
def test_an_earlier_file_makes_the_registry():
    from mind_mem.mcp.tools import _helpers

    assert _helpers._ontology_registry().active().version == "se-1.0"
"""


def _in_order(tmp_path: Path, *files: Path | str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HERE.parent / "src"), str(HERE), str(HERE.parent)])}
    argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly", "-W", "ignore"]
    paths = [str(f if isinstance(f, Path) else HERE / f) for f in files]
    return subprocess.run(
        [*argv, f"--basetemp={tmp_path / 'bt'}", *paths],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=HERE.parent,
        timeout=600,
    )


def test_the_ontology_cells_pass_after_a_file_that_made_the_registry(tmp_path: Path) -> None:
    first = tmp_path / "test_first.py"
    first.write_text(MAKES_THE_REGISTRY, encoding="utf-8")
    run = _in_order(tmp_path, first, "test_mcp_ontology_validate.py")
    assert run.returncode == 0, run.stdout[-3000:]


def test_the_postgres_shadow_cell_passes_after_the_kernel_files(tmp_path: Path) -> None:
    run = _in_order(tmp_path, "test_v4_cognitive_kernel.py", "test_v4_kernels.py", "test_m2_custom_namespace_direct_get.py")
    assert run.returncode == 0, run.stdout[-3000:]
