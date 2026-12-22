"""The CI model fetch pins one revision and caches it under the path the CI action names."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "fetch_test_model.py"
ACTION = ROOT / ".github" / "actions" / "test-model" / "action.yml"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, encoding="utf-8", check=False)


def test_the_pin_is_one_full_commit() -> None:
    done = _run("--print-revision")
    assert done.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", done.stdout.strip())


def test_an_unknown_argument_is_refused() -> None:
    assert _run("--fetch-everything").returncode == 2


def test_the_action_caches_the_folder_the_script_fills_with_the_pin_in_its_key() -> None:
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        import fetch_test_model as fetch
    finally:
        sys.path.remove(str(SCRIPT.parent))
    action = ACTION.read_text(encoding="utf-8")
    folder = fetch.ref_file(Path("~/.cache/huggingface/hub")).parent.parent
    assert f"path: {folder.as_posix()}" in action
    assert "steps.pin.outputs.revision" in action.split("key:", 1)[1].splitlines()[0]
    assert "MIND_MEM_REQUIRE_TEST_MODEL=1" in action
    for workflow in ("ci.yml", "release.yml"):
        assert "uses: ./.github/actions/test-model" in (ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
