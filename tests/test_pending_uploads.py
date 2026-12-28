# Copyright 2026 STARGA, Inc.
"""The second run of an upload sends the files that are missing, and no run replaces a file of the index."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("pending_uploads", ROOT / "scripts" / "pending_uploads.py")
assert _SPEC and _SPEC.loader
step = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(step)

FILES = {"mind_mem-5.2.0-py3-none-any.whl": b"the wheel", "mind_mem-5.2.0.tar.gz": b"the sdist"}
WHEEL, SDIST = FILES


def _entry(name: str, data: bytes, yanked: bool = False) -> dict[str, Any]:
    return {"filename": name, "digests": {"sha256": hashlib.sha256(data).hexdigest()}, "yanked": yanked}


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index: Any) -> tuple[int, list[str], list[str], str]:
    """``(exit status, files left to upload, files set aside, the output of the step)``."""
    dist, done, output = tmp_path / "dist", tmp_path / "done", tmp_path / "output"
    dist.mkdir()
    for name, data in FILES.items():
        (dist / name).write_bytes(data)
    monkeypatch.setattr(step, "fetch_payload", lambda _project, _api, _timeout: index)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    code = step.main(["--version", "5.2.0", "--dist", str(dist), "--done", str(done)])
    left, aside = (sorted(p.name for p in folder.iterdir()) if folder.is_dir() else [] for folder in (dist, done))
    return code, left, aside, output.read_text(encoding="utf-8") if output.exists() else ""


def _index(*entries: dict[str, Any], version: str = "5.2.0") -> dict[str, Any]:
    old = _entry("mind_mem-5.1.9.tar.gz", b"old")
    return {"releases": {"5.1.9": [old], **({version: list(entries)} if entries else {})}}


def test_a_first_upload_sends_both_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run(tmp_path, monkeypatch, _index()) == (0, [WHEEL, SDIST], [], "missing=2\n")


@pytest.mark.parametrize("version", ["5.2.0", "5.2"])
def test_a_second_upload_sends_only_the_missing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    index = _index(_entry(WHEEL, FILES[WHEEL]), version=version)
    assert _run(tmp_path, monkeypatch, index) == (0, [SDIST], [WHEEL], "missing=1\n")


def test_a_complete_upload_sends_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = _index(*(_entry(name, data) for name, data in FILES.items()))
    assert _run(tmp_path, monkeypatch, index) == (0, [], [WHEEL, SDIST], "missing=0\n")


@pytest.mark.parametrize(
    ("index", "reason"),
    [
        (_index(_entry(WHEEL, b"another wheel")), "with other bytes"),
        (_index(_entry(WHEEL, FILES[WHEEL], yanked=True)), "is yanked"),
        (_index(_entry("mind_mem-5.2.0-cp312-linux.whl", b"x")), "did not build it"),
        (_index({"filename": WHEEL}), "no filename, sha256 or yanked field"),
        ({"releases": {"5.2.0": []}}, "the number is spent"),
        ({"releases": {}}, "no 'releases' mapping"),
        (["no object"], "no 'releases' mapping"),
    ],
)
def test_a_spent_version_or_an_unreadable_answer_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], index: Any, reason: str
) -> None:
    code, left, aside, output = _run(tmp_path, monkeypatch, index)
    assert (code, left, aside, output) == (1, [WHEEL, SDIST], [], "")
    assert reason in capsys.readouterr().out


def test_an_index_that_does_not_answer_sends_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / WHEEL).write_bytes(FILES[WHEEL])
    asked = ["--version", "5.2.0", "--dist", str(tmp_path), "--done", str(tmp_path / "done"), "--api", "http://127.0.0.1:1/{project}"]
    assert step.main(asked) == 1 and (tmp_path / WHEEL).is_file()


def test_the_step_stands_before_the_upload_and_switches_it_off_when_nothing_is_missing() -> None:
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))["jobs"]["publish-pypi"]
    names = [str(s.get("uses", s.get("run", ""))).split("@")[0].split(" --")[0] for s in job["steps"]]
    assert names[-2:] == ["python3 scripts/pending_uploads.py", "pypa/gh-action-pypi-publish"]
    pending, upload = job["steps"][-2:]
    assert upload["if"] == f"steps.{pending['id']}.outputs.missing != '0'"
    assert "--dist dist " in pending["run"] and "packages-dir" not in upload["with"], "the action reads dist/ when no folder is named"
    assert json.dumps(upload["with"]["skip-existing"]) == "false"
    checkout = next(s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"]["persist-credentials"] is False
