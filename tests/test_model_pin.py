# Copyright 2026 STARGA, Inc.
"""``mm install-model`` imports the model file that the package names by its SHA-256, and no other bytes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path

import pytest

from mind_mem import mm_cli, model_pin

NAME = "mind-mem-4b-Q4_K_M.gguf"
GOOD, OTHER = b"the model" * 100, b"THE MODEL" * 100  # of one length


@pytest.fixture
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A model host that answers with ``served["body"]``, and a model runner that only notes its calls."""
    state: dict = {"body": GOOD, "urls": [], "runs": []}

    def urlopen(request, timeout=None):  # noqa: ANN001, ANN202
        state["urls"].append(request if isinstance(request, str) else request.full_url)
        answer = io.BytesIO(state["body"])
        answer.headers = {"Content-Length": str(len(state["body"]))}  # type: ignore[attr-defined]
        return answer

    def run(argv, **_kwargs):  # noqa: ANN001, ANN003, ANN202
        state["runs"].append(argv[1])
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr("shutil.which", lambda name: f"/nowhere/{name}")
    monkeypatch.setattr("subprocess.run", run)
    monkeypatch.setattr(model_pin, "FILES", {NAME: model_pin.ModelFile(len(GOOD), hashlib.sha256(GOOD).hexdigest())}, raising=False)
    state["dest"] = tmp_path / NAME
    return state


def _install(served: dict, model: str = NAME) -> int:
    given = argparse.Namespace(model=model, name="mind-mem:4b", dest=str(served["dest"]), keep_alive="-1", dry_run=False)
    return mm_cli._cmd_install_model(given)


def test_the_named_file_is_installed(served: dict) -> None:
    assert _install(served) == 0
    assert served["dest"].read_bytes() == GOOD and served["runs"] == ["create", "run"]
    assert f"/resolve/{model_pin.REVISION}/" in served["urls"][-1]


@pytest.mark.parametrize("body", [OTHER, GOOD + b"x", GOOD[:-1], b""], ids=["other", "longer", "shorter", "empty"])
def test_other_bytes_are_never_imported(served: dict, body: bytes, capsys: pytest.CaptureFixture[str]) -> None:
    served["body"] = body
    assert _install(served) != 0
    assert "error" in json.loads(capsys.readouterr().out)
    assert served["runs"] == [] and list(served["dest"].parent.iterdir()) == []


def test_a_file_that_is_there_is_checked_too(served: dict, capsys: pytest.CaptureFixture[str]) -> None:
    served["dest"].write_bytes(OTHER)
    assert _install(served) == 0
    assert served["dest"].read_bytes() == GOOD
    capsys.readouterr()
    served["urls"].clear()
    assert _install(served) == 0 and served["urls"] == []
    assert json.loads(capsys.readouterr().out)["downloaded"] is False


def test_a_refused_download_keeps_the_file_that_is_there(served: dict) -> None:
    served["dest"].write_bytes(b"mine")
    served["body"] = OTHER
    assert _install(served) != 0
    assert served["dest"].read_bytes() == b"mine" and served["runs"] == []


def test_a_name_without_a_digest_is_refused(served: dict, capsys: pytest.CaptureFixture[str]) -> None:
    assert _install(served, "another.gguf") != 0
    assert NAME in json.loads(capsys.readouterr().out)["error"] and served["urls"] == []


def test_the_shipped_pin_is_a_commit_and_a_digest_and_the_readme_names_it() -> None:
    from importlib import reload

    pin = reload(model_pin)
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert len(pin.REVISION) == 40 and int(pin.REVISION, 16)
    for name, file in pin.FILES.items():
        assert len(file.sha256) == 64 and int(file.sha256, 16) and file.size > 1 << 30
        assert pin.url_of(name) in readme and f"{file.sha256}  {name}" in readme
