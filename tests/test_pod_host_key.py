# Copyright 2026 STARGA, Inc.
"""The training scripts talk only to a pod whose host keys are pinned, and keep no credential in a shared folder."""

from __future__ import annotations

import base64
import re
import subprocess
from pathlib import Path

import pytest

from train import pod_host_key as pins

ROOT = Path(__file__).resolve().parents[1]
KEY, OTHER = (base64.b64encode(word).decode() for word in (b"first key", b"other key"))
NAME = "[203.0.113.10]:2200"


@pytest.fixture
def shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """What the host shows: ``shown["out"]``, and how often it was asked."""
    state = {"out": f"# banner\n{NAME} ssh-ed25519 {KEY}\n", "asked": 0}

    def run(argv, **_kwargs):  # noqa: ANN001, ANN003, ANN202
        assert argv[0] == "ssh-keyscan"
        state["asked"] += 1
        return subprocess.CompletedProcess(argv, 0, state["out"], "")

    monkeypatch.setattr(pins, "KNOWN_HOSTS", tmp_path / "keys" / "known_hosts")
    monkeypatch.setattr(pins.subprocess, "run", run)
    monkeypatch.setattr(pins.time, "sleep", lambda _s: None)
    monkeypatch.delenv("MM_POD_HOST_KEY", raising=False)
    return state


def test_the_first_contact_pins_the_key_and_a_later_one_keeps_it(shown: dict, capsys: pytest.CaptureFixture[str]) -> None:
    pins.pin_host("203.0.113.10", 2200)
    assert "SHA256:" in capsys.readouterr().err
    shown["out"] = f"{NAME} ssh-ed25519 {OTHER}\n"
    pins.pin_host("203.0.113.10", 2200)
    assert shown["asked"] == 1
    assert pins.KNOWN_HOSTS.read_text(encoding="utf-8") == f"{NAME} ssh-ed25519 {KEY}\n"


def test_a_new_pod_at_an_old_address_gets_its_own_key_and_other_hosts_stay(shown: dict) -> None:
    pins.KNOWN_HOSTS.parent.mkdir()
    pins.KNOWN_HOSTS.write_text(f"other ssh-ed25519 {OTHER}\n{NAME} ssh-rsa {OTHER}\n", encoding="utf-8")
    pins.pin_host("203.0.113.10", 2200, fresh=True)
    assert pins.KNOWN_HOSTS.read_text(encoding="utf-8").splitlines() == [f"other ssh-ed25519 {OTHER}", f"{NAME} ssh-ed25519 {KEY}"]


def test_a_key_named_in_advance_is_the_only_one(shown: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MM_POD_HOST_KEY", f"ssh-ed25519 {OTHER} root@pod")
    pins.pin_host("203.0.113.10", 2200, fresh=True)
    assert shown["asked"] == 0
    assert pins.KNOWN_HOSTS.read_text(encoding="utf-8") == f"{NAME} ssh-ed25519 {OTHER}\n"


def test_a_host_without_a_key_stops_the_run(shown: dict) -> None:
    shown["out"] = ""
    with pytest.raises(RuntimeError, match="no SSH host key"):
        pins.pin_host("203.0.113.10", 2200)
    assert not pins.KNOWN_HOSTS.exists()


def test_every_login_of_the_driver_is_strict() -> None:
    from train import runpod_deploy

    assert "StrictHostKeyChecking=yes" in runpod_deploy._SSH_OPTS
    assert any(option.startswith("UserKnownHostsFile=") and "/dev/null" not in option for option in runpod_deploy._SSH_OPTS)


def test_no_script_turns_the_host_check_off_or_keeps_a_token_in_tmp() -> None:
    scripts = [
        p for folder in ("train", "scripts", "benchmarks", "deploy") for p in (ROOT / folder).rglob("*") if p.suffix in (".py", ".sh")
    ]
    scripts += [*ROOT.glob("*.py"), *ROOT.glob("*.sh")]
    assert len(scripts) > 20
    rule = re.compile(
        r"StrictHostKeyChecking[= ](?:no|off|accept-new)|UserKnownHostsFile[= ]/dev/null|TOKEN\w*\W.{0,40}/tmp/", re.IGNORECASE
    )
    bad = [f"{p.relative_to(ROOT)}: {hit[0]}" for p in scripts if (hit := rule.search(p.read_text(encoding="utf-8", errors="replace")))]
    assert bad == []
