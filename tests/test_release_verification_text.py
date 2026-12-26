# Copyright 2026 STARGA, Inc.
"""The commands that the documentation gives to check a release fit what the release workflow makes."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "docs" / "supply-chain-security.md").read_text(encoding="utf-8")
WORKFLOW = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
SECTION = TEXT.split("## How to Verify a Release", 1)[1].split("\n## ", 1)[0]


def _command(start: str) -> str:
    """The shell command of the section that starts with *start*, on one line."""
    found = re.search(rf"^{re.escape(start)}(?:[^\n]*\\\n)*[^\n]*$", SECTION, re.MULTILINE)
    assert found is not None, f"the section has no command {start!r}"
    return re.sub(r"\s*\\\n\s*", " ", found.group())


def _set(name: str) -> str:
    found = re.search(rf"^{name}=(\S+)$", SECTION, re.MULTILINE)
    assert found is not None, f"the section does not set {name}"
    return found.group(1)


def test_the_bundle_has_the_name_that_the_signing_action_gives_it() -> None:
    assert "gh-action-sigstore-python" in WORKFLOW and "*.sigstore.json" in WORKFLOW
    assert not re.findall(r"\.sigstore\b(?!\.json)", TEXT), "a bundle name without its real ending"
    assert "${FILE}.sigstore.json" in _command("curl -fLO https://github.com/star-ga/mind-mem/releases/download/v${VERSION}/${FILE}.sig")


def test_each_check_names_who_signed() -> None:
    cosign, client = _command("cosign verify-blob"), _command("python -m sigstore verify identity")
    for command, identity, issuer in (
        (cosign, "--certificate-identity", "--certificate-oidc-issuer"),
        (client, "--cert-identity", "--cert-oidc-issuer"),
    ):
        assert f'--bundle "${{FILE}}.sigstore.json" {identity} "${{IDENTITY}}" {issuer} "${{ISSUER}}" "${{FILE}}"' in command
    assert "--repository https://github.com/star-ga/mind-mem" in _command("python -m pypi_attestations verify pypi")


def test_the_identity_is_this_workflow_at_the_tag_of_the_file() -> None:
    assert (ROOT / ".github" / "workflows" / "release.yml").is_file() and re.search(r"tags:\s*\n?\s*-?\s*\[?\s*[\"']v", WORKFLOW)
    assert _set("IDENTITY") == "https://github.com/star-ga/mind-mem/.github/workflows/release.yml@refs/tags/v${VERSION}"
    assert _set("ISSUER") == "https://token.actions.githubusercontent.com"
    assert "${VERSION}" in _set("FILE")
    assert set(re.findall(r"\d+\.\d+\.\d+", SECTION)) == {_set("VERSION")}, "one version, set one time"
