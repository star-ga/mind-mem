"""Tests for ``mind_mem.mcp.tools.model`` — MCP wrappers for audit / sign / verify."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from _model_signing_speed import make_tiny_checkpoint, one_signing_key  # noqa: F401  (fixture)

from mind_mem.mcp.tools.model import (
    audit_model_tool,
    sign_model_tool,
    verify_model_tool,
)


@pytest.fixture(autouse=True)
def _admin_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """sign_model_tool writes key and signature sidecars: an admin tool. Pin
    the scope here instead of inheriting whatever a prior test left set."""
    monkeypatch.setenv("MIND_MEM_SCOPE", "admin")
    monkeypatch.delenv("MIND_MEM_ACL_DISABLED", raising=False)


@pytest.fixture
def tiny_ckpt(tmp_path: Path) -> Path:
    """Two-file synthetic checkpoint with a real-shaped safetensors header."""
    return make_tiny_checkpoint(tmp_path / "ckpt")


# ---------------------------------------------------------------------------
# audit_model_tool
# ---------------------------------------------------------------------------


class TestAuditModelTool:
    def test_clean_checkpoint_passes(self, tiny_ckpt: Path) -> None:
        result = json.loads(audit_model_tool(str(tiny_ckpt)))
        assert result["ok"] is True
        assert result["model_path"] == str(tiny_ckpt)
        # Provenance must be in the check stream because audit_model
        # appends it as the seventh check.
        names = [c["name"] for c in result["checks"]]
        assert "provenance" in names

    def test_manifest_omitted_by_default(self, tiny_ckpt: Path) -> None:
        result = json.loads(audit_model_tool(str(tiny_ckpt)))
        # Default include_manifest=False — keeps payload small for big checkpoints.
        assert "manifest" not in result

    def test_manifest_included_when_requested(self, tiny_ckpt: Path) -> None:
        result = json.loads(audit_model_tool(str(tiny_ckpt), include_manifest=True))
        assert "manifest" in result
        # Manifest is a {relpath -> sha256} mapping.
        for path_, digest in result["manifest"].items():
            assert isinstance(path_, str)
            assert len(digest) == 64

    def test_unknown_publisher_fails_provenance(self, tiny_ckpt: Path) -> None:
        (tiny_ckpt / "config.json").write_text('{"base_model":"evil-org/x"}', encoding="utf-8")
        result = json.loads(audit_model_tool(str(tiny_ckpt)))
        prov = next(c for c in result["checks"] if c["name"] == "provenance")
        assert prov["passed"] is False
        assert result["ok"] is False

    def test_allow_publisher_extends_allowlist(self, tiny_ckpt: Path) -> None:
        (tiny_ckpt / "config.json").write_text('{"base_model":"internal-org/x"}', encoding="utf-8")
        result = json.loads(audit_model_tool(str(tiny_ckpt), allow_publisher=["internal-org"]))
        prov = next(c for c in result["checks"] if c["name"] == "provenance")
        assert prov["passed"] is True

    def test_empty_path_rejected(self) -> None:
        result = json.loads(audit_model_tool(""))
        assert "error" in result
        assert "non-empty" in result["error"]

    def test_nul_byte_path_rejected(self) -> None:
        result = json.loads(audit_model_tool("/tmp/has\x00nul"))
        assert "error" in result
        assert "NUL" in result["error"]

    def test_missing_path_returns_error(self, tmp_path: Path) -> None:
        result = json.loads(audit_model_tool(str(tmp_path / "nope")))
        assert result["ok"] is False
        assert "error" in result


# ---------------------------------------------------------------------------
# sign_model_tool
# ---------------------------------------------------------------------------

signing = pytest.mark.usefixtures("one_signing_key")


@signing
class TestSignModelTool:
    def test_generate_key_writes_the_key_pair_and_the_three_files(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        result = json.loads(sign_model_tool(str(tiny_ckpt), generate_key_prefix=str(tmp_path / "k")))
        assert result["ok"] is True
        assert (tmp_path / "k.key.json").is_file() and (tmp_path / "k.pub.json").is_file()
        assert result["algorithms"] == ["ML-DSA-87", "SLH-DSA-SHAKE-256s"]
        assert len(result["key_id"]) == 64 and result["files_signed"] == 2
        for name in ("MODEL_MANIFEST.txt", "MODEL_SIGNATURE.json", "MODEL_PUBKEY.json"):
            assert (tiny_ckpt / name).is_file()
        assert not (tiny_ckpt / "MODEL_MANIFEST.txt.sig").exists()
        assert "seeds" not in json.dumps(result)  # no key content in the reply

    def test_key_file_signs_and_can_be_reused(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        first = json.loads(sign_model_tool(str(tiny_ckpt), generate_key_prefix=str(tmp_path / "kk")))
        assert first["ok"] is True
        # The file set did not change (the three files are skipped), so the manifest is the same.
        second = json.loads(sign_model_tool(str(tiny_ckpt), key_file=str(tmp_path / "kk.key.json")))
        assert second["ok"] is True
        assert (second["manifest_sha256"], second["key_id"]) == (first["manifest_sha256"], first["key_id"])

    def test_no_sidecars_skips_disk_writes(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        result = json.loads(sign_model_tool(str(tiny_ckpt), generate_key_prefix=str(tmp_path / "k2"), write_sidecars=False))
        assert result["ok"] is True
        assert result["manifest_path"] is None
        assert not (tiny_ckpt / "MODEL_MANIFEST.txt").exists()

    def test_no_key_source_rejected(self, tiny_ckpt: Path) -> None:
        result = json.loads(sign_model_tool(str(tiny_ckpt)))
        assert result["ok"] is False
        assert "exactly one" in result["error"]

    def test_both_key_sources_rejected(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        result = json.loads(sign_model_tool(str(tiny_ckpt), key_file=str(tmp_path / "x.key.json"), generate_key_prefix=str(tmp_path / "y")))
        assert result["ok"] is False
        assert "exactly one" in result["error"]

    def test_missing_key_file_returns_error(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        result = json.loads(sign_model_tool(str(tiny_ckpt), key_file=str(tmp_path / "missing.key.json")))
        assert result["ok"] is False
        assert "not found" in result["error"]

    def test_an_ed25519_key_file_is_refused_as_retired(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        old = tmp_path / "old.sk"
        old.write_bytes(b"\x00" * 32)
        result = json.loads(sign_model_tool(str(tiny_ckpt), key_file=str(old)))
        assert result["ok"] is False
        assert result["error_kind"] == "retired_algorithm" and "Ed25519 is retired" in result["error"]

    def test_bad_key_file_returns_error(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        bad = tmp_path / "bad.key.json"
        fd = os.open(bad, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, b"\x00" * 16)
        os.close(fd)
        result = json.loads(sign_model_tool(str(tiny_ckpt), key_file=str(bad)))
        assert result["ok"] is False
        assert "JSON" in result["error"]


# ---------------------------------------------------------------------------
# verify_model_tool
# ---------------------------------------------------------------------------


@signing
class TestVerifyModelTool:
    def test_signed_then_verified_names_both_and_warns_of_the_folder_key(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        assert json.loads(sign_model_tool(str(tiny_ckpt), generate_key_prefix=str(tmp_path / "k")))["ok"]
        result = json.loads(verify_model_tool(str(tiny_ckpt)))
        assert result["ok"] is True and result["error_kind"] is None
        assert result["signatures"] == {"ML-DSA-87": "valid", "SLH-DSA-SHAKE-256s": "valid"}
        assert result["key_source"] == "checkpoint" and "not who signed it" in result["warning"]

    def test_tampered_file_triggers_manifest_mismatch(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        json.loads(sign_model_tool(str(tiny_ckpt), generate_key_prefix=str(tmp_path / "k")))
        (tiny_ckpt / "config.json").write_text('{"model_type":"BACKDOORED"}', encoding="utf-8")
        result = json.loads(verify_model_tool(str(tiny_ckpt)))
        assert result["ok"] is False
        assert result["error_kind"] == "manifest_mismatch"

    def test_explicit_pubkey_path(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        json.loads(sign_model_tool(str(tiny_ckpt), generate_key_prefix=str(tmp_path / "k")))
        # Replace the folder's public key with garbage but pass the real one: verify uses the pinned key.
        (tiny_ckpt / "MODEL_PUBKEY.json").write_text("garbage", encoding="utf-8")
        result = json.loads(verify_model_tool(str(tiny_ckpt), pubkey_path=str(tmp_path / "k.pub.json")))
        assert result["ok"] is True
        assert result["key_source"] == "pinned" and "other keys" in result["warning"]

    def test_missing_pubkey_path_returns_error(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        json.loads(sign_model_tool(str(tiny_ckpt), generate_key_prefix=str(tmp_path / "k")))
        result = json.loads(verify_model_tool(str(tiny_ckpt), pubkey_path=str(tmp_path / "missing.pub.json")))
        assert result["ok"] is False
        assert "not found" in result["error"]

    def test_never_signed_reports_unsigned(self, tiny_ckpt: Path) -> None:
        result = json.loads(verify_model_tool(str(tiny_ckpt)))
        assert result["ok"] is False
        assert result["error_kind"] == "unsigned"

    def test_only_the_ed25519_files_is_retired(self, tiny_ckpt: Path) -> None:
        (tiny_ckpt / "MODEL_MANIFEST.txt.sig").write_bytes(b"\x01" * 64)
        (tiny_ckpt / "MODEL_PUBKEY.pub").write_bytes(b"\x02" * 32)
        result = json.loads(verify_model_tool(str(tiny_ckpt)))
        assert result["ok"] is False and result["error_kind"] == "retired_algorithm"
        assert "mm sign-model" in result["error_detail"]

    def test_empty_path_rejected(self) -> None:
        result = json.loads(verify_model_tool(""))
        assert "error" in result
        assert "non-empty" in result["error"]


# ---------------------------------------------------------------------------
# Generated private-key permissions
# ---------------------------------------------------------------------------


posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")


@signing
class TestGeneratedPrivateKeyPermissions:
    @posix_only
    def test_key_is_created_owner_only_not_narrowed_afterwards(
        self,
        tiny_ckpt: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The mode must come from the create call, not a follow-up chmod."""
        monkeypatch.setattr(os, "chmod", lambda *a, **kw: None)
        monkeypatch.setattr(os, "fchmod", lambda *a, **kw: None)
        previous_umask = os.umask(0o022)
        try:
            result = json.loads(sign_model_tool(str(tiny_ckpt), generate_key_prefix=str(tmp_path / "created")))
        finally:
            os.umask(previous_umask)
        assert result["ok"] is True
        mode = (tmp_path / "created.key.json").stat().st_mode & 0o777
        assert mode == 0o600, f"private key created with mode {mode:04o}"

    def test_an_existing_key_file_is_not_written_over(self, tiny_ckpt: Path, tmp_path: Path) -> None:
        """``O_EXCL``: a key file already there stays as it was, and the call fails without signing."""
        key_path = tmp_path / "stuck.key.json"
        key_path.write_bytes(b"stale")
        result = json.loads(sign_model_tool(str(tiny_ckpt), generate_key_prefix=str(tmp_path / "stuck")))
        assert result["ok"] is False
        assert key_path.read_bytes() == b"stale"
        assert not (tiny_ckpt / "MODEL_SIGNATURE.json").exists()


@pytest.mark.parametrize(
    "text",
    [
        '{"api_key_name_probe": "value-probe"}',
        '{"schema": "value-probe", "seeds": {}}',
        '{"value-probe": 1, "value-probe": 2}',
    ],
)
def test_a_file_that_is_no_key_file_is_refused_without_its_contents(tiny_ckpt: Path, tmp_path: Path, text: str) -> None:
    other = tmp_path / "settings.json"
    other.write_text(text, encoding="utf-8")
    other.chmod(0o600)
    for reply in (sign_model_tool(str(tiny_ckpt), key_file=str(other)), verify_model_tool(str(tiny_ckpt), pubkey_path=str(other))):
        assert json.loads(reply)["error_kind"] == "bad_format", reply
        assert "probe" not in reply, reply
