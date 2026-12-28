"""``mind_mem.model_signing``: the manifest, both signatures and the verify order."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest
from _model_signing_speed import make_tiny_checkpoint, one_signing_key  # noqa: F401  (fixture)

from mind_mem.model_signature_files import (
    CONTEXT,
    MANIFEST_FILENAME,
    ML_DSA,
    PUBKEY_FILENAME,
    PUBLIC_KEY_BYTES,
    RETIRED_PUBKEY_FILENAME,
    RETIRED_SIGNATURE_FILENAME,
    SEED_BYTES,
    SIGNATURE_BYTES,
    SIGNATURE_FILENAME,
    SLH_DSA,
    canonical,
    key_id,
    public_key_document,
)
from mind_mem.model_signing import (
    SELF_DESCRIBING,
    compute_manifest_text,
    generate_seeds,
    public_keys_from_seeds,
    sign_manifest,
    sign_model,
    verify_model,
)


@pytest.fixture
def tiny_ckpt(tmp_path: Path) -> Path:
    return make_tiny_checkpoint(tmp_path / "ckpt")


@pytest.fixture
def signed(tiny_ckpt: Path, one_signing_key: dict[str, bytes]) -> Path:  # noqa: F811
    sign_model(tiny_ckpt, one_signing_key)
    return tiny_ckpt


def _pinned(seeds: dict[str, bytes]) -> bytes:
    return canonical(public_key_document(public_keys_from_seeds(seeds)))


class TestComputeManifestText:
    def test_format_is_sha256sum_compatible(self, tiny_ckpt: Path) -> None:
        text, by_path = compute_manifest_text(tiny_ckpt)
        for line in text.splitlines():
            digest, _, path = line.partition("  ")
            assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
            assert by_path[path] == digest

    def test_paths_sorted_for_determinism(self, tiny_ckpt: Path) -> None:
        assert compute_manifest_text(tiny_ckpt)[0] == compute_manifest_text(tiny_ckpt)[0]

    def test_skips_the_three_files_it_writes(self, tiny_ckpt: Path) -> None:
        for name in (MANIFEST_FILENAME, SIGNATURE_FILENAME, PUBKEY_FILENAME):
            (tiny_ckpt / name).write_text("placeholder\n", encoding="utf-8")
        _, by_path = compute_manifest_text(tiny_ckpt)
        assert not {MANIFEST_FILENAME, SIGNATURE_FILENAME, PUBKEY_FILENAME} & set(by_path)

    def test_the_retired_ed25519_files_are_ordinary_files(self, tiny_ckpt: Path) -> None:
        (tiny_ckpt / RETIRED_SIGNATURE_FILENAME).write_bytes(b"\x00" * 64)
        (tiny_ckpt / RETIRED_PUBKEY_FILENAME).write_bytes(b"\x00" * 32)
        _, by_path = compute_manifest_text(tiny_ckpt)
        assert {RETIRED_SIGNATURE_FILENAME, RETIRED_PUBKEY_FILENAME} <= set(by_path)

    def test_missing_root_raises(self, tmp_path: Path) -> None:
        with pytest.raises(NotADirectoryError):
            compute_manifest_text(tmp_path / "nope")


class TestKeys:
    def test_seeds_have_the_file_lengths_and_are_fresh(self) -> None:
        a, b = generate_seeds(), generate_seeds()
        assert {alg: len(v) for alg, v in a.items()} == SEED_BYTES
        assert a != b

    def test_public_keys_are_the_raw_standard_lengths(self) -> None:
        keys = public_keys_from_seeds(generate_seeds())
        assert {alg: len(v) for alg, v in keys.items()} == PUBLIC_KEY_BYTES

    def test_key_id_is_the_sha256_of_the_canonical_public_key_file(self) -> None:
        keys = public_keys_from_seeds(generate_seeds())
        assert key_id(keys) == hashlib.sha256(canonical(public_key_document(keys))).hexdigest()

    def test_a_crlf_manifest_is_refused(self) -> None:
        with pytest.raises(ValueError, match="LF"):
            sign_manifest("x  a\r\n", generate_seeds())


class TestSignModel:
    def test_writes_the_three_files(self, signed: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
        doc = json.loads((signed / SIGNATURE_FILENAME).read_text(encoding="utf-8"))
        assert set(doc) == {"schema", "profile", "manifest_sha256", "key_id", "signatures"}
        assert doc["schema"] == "mind-mem/model-signature/v2"
        assert doc["key_id"] == key_id(public_keys_from_seeds(one_signing_key))
        # Raw FIPS 204 and FIPS 205 bytes under the base64, so any other tool can check them.
        assert {alg: len(base64.b64decode(v)) for alg, v in doc["signatures"].items()} == SIGNATURE_BYTES
        pub = json.loads((signed / PUBKEY_FILENAME).read_text(encoding="utf-8"))
        assert pub["schema"] == "mind-mem/model-public-key/v2"
        assert (signed / SIGNATURE_FILENAME).read_bytes().endswith(b"}\n")

    def test_no_files_when_write_disabled(self, tiny_ckpt: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
        result = sign_model(tiny_ckpt, one_signing_key, write_sidecars=False)
        assert not any((tiny_ckpt / n).exists() for n in (MANIFEST_FILENAME, SIGNATURE_FILENAME, PUBKEY_FILENAME))
        assert result.manifest_sha256 == hashlib.sha256(result.manifest_text.encode()).hexdigest()
        assert set(result.signatures) == {ML_DSA, SLH_DSA}


class TestVerifyModel:
    def test_a_signed_checkpoint_passes_with_both_named(self, signed: Path) -> None:
        result = verify_model(signed)
        assert result.passed and result.error_kind is None
        assert result.signatures == {ML_DSA: "valid", SLH_DSA: "valid"}

    def test_the_folder_key_proves_consistency_and_says_so(self, signed: Path) -> None:
        result = verify_model(signed)
        assert result.key_source == "checkpoint" and result.warning == SELF_DESCRIBING

    def test_a_pinned_key_overrides_the_folder_copy(self, signed: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
        (signed / PUBKEY_FILENAME).write_text("garbage", encoding="utf-8")
        result = verify_model(signed, public_key=_pinned(one_signing_key))
        assert result.passed and result.key_source == "pinned"
        assert "other keys than the pinned key" in (result.warning or "")  # the folder copy differs, and the report says so

    def test_a_pinned_key_of_another_signer_fails(self, signed: Path) -> None:
        result = verify_model(signed, public_key=_pinned(generate_seeds()))
        assert not result.passed and result.error_kind == "bad_signature"
        assert result.signatures == {ML_DSA: "invalid", SLH_DSA: "invalid"}

    def test_a_changed_file_is_a_manifest_mismatch_before_any_signature(self, signed: Path) -> None:
        (signed / "config.json").write_text('{"model_type":"BACKDOORED"}', encoding="utf-8")
        result = verify_model(signed)
        assert not result.passed and result.error_kind == "manifest_mismatch"
        assert set(result.signatures.values()) == {"not_checked"}

    def test_a_signature_of_another_manifest_is_a_mismatch(self, signed: Path) -> None:
        doc = json.loads((signed / SIGNATURE_FILENAME).read_text(encoding="utf-8"))
        doc["manifest_sha256"] = "0" * 64
        (signed / SIGNATURE_FILENAME).write_text(json.dumps(doc), encoding="utf-8")
        result = verify_model(signed)
        assert result.error_kind == "manifest_mismatch" and "another manifest" in (result.error_detail or "")

    def test_never_signed_is_unsigned(self, tiny_ckpt: Path) -> None:
        result = verify_model(tiny_ckpt)
        assert not result.passed and result.error_kind == "unsigned"

    def test_a_missing_manifest_beside_a_signature(self, signed: Path) -> None:
        (signed / MANIFEST_FILENAME).unlink()
        result = verify_model(signed)
        assert result.error_kind == "missing_file" and MANIFEST_FILENAME in (result.error_detail or "")

    def test_no_public_key_anywhere(self, signed: Path) -> None:
        (signed / PUBKEY_FILENAME).unlink()
        result = verify_model(signed)
        assert result.error_kind == "missing_file" and PUBKEY_FILENAME in (result.error_detail or "")

    def test_only_the_ed25519_files_is_retired_and_says_how_to_sign_again(self, tiny_ckpt: Path) -> None:
        (tiny_ckpt / MANIFEST_FILENAME).write_text(compute_manifest_text(tiny_ckpt)[0], encoding="utf-8")
        (tiny_ckpt / RETIRED_SIGNATURE_FILENAME).write_bytes(b"\x01" * 64)
        (tiny_ckpt / RETIRED_PUBKEY_FILENAME).write_bytes(b"\x02" * 32)
        result = verify_model(tiny_ckpt)
        assert not result.passed and result.error_kind == "retired_algorithm"
        assert "mm sign-model" in (result.error_detail or "") and "ML-DSA-87" in (result.error_detail or "")
        assert (tiny_ckpt / RETIRED_SIGNATURE_FILENAME).is_file()  # never deleted

    @pytest.mark.stress  # a second manifest: one more SLH-DSA signature
    def test_a_folder_signed_again_lists_the_old_files_and_passes(self, tiny_ckpt: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
        (tiny_ckpt / RETIRED_SIGNATURE_FILENAME).write_bytes(b"\x01" * 64)
        result = sign_model(tiny_ckpt, one_signing_key)
        assert RETIRED_SIGNATURE_FILENAME in result.manifest_text
        assert verify_model(tiny_ckpt).passed

    def test_a_pinned_ed25519_key_is_retired(self, signed: Path) -> None:
        result = verify_model(signed, public_key=b"\x03" * 32)
        assert result.error_kind == "retired_algorithm" and "mm sign-model" in (result.error_detail or "")

    def test_not_a_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(NotADirectoryError):
            verify_model(tmp_path / "absent")

    def test_the_signatures_use_the_v2_context(self, signed: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
        assert CONTEXT == b"mind-mem/model-manifest/v2"
        assert verify_model(signed, public_key=_pinned(one_signing_key)).passed
