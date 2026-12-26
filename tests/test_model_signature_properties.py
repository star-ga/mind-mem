"""What a changed, swapped, cut or doubled byte does to a signed checkpoint: never a pass, never a traceback."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from _model_signing_speed import make_tiny_checkpoint, one_signing_key  # noqa: F401  (fixture)
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PrivateKey

from mind_mem import slh_dsa
from mind_mem.model_signature_files import (
    ALGORITHMS,
    CONTEXT,
    MANIFEST_FILENAME,
    ML_DSA,
    PUBKEY_FILENAME,
    SIGNATURE_FILENAME,
    SIZE_LIMIT,
    SLH_DSA,
    canonical,
    public_key_document,
)
from mind_mem.model_signing import public_keys_from_seeds, sign_model, verify_manifest, verify_model


@pytest.fixture
def signed(tmp_path: Path, one_signing_key: dict[str, bytes]) -> Path:  # noqa: F811
    root = make_tiny_checkpoint(tmp_path / "ckpt")
    sign_model(root, one_signing_key)
    return root


def _doc(root: Path, name: str = SIGNATURE_FILENAME) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8"))


def _put(root: Path, doc: dict, name: str = SIGNATURE_FILENAME) -> None:
    (root / name).write_text(json.dumps(doc), encoding="utf-8")


def _flip(b64: str, at: int) -> str:
    raw = bytearray(base64.b64decode(b64))
    raw[at % len(raw)] ^= 0x01
    return base64.b64encode(bytes(raw)).decode("ascii")


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("at", [0, 1000, -1])
def test_one_flipped_bit_in_one_signature_names_it_and_only_it(signed: Path, alg: str, at: int) -> None:
    doc = _doc(signed)
    doc["signatures"][alg] = _flip(doc["signatures"][alg], at)
    _put(signed, doc)
    result = verify_model(signed)
    other = SLH_DSA if alg == ML_DSA else ML_DSA
    assert not result.passed and result.error_kind == "bad_signature"
    assert result.signatures == {alg: "invalid", other: "valid"}  # both checked, each named


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("at", [0, 33, -1])
def test_one_flipped_bit_in_one_pinned_key_fails(signed: Path, one_signing_key: dict[str, bytes], alg: str, at: int) -> None:  # noqa: F811
    doc = public_key_document(public_keys_from_seeds(one_signing_key))
    doc["keys"][alg] = _flip(doc["keys"][alg], at)
    result = verify_model(signed, public_key=canonical(doc))
    assert not result.passed and result.error_kind == "bad_signature"
    assert result.signatures[alg] == "invalid"


def test_one_flipped_bit_in_the_manifest_fails_both(signed: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
    text = (signed / MANIFEST_FILENAME).read_text(encoding="utf-8")
    sigs = {alg: base64.b64decode(v) for alg, v in _doc(signed)["signatures"].items()}
    keys = public_keys_from_seeds(one_signing_key)
    assert verify_manifest(text, sigs, keys) == {ML_DSA: True, SLH_DSA: True}
    flipped = chr(ord(text[0]) ^ 0x01) + text[1:]
    assert verify_manifest(flipped, sigs, keys) == {ML_DSA: False, SLH_DSA: False}


def test_another_context_verifies_neither(signed: Path, one_signing_key: dict[str, bytes]) -> None:  # noqa: F811
    msg = (signed / MANIFEST_FILENAME).read_bytes()
    sigs = {alg: base64.b64decode(v) for alg, v in _doc(signed)["signatures"].items()}
    keys = public_keys_from_seeds(one_signing_key)
    other = CONTEXT[:-1] + bytes([CONTEXT[-1] ^ 0x01])
    assert slh_dsa.verify(keys[SLH_DSA], msg, sigs[SLH_DSA], CONTEXT)
    assert not slh_dsa.verify(keys[SLH_DSA], msg, sigs[SLH_DSA], other)
    public = MLDSA87PrivateKey.from_seed_bytes(one_signing_key[ML_DSA]).public_key()
    public.verify(sigs[ML_DSA], msg, context=CONTEXT)
    with pytest.raises(InvalidSignature):
        public.verify(sigs[ML_DSA], msg, context=other)


def test_a_key_id_of_other_keys_fails_with_valid_signatures(signed: Path) -> None:
    doc = _doc(signed)
    doc["key_id"] = "f" * 64
    _put(signed, doc)
    result = verify_model(signed)
    assert result.error_kind == "bad_signature" and "key id" in (result.error_detail or "")


def _swap(doc: dict) -> None:
    s = doc["signatures"]
    s[ML_DSA], s[SLH_DSA] = s[SLH_DSA], s[ML_DSA]


def _stray_bits(b64: str) -> str:
    """The same bytes with nonzero unused bits before the padding: decodable, not canonical."""
    i = len(b64.rstrip("=")) - 1
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    return b64[:i] + alphabet[alphabet.index(b64[i]) ^ 0x01] + b64[i + 1 :]


def _drop(alg: str):
    return lambda doc: doc["signatures"].pop(alg)


BAD_SIGNATURE_FILES = {
    "the two signatures exchanged": _swap,
    "the ML-DSA-87 signature missing": _drop(ML_DSA),
    "the SLH-DSA signature missing": _drop(SLH_DSA),
    "a third algorithm": lambda d: d["signatures"].__setitem__("Ed25519", "AAAA"),
    "an extra field": lambda d: d.__setitem__("note", "x"),
    "no profile": lambda d: d.__delitem__("profile"),
    "a weaker profile": lambda d: d.__setitem__("profile", "ml-dsa-65"),
    "the v1 schema": lambda d: d.__setitem__("schema", "mind-mem/model-signature/v1"),
    "upper-case hex": lambda d: d.__setitem__("manifest_sha256", d["manifest_sha256"].upper()),
    "base64 with a space": lambda d: d["signatures"].__setitem__(ML_DSA, " " + d["signatures"][ML_DSA]),
    "base64 with stray bits before the padding": lambda d: d["signatures"].__setitem__(ML_DSA, _stray_bits(d["signatures"][ML_DSA])),
    "base64 without padding": lambda d: d["signatures"].__setitem__(ML_DSA, d["signatures"][ML_DSA].rstrip("=")),
    "a signature one byte short": lambda d: d["signatures"].__setitem__(
        SLH_DSA, base64.b64encode(base64.b64decode(d["signatures"][SLH_DSA])[:-1]).decode()
    ),
    "signatures as a list": lambda d: d.__setitem__("signatures", list(d["signatures"].values())),
}


@pytest.mark.parametrize("change", list(BAD_SIGNATURE_FILES), ids=list(BAD_SIGNATURE_FILES))
def test_a_malformed_signature_file_is_bad_format(signed: Path, change: str) -> None:
    doc = _doc(signed)
    BAD_SIGNATURE_FILES[change](doc)
    _put(signed, doc)
    result = verify_model(signed)
    assert not result.passed and result.error_kind == "bad_format"


@pytest.mark.parametrize("name", [SIGNATURE_FILENAME, PUBKEY_FILENAME])
@pytest.mark.parametrize("keep", [0, 1, 0.5, -1])
def test_a_truncated_file_is_bad_format(signed: Path, name: str, keep: float) -> None:
    data = (signed / name).read_bytes()
    cut = int(len(data) * keep) if isinstance(keep, float) else (keep if keep >= 0 else len(data) - 2)
    (signed / name).write_bytes(data[:cut])
    result = verify_model(signed)
    assert not result.passed and result.error_kind == "bad_format"


def test_a_truncated_manifest_is_a_mismatch(signed: Path) -> None:
    path = signed / MANIFEST_FILENAME
    path.write_bytes(path.read_bytes()[:-5])
    assert verify_model(signed).error_kind == "manifest_mismatch"


@pytest.mark.parametrize("name", [SIGNATURE_FILENAME, PUBKEY_FILENAME])
def test_a_duplicate_key_is_bad_format(signed: Path, name: str) -> None:
    text = (signed / name).read_text(encoding="utf-8")
    doubled = text.replace('{"', '{"schema":"x","', 1)  # the schema key now appears twice
    (signed / name).write_text(doubled, encoding="utf-8")
    result = verify_model(signed)
    assert result.error_kind == "bad_format" and "duplicate" in (result.error_detail or "")


@pytest.mark.parametrize("name", [SIGNATURE_FILENAME, PUBKEY_FILENAME])
def test_a_file_over_the_limit_is_refused_before_it_is_parsed(signed: Path, name: str) -> None:
    (signed / name).write_bytes(b" " * (SIZE_LIMIT + 1))
    result = verify_model(signed)
    assert result.error_kind == "bad_format" and "over the limit" in (result.error_detail or "")


def test_a_manifest_that_is_not_utf8_is_bad_format(signed: Path) -> None:
    (signed / MANIFEST_FILENAME).write_bytes(b"\xff\xfe  a\n")
    assert verify_model(signed).error_kind == "bad_format"


def test_a_public_key_file_of_another_profile_is_bad_format(signed: Path) -> None:
    doc = _doc(signed, PUBKEY_FILENAME)
    doc["profile"] = "ed25519"
    _put(signed, doc, PUBKEY_FILENAME)
    assert verify_model(signed).error_kind == "bad_format"


def test_a_public_key_file_of_another_schema_is_bad_format(signed: Path) -> None:
    doc = _doc(signed, PUBKEY_FILENAME)
    doc["schema"] = "mind-mem/model-public-key/v1"
    _put(signed, doc, PUBKEY_FILENAME)
    assert verify_model(signed).error_kind == "bad_format"


@pytest.mark.parametrize("junk", [b"", b"null", b"[]", b"\xff" * 40, b'{"schema": 1}'])
def test_junk_pinned_keys_are_bad_format(signed: Path, junk: bytes) -> None:
    assert verify_model(signed, public_key=junk).error_kind == "bad_format"
