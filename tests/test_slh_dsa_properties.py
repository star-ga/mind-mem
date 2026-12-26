# Copyright 2026 STARGA, Inc.
"""SLH-DSA-SHAKE-256s refuses every changed input: one bit of the message, each part of the signature, the key, the context."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mind_mem import slh_dsa
from mind_mem.slh_dsa import _sign

VECTORS = json.loads((Path(__file__).resolve().parent / "fixtures" / "acvp_slh_dsa_shake_256s.json").read_text(encoding="utf-8"))
VALID = next(c for c in VECTORS["sigVer"] if c["testPassed"] and c["context"])
PK, MSG, SIG, CTX = (bytes.fromhex(VALID[k]) for k in ("pk", "message", "signature", "context"))
N = 32


def _flip(data: bytes, index: int) -> bytes:
    changed = bytearray(data)
    changed[index] ^= 0x01
    return bytes(changed)


def test_the_valid_vector_verifies() -> None:
    assert slh_dsa.verify(PK, MSG, SIG, CTX)


# Offsets into the signature: R, the first and last FORS bytes, each hypertree layer, the last byte.
_FORS_END = N + _sign.FORS_SIG_BYTES
_SIG_OFFSETS = [0, N - 1, N, _FORS_END - 1] + [_FORS_END + j * _sign.XMSS_SIG_BYTES for j in range(8)] + [len(SIG) - 1]


@pytest.mark.parametrize("offset", _SIG_OFFSETS)
def test_one_flipped_bit_of_the_signature_is_refused(offset: int) -> None:
    assert not slh_dsa.verify(PK, MSG, _flip(SIG, offset), CTX)


@pytest.mark.parametrize("offset", [0, N - 1, N, 2 * N - 1])
def test_one_flipped_bit_of_the_public_key_is_refused(offset: int) -> None:
    assert not slh_dsa.verify(_flip(PK, offset), MSG, SIG, CTX)


def test_one_flipped_bit_of_the_message_or_the_context_is_refused() -> None:
    assert not slh_dsa.verify(PK, _flip(MSG, 0), SIG, CTX)
    assert not slh_dsa.verify(PK, MSG, SIG, _flip(CTX, 0))
    assert not slh_dsa.verify(PK, MSG, SIG, CTX + b"\x00") and not slh_dsa.verify(PK, MSG, SIG, b"")


def test_a_signature_or_a_key_of_another_length_is_refused_not_raised() -> None:
    assert not slh_dsa.verify(PK, MSG, SIG[:-1], CTX) and not slh_dsa.verify(PK, MSG, SIG + b"\x00", CTX)
    assert not slh_dsa.verify(PK[:-1], MSG, SIG, CTX) and not slh_dsa.verify(PK, MSG, b"", CTX)


def test_a_context_longer_than_255_bytes_is_refused() -> None:
    assert not slh_dsa.verify(PK, MSG, SIG, bytes(256))
    with pytest.raises(ValueError, match="255"):
        slh_dsa.sign(bytes(slh_dsa.SK_BYTES), MSG, bytes(256))


def test_keys_and_seeds_of_another_length_are_refused() -> None:
    with pytest.raises(ValueError):
        slh_dsa.keygen_from_seeds(bytes(slh_dsa.SEED_BYTES - 1))
    with pytest.raises(ValueError):
        slh_dsa.sign(bytes(slh_dsa.SK_BYTES - 1), MSG, CTX)
