# Copyright 2026 STARGA, Inc.
"""The XOR of a text and its key stream gives the bytes that the loop over single bytes gave.

It is one XOR of two integers. An integer has no zero bytes in front, so a text, a key stream or a result that starts
with zero bytes is where such a XOR can lose length.
"""

from __future__ import annotations

import random

import pytest

from mind_mem import encryption
from mind_mem.encryption import EncryptionManager, _xor_bytes

LENGTHS = (0, 1, 15, 16, 17, 63, 64, 65, 4096, 1024 * 1024 + 3)


def _by_the_byte(data: bytes, keystream: bytes) -> bytes:
    """The reference: the loop that the sealed files up to 5.0.4 were written with."""
    return bytes(a ^ b for a, b in zip(data, keystream, strict=True))


def _bytes(length: int, seed: int, zeros: int = 0) -> bytes:
    head = min(zeros, length)
    return bytes(head) + random.Random(seed).randbytes(length - head)


def _zero_result(length: int) -> tuple[bytes, bytes]:
    """A text and a key stream that agree in their first bytes, so the result starts with zero bytes."""
    data, same = _bytes(length, 1), min(9, length)
    return data, data[:same] + _bytes(length - same, 2)


PAIRS = {
    "random": lambda n: (_bytes(n, 1), _bytes(n, 2)),
    "zeros in front of the text": lambda n: (_bytes(n, 1, zeros=9), _bytes(n, 2)),
    "zeros in front of the key stream": lambda n: (_bytes(n, 1), _bytes(n, 2, zeros=9)),
    "zeros in front of the result": _zero_result,
    "both all zeros": lambda n: (bytes(n), bytes(n)),
    "a result of zeros only": lambda n: (_bytes(n, 1), _bytes(n, 1)),
}


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("pair", PAIRS)
def test_the_output_is_the_one_of_the_loop(pair: str, length: int) -> None:
    data, keystream = PAIRS[pair](length)
    out = _xor_bytes(data, keystream)
    assert type(out) is bytes and len(out) == length
    assert out == _by_the_byte(data, keystream)
    assert _xor_bytes(out, keystream) == data


@pytest.mark.parametrize(("data", "keystream"), [(b"abc", b"ab"), (b"ab", b"abc"), (b"", b"a"), (b"a", b"")])
def test_unequal_lengths_refuse(data: bytes, keystream: bytes) -> None:
    with pytest.raises(ValueError, match="bytes for"):
        _xor_bytes(data, keystream)


def test_what_one_xor_seals_the_other_opens(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No byte on disk changes: the same nonce gives the same record, and each opens the record of the other."""
    manager = EncryptionManager(str(tmp_path), "a-passphrase-for-the-xor")
    text = bytes(5) + "a sealed text \u00e9\n".encode() * 400
    monkeypatch.setattr(encryption.os, "urandom", lambda n: bytes(range(n)))
    now = manager.encrypt(text)
    with monkeypatch.context() as patch:
        patch.setattr(encryption, "_xor_bytes", _by_the_byte)
        before = manager.encrypt(text)
        assert manager.decrypt(now) == text
    assert now == before
    assert manager.decrypt(before) == text
