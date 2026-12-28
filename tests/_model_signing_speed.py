"""One fixed key pair for the signing door tests, and each SLH-DSA signature made once.

The SLH-DSA signature is plain Python and takes seconds. The door tests sign
the same small checkpoint again and again, so the ``one_signing_key`` fixture
gives them one key pair and keeps each signature that was really made: a
repeated message costs nothing. Every signature is a real one and every
verification runs in full; only the repeated work is saved.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

import pytest

from mind_mem import model_signing, model_signing_doors, slh_dsa
from mind_mem.model_signature_files import ML_DSA, SLH_DSA

SEEDS = {ML_DSA: bytes(range(32)), SLH_DSA: bytes(range(96))}
_MADE: dict[tuple[bytes, bytes, bytes], bytes] = {}
_KEYS: dict[bytes, tuple[bytes, bytes]] = {}


def make_tiny_checkpoint(root: Path) -> Path:
    """The two-file checkpoint every door test signs: the same bytes, so one signature serves them all."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text('{"model_type":"qwen3","base_model":"Qwen/Qwen3-8B"}', encoding="utf-8")
    body = b'{"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}'
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(body)) + body + b"\x00" * 8)
    return root


@pytest.fixture
def one_signing_key(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, bytes]]:
    real_sign, real_keygen = slh_dsa.sign, slh_dsa.keygen_from_seeds

    def made_once(sk: bytes, msg: bytes, ctx: bytes) -> bytes:
        if (sk, msg, ctx) not in _MADE:
            _MADE[(sk, msg, ctx)] = real_sign(sk, msg, ctx)
        return _MADE[(sk, msg, ctx)]

    def keys_once(seeds: bytes) -> tuple[bytes, bytes]:
        if seeds not in _KEYS:
            _KEYS[seeds] = real_keygen(seeds)
        return _KEYS[seeds]

    monkeypatch.setattr(slh_dsa, "sign", made_once)
    monkeypatch.setattr(slh_dsa, "keygen_from_seeds", keys_once)
    monkeypatch.setattr(model_signing, "generate_seeds", lambda: dict(SEEDS))
    monkeypatch.setattr(model_signing_doors, "generate_seeds", lambda: dict(SEEDS))
    yield dict(SEEDS)
