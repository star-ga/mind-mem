# Copyright 2026 STARGA, Inc.
"""SLH-DSA-SHAKE-256s (FIPS 205), pure mode with a context string, in plain Python.

Written from the text of FIPS 205 with ``hashlib`` only, because the
``cryptography`` library has no SLH-DSA. When a release of it does, this
package is replaced by one function. The code is not constant-time and it is
slow: signing belongs on a machine that the signer controls.

    sk, pk = keygen()
    sig = sign(sk, message, context)
    assert verify(pk, message, sig, context)
"""

from __future__ import annotations

import os

from ._core import PK_BYTES, SIG_BYTES, SK_BYTES, N
from ._sign import keygen_internal, sign_internal, verify_internal

__all__ = ["PK_BYTES", "SEED_BYTES", "SIG_BYTES", "SK_BYTES", "keygen", "keygen_from_seeds", "sign", "verify"]

#: The three seeds SK.seed, SK.prf and PK.seed, as one string.
SEED_BYTES = 3 * N


def keygen_from_seeds(seeds: bytes) -> tuple[bytes, bytes]:
    """(secret key, public key) from SK.seed || SK.prf || PK.seed (Algorithm 18)."""
    if len(seeds) != SEED_BYTES:
        raise ValueError(f"SLH-DSA seeds must be {SEED_BYTES} bytes")
    return keygen_internal(seeds[:N], seeds[N : 2 * N], seeds[2 * N :])


def keygen() -> tuple[bytes, bytes]:  # Algorithm 21
    return keygen_from_seeds(os.urandom(SEED_BYTES))


def _pure_message(msg: bytes, ctx: bytes) -> bytes:
    """M' of Algorithms 22 and 24: domain byte 0 (pure), the context length, the context, M."""
    if len(ctx) > 255:
        raise ValueError("the SLH-DSA context string is at most 255 bytes")
    return bytes([0, len(ctx)]) + ctx + msg


def sign(sk: bytes, msg: bytes, ctx: bytes) -> bytes:  # Algorithm 22, hedged
    if len(sk) != SK_BYTES:
        raise ValueError(f"an SLH-DSA secret key is {SK_BYTES} bytes")
    return sign_internal(_pure_message(msg, ctx), sk, os.urandom(N))


def _sign_deterministic(sk: bytes, msg: bytes, ctx: bytes) -> bytes:
    """The deterministic variant (opt_rand = PK.seed), for the published vectors only."""
    return sign_internal(_pure_message(msg, ctx), sk, sk[2 * N : 3 * N])


def _sign_with_randomness(sk: bytes, msg: bytes, ctx: bytes, addrnd: bytes) -> bytes:
    """The hedged variant with given randomness, for the published vectors only."""
    return sign_internal(_pure_message(msg, ctx), sk, addrnd)


def verify(pk: bytes, msg: bytes, sig: bytes, ctx: bytes) -> bool:  # Algorithm 24
    if len(ctx) > 255 or len(pk) != PK_BYTES:
        return False
    return verify_internal(_pure_message(msg, ctx), sig, pk)
