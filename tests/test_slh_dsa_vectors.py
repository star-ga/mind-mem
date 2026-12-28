# Copyright 2026 STARGA, Inc.
"""SLH-DSA-SHAKE-256s against the published NIST ACVP vectors (FIPS 205, pure mode with a context).

The fixture holds only the SHAKE-256s groups of the pure external interface,
cut from the ACVP-Server JSON files named below; the SHA-256 of each full file
is pinned here. A signature is long, so the expected signatures of sigGen are
kept as their SHA-256. One signature runs in the default run; the others are
marked stress, because a signature in plain Python takes seconds.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mind_mem import slh_dsa
from mind_mem.slh_dsa import _core, _sign

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "acvp_slh_dsa_shake_256s.json"
SOURCE = "NIST ACVP-Server, commit 3adf0837732eab0f801b387692b2db2166687208, folder gen-val/json-files"
FILE_SHA256 = {
    "SLH-DSA-keyGen-FIPS205/prompt.json": "20a6614abc77fb6e9a6046727e07eddcd1d49bfad6d9b2cd6b8f01b5e05c2dc6",
    "SLH-DSA-keyGen-FIPS205/expectedResults.json": "d3f5ba0b5e729b1dfe7907ef8fd600b6318e98c2879baec73dbad8c1e55ad092",
    "SLH-DSA-sigGen-FIPS205/prompt.json": "b261941fdb250fa3f8613a1109b344d40fc96907afc327b0517780b387d4ed8a",
    "SLH-DSA-sigGen-FIPS205/expectedResults.json": "4e0954ddcb751fd081ac46dcf96333cffb628ac6d1fcf1302804cd685b5cdeaf",
    "SLH-DSA-sigVer-FIPS205/prompt.json": "42c00dcb860901b310ab6b3b3e25c6cb18d473306cb6a173a8675e93c88245ad",
    "SLH-DSA-sigVer-FIPS205/expectedResults.json": "f7a5744806df55bd603fbefc637f438756246f963cd5160c5596ec3c7919d3fe",
    "SLH-DSA-sigVer-FIPS205/internalProjection.json": "fc63f0985992bad1e68d24a74b3eec2b82199b4a94b06ba7195b61c44ec092d0",
}
VECTORS = json.loads(FIXTURE.read_text(encoding="utf-8"))
_x = bytes.fromhex


def test_the_fixture_names_its_source_and_the_files_it_was_cut_from() -> None:
    assert VECTORS["source"] == SOURCE and VECTORS["parameter_set"] == "SLH-DSA-SHAKE-256s"
    assert VECTORS["files"] == FILE_SHA256
    assert (len(VECTORS["keyGen"]), len(VECTORS["sigGen"]), len(VECTORS["sigVer"])) == (10, 14, 14)


def test_the_parameter_set_has_the_sizes_of_table_2() -> None:
    assert (_core.N, _core.H_FULL, _core.D, _core.HP, _core.A, _core.K, _core.LG_W, _core.M) == (32, 64, 8, 8, 14, 22, 4, 47)
    assert (_core.LEN1, _core.LEN2, _core.LEN) == (64, 3, 67)
    assert (slh_dsa.PK_BYTES, slh_dsa.SK_BYTES, slh_dsa.SIG_BYTES) == (64, 128, 29792)
    # Algorithm 19: the digest splits into md, the tree index and the leaf index, and uses all m bytes.
    assert (_sign.MD_BYTES, _sign.TREE_BYTES, _sign.LEAF_BYTES) == (39, 7, 1) and _sign.MD_BYTES + _sign.TREE_BYTES + 1 == _core.M


@pytest.mark.parametrize("case", VECTORS["keyGen"], ids=lambda c: f"tc{c['tcId']}")
def test_keygen_matches_the_vector(case: dict) -> None:
    sk, pk = slh_dsa.keygen_from_seeds(_x(case["skSeed"] + case["skPrf"] + case["pkSeed"]))
    assert (sk.hex(), pk.hex()) == (case["sk"].lower(), case["pk"].lower())


@pytest.mark.parametrize("case", VECTORS["sigVer"], ids=lambda c: f"tc{c['tcId']}")
def test_verify_matches_the_vector(case: dict) -> None:
    got = slh_dsa.verify(_x(case["pk"]), _x(case["message"]), _x(case["signature"]), _x(case["context"]))
    assert got is case["testPassed"], case["reason"]


def _signed(case: dict) -> bytes:
    sk, msg, ctx = _x(case["sk"]), _x(case["message"]), _x(case["context"])
    if case["deterministic"]:
        return slh_dsa._sign_deterministic(sk, msg, ctx)
    return slh_dsa._sign_with_randomness(sk, msg, ctx, _x(case["additionalRandomness"]))


_FIRST = VECTORS["sigGen"][0]


def test_one_signature_matches_its_vector_in_the_default_run() -> None:
    assert _FIRST["deterministic"]
    sig = _signed(_FIRST)
    assert hashlib.sha256(sig).hexdigest() == _FIRST["signature_sha256"]
    assert slh_dsa.verify(_x(_FIRST["sk"])[64:], _x(_FIRST["message"]), sig, _x(_FIRST["context"]))


@pytest.mark.stress
@pytest.mark.parametrize("case", VECTORS["sigGen"][1:], ids=lambda c: f"tc{c['tcId']}")
def test_every_other_signature_matches_its_vector(case: dict) -> None:
    assert hashlib.sha256(_signed(case)).hexdigest() == case["signature_sha256"]


@pytest.mark.stress
def test_a_hedged_signature_of_a_new_key_verifies_and_differs_each_time() -> None:
    sk, pk = slh_dsa.keygen()
    one, two = slh_dsa.sign(sk, b"manifest", b"ctx"), slh_dsa.sign(sk, b"manifest", b"ctx")
    assert one != two and slh_dsa.verify(pk, b"manifest", one, b"ctx") and slh_dsa.verify(pk, b"manifest", two, b"ctx")
