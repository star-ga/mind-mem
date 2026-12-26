# Copyright 2026 STARGA, Inc.
"""ML-DSA-87, as the signer uses it, against the published NIST ACVP vectors (FIPS 204).

The fixture holds the ML-DSA-87 groups of keyGen and of sigVer in pure mode
with a context, cut from the ACVP-Server JSON files named below; the SHA-256
of each full file is pinned here. The library loads a key only from its
32-byte seed, so keyGen checks the public key. Signing with ML-DSA-87 is the
work of the library, which signs hedged only: there is no sigGen check here,
and no signer written for the test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PrivateKey, MLDSA87PublicKey

from mind_mem.model_signature_files import ML_DSA, PUBLIC_KEY_BYTES, SIGNATURE_BYTES

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "acvp_ml_dsa_87.json"
SOURCE = "NIST ACVP-Server, commit 3adf0837732eab0f801b387692b2db2166687208, folder gen-val/json-files"
FILE_SHA256 = {
    "ML-DSA-keyGen-FIPS204/expectedResults.json": "2de20e48f07d0e3895b84197917f564504670f17c368a36eae1eed4bc20dbf85",
    "ML-DSA-keyGen-FIPS204/prompt.json": "e452891e6849605ece0dedaf0d4cd216cda283abd950d7503921e7b46a3f7953",
    "ML-DSA-sigVer-FIPS204/expectedResults.json": "09404115e6ae01df4d7da39d26923f5e7d0f4f4aa8337968e06151ec322e4013",
    "ML-DSA-sigVer-FIPS204/internalProjection.json": "4854f7925098fab1a5d934ad9d18c7173588257fded326749977630d5fe9173a",
    "ML-DSA-sigVer-FIPS204/prompt.json": "c079f98addbde09bb8a577fa37683fa592a32e82ea116f1de21c91eda8c8c9bb",
}
VECTORS = json.loads(FIXTURE.read_text(encoding="utf-8"))
_x = bytes.fromhex


def test_the_fixture_names_its_source_and_the_files_it_was_cut_from() -> None:
    assert VECTORS["source"] == SOURCE and VECTORS["parameter_set"] == ML_DSA
    assert VECTORS["files"] == FILE_SHA256
    assert (len(VECTORS["keyGen"]), len(VECTORS["sigVer"])) == (25, 15)
    assert sum(c["testPassed"] for c in VECTORS["sigVer"]) == 3  # and 12 changed ones


def test_the_sizes_are_those_of_fips_204() -> None:
    case = VECTORS["sigVer"][0]
    assert len(_x(case["pk"])) == PUBLIC_KEY_BYTES[ML_DSA] == 2592
    assert SIGNATURE_BYTES[ML_DSA] == 4627


@pytest.mark.parametrize("case", VECTORS["keyGen"], ids=lambda c: f"tc{c['tcId']}")
def test_keygen_from_the_seed_matches_the_vector(case: dict) -> None:
    public = MLDSA87PrivateKey.from_seed_bytes(_x(case["seed"])).public_key().public_bytes_raw()
    assert public.hex() == case["pk"].lower()


@pytest.mark.parametrize("case", VECTORS["sigVer"], ids=lambda c: f"tc{c['tcId']}")
def test_verify_matches_the_vector(case: dict) -> None:
    key = MLDSA87PublicKey.from_public_bytes(_x(case["pk"]))
    try:
        key.verify(_x(case["signature"]), _x(case["message"]), context=_x(case["context"]))
        got = True
    except InvalidSignature:
        got = False
    assert got is case["testPassed"], case["reason"]
