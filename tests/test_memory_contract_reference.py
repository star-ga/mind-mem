"""Memory contract v1, U.1: the shared parity corpus and its frozen goldens.

The double-precision reference in ``scripts/memory_contract_reference.py``
produced the goldens once. These tests pin them: the reference must reproduce
them exactly, the files may not change silently, and the corpus must keep
exercising the cases the comparator exists for.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import memory_contract_reference as ref  # noqa: E402

#: Frozen. A new contract version gets a new fixture directory, never an edit here.
CORPUS_SHA256 = "75bce457a43eac01267b0782bbb194c8ad50bb8e61708a1fd0e58b914c181761"
GOLDENS_SHA256 = "68218152c795190e74c7741cd9e51808bacd054ec411e0c029c3abd9bcde0cad"


def _corpus() -> dict:
    return json.loads(ref.CORPUS.read_text(encoding="utf-8"))


def _gold() -> dict:
    return json.loads(ref.GOLDENS.read_text(encoding="utf-8"))


def test_reference_reproduces_every_golden() -> None:
    assert ref.main(["--check"]) == 0


def test_corpus_and_goldens_are_frozen() -> None:
    assert hashlib.sha256(ref.CORPUS.read_bytes()).hexdigest() == CORPUS_SHA256
    assert hashlib.sha256(ref.GOLDENS.read_bytes()).hexdigest() == GOLDENS_SHA256
    assert _gold()["corpus_sha256"] == CORPUS_SHA256


def test_goldens_name_every_block_and_query() -> None:
    corpus, gold = _corpus(), _gold()
    assert sorted(gold["blocks"]) == sorted(b["id"] for b in corpus["blocks"])
    assert sorted(gold["topk"]) == sorted(q["name"] for q in corpus["queries"])
    for name, ids in gold["topk"].items():
        assert gold["topk_sha256"][name] == ref.sha256(ids)


def test_inverting_the_tie_break_turns_the_reference_red(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ref, "order_key", lambda pair: (-pair[0], -pair[1]))
    assert ref.main(["--check"]) == 1


def test_filtering_after_admission_turns_the_reference_red(monkeypatch: pytest.MonkeyPatch) -> None:
    def filter_after(corpus: dict, query: dict) -> list[int]:
        rule = corpus["filters"][query["filter"]]
        scored = sorted(((ref.cosine(query["vector"], b["vector"]), b) for b in corpus["blocks"]), key=lambda p: (-p[0], p[1]["vector_id"]))
        return [b["vector_id"] for _, b in scored[: query["k"]] if ref.admitted(b, rule)]

    monkeypatch.setattr(ref, "top_k", filter_after)
    assert ref.main(["--check"]) == 1


def test_changing_one_edge_provenance_changes_the_adjacency_hash() -> None:
    corpus = _corpus()
    edited = copy.deepcopy(corpus)
    edited["edges"][0]["provenance"] = "D-20261024-005"
    assert ref.sha256(ref.adjacency_rows(edited["edges"])) != _gold()["adjacency_sha256"]


def test_corpus_exercises_exact_ties_near_ties_and_filtering() -> None:
    corpus = _corpus()
    by_id = {b["vector_id"]: b for b in corpus["blocks"]}
    queries = {q["name"]: q for q in corpus["queries"]}
    # Exact ties: three identical vectors under three ids.
    assert by_id[1]["vector"] == by_id[2]["vector"] == by_id[3]["vector"]
    # Near ties: two distinct scores that agree to four decimals.
    near = queries["near-ties"]["vector"]
    s9, s10 = ref.cosine(near, by_id[9]["vector"]), ref.cosine(near, by_id[10]["vector"])
    assert s9 != s10 and round(s9, 4) == round(s10, 4)
    # Filter before admission: the best raw match for this query is filtered out.
    w = queries["filter-before-admission"]
    best = max(corpus["blocks"], key=lambda b: (ref.cosine(w["vector"], b["vector"]), -b["vector_id"]))
    assert not ref.admitted(best, corpus["filters"][w["filter"]])


def test_every_value_is_an_exact_f32_and_ids_are_u64() -> None:
    corpus = _corpus()
    ref.validate(corpus)
    bad = copy.deepcopy(corpus)
    bad["blocks"][0]["vector"][0] = 0.1  # not representable as f32
    with pytest.raises(ValueError, match="f32"):
        ref.validate(bad)
    bad = copy.deepcopy(corpus)
    bad["blocks"][1]["vector_id"] = bad["blocks"][0]["vector_id"]
    with pytest.raises(ValueError, match="repeats"):
        ref.validate(bad)
    bad = copy.deepcopy(corpus)
    bad["blocks"][0]["vector_id"] = 2**64
    with pytest.raises(ValueError, match="u64"):
        ref.validate(bad)


def test_reference_does_not_import_the_package() -> None:
    source = (ROOT / "scripts" / "memory_contract_reference.py").read_text(encoding="utf-8")
    assert "mind_mem" not in source.replace("from ``mind_mem``", "")
