# Copyright 2026 STARGA, Inc.
"""Opt-in A/B arm: time order for every question type (default off).

The default packer puts hits in time order only for temporal questions. The arm
(``evidence_time_order = "all"``) puts every packed set in time order *after*
selection, so it changes the order of the context and never which hits are in
it. With the arm absent, every packed context stays byte-identical to the base
commit ``c194bdad`` (hashes below were computed there, not in this tree).
"""

from __future__ import annotations

import hashlib
import re

import pytest

from mind_mem.evidence_packer import pack_evidence

_ARM = "evidence_time_order"


def _hit(excerpt: str, dia: str, speaker: str = "Emma", score: float = 1.0) -> dict:
    return {"excerpt": excerpt, "score": score, "speaker": speaker, "DiaID": dia, "Date": "2024-01-0" + dia[1]}


#: Score-descending, deliberately out of time order.
HITS = [
    _hit("Emma adopted a cat named Miso. Statement: Emma has a cat", "D3:4", score=9.0),
    _hit("Noah moved to Lisbon in spring.", "D1:2", "Noah", 8.0),
    _hit("Emma said she never liked dogs.", "D2:7", score=7.0),
    _hit("Noah started a pottery class.", "D1:9", "Noah", 6.0),
]
CASES = [("single-hop", ""), ("temporal", ""), ("multi-hop", ""), ("adversarial", "Did Emma ever mention dogs?")]

#: sha256 of pack_evidence(HITS, ...) on base commit c194bdad, arm absent.
BASE_GOLDEN = {
    ("chain_of_note", "single-hop", 6000): "f82c95fe425a8be13e1c9d058c31f3e12c834a4578b7b882d76d70167604cee6",
    ("chain_of_note", "single-hop", 230): "100563811230df4f4c1c388e92df5a39bbc2af0e7e787ae6f40e1ee351ea2f70",
    ("chain_of_note", "temporal", 6000): "a5fb7ca7c95679b39c78ef8fcf79847833394d02eca26cced86c2eedccd2aba1",
    ("chain_of_note", "temporal", 230): "b916c53121c0ab6cb8f7eff669d5564fdfe81f92ce3fde0b255c2a6e82a04832",
    ("chain_of_note", "multi-hop", 6000): "f82c95fe425a8be13e1c9d058c31f3e12c834a4578b7b882d76d70167604cee6",
    ("chain_of_note", "multi-hop", 230): "100563811230df4f4c1c388e92df5a39bbc2af0e7e787ae6f40e1ee351ea2f70",
    ("chain_of_note", "adversarial", 6000): "cfe56fc689e9252bcd2ad2c60ecd116907a2eec7801170ab327c4c4ac0633085",
    ("chain_of_note", "adversarial", 230): "8691bc752a7a06f8f182bde9fa9b35a076a5dc149e27e8a406a6c4ce8b86157d",
    ("raw", "single-hop", 6000): "37b305509d265728abbb2ed5cc371824d6d04c16b8ca8a0914b713ea05f0a082",
    ("raw", "single-hop", 230): "44a4de975fb5d7a0a540ae8c4c26f56c4d048f4cb9d6a7636611a0c839a097f9",
    ("raw", "temporal", 6000): "1582b86730da3e190792c50ee85061a71af7c1c3aced148cbe59d0234061775d",
    ("raw", "temporal", 230): "6dd13a9bb1b7bc9d444463c406c0537c80713ba25b04a1c549c3e67699cb8ff4",
    ("raw", "multi-hop", 6000): "37b305509d265728abbb2ed5cc371824d6d04c16b8ca8a0914b713ea05f0a082",
    ("raw", "multi-hop", 230): "44a4de975fb5d7a0a540ae8c4c26f56c4d048f4cb9d6a7636611a0c839a097f9",
    ("raw", "adversarial", 6000): "cfe56fc689e9252bcd2ad2c60ecd116907a2eec7801170ab327c4c4ac0633085",
    ("raw", "adversarial", 230): "8691bc752a7a06f8f182bde9fa9b35a076a5dc149e27e8a406a6c4ce8b86157d",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _dias(text: str) -> list[str]:
    return re.findall(r"D\d+:\d+", text)


def _key(dia: str) -> tuple[int, int]:
    s, t = dia[1:].split(":")
    return int(s), int(t)


@pytest.mark.parametrize("golden_key", sorted(BASE_GOLDEN))
def test_arm_absent_is_byte_identical_to_base(golden_key: tuple[str, str, int]) -> None:
    mode, qtype, max_chars = golden_key
    question = dict(CASES)[qtype]
    out = pack_evidence(HITS, question=question, query_type=qtype, max_chars=max_chars, config={"evidence_packing": mode})
    assert _sha(out) == BASE_GOLDEN[golden_key]


@pytest.mark.parametrize("value", ["category", "", None, "ALL", "yes"])
def test_only_the_exact_value_all_turns_the_arm_on(value: object) -> None:
    for mode in ("chain_of_note", "raw"):
        out = pack_evidence(HITS, query_type="single-hop", config={"evidence_packing": mode, _ARM: value})
        assert _sha(out) == BASE_GOLDEN[(mode, "single-hop", 6000)]


@pytest.mark.parametrize("mode", ["chain_of_note", "raw"])
@pytest.mark.parametrize("qtype,question", CASES)
def test_arm_on_puts_every_packed_set_in_time_order(mode: str, qtype: str, question: str) -> None:
    out = pack_evidence(HITS, question=question, query_type=qtype, config={"evidence_packing": mode, _ARM: "all"})
    dias = _dias(out)
    assert sorted(dias) == sorted(h["DiaID"] for h in HITS)
    if qtype == "adversarial":
        # The verification format keeps its two groups; time order holds inside each group.
        evidence, denial = out.split("DENIAL_EVIDENCE:")
        for part in (evidence, denial):
            assert _dias(part) == sorted(_dias(part), key=_key)
    else:
        assert dias == sorted(dias, key=_key)


@pytest.mark.parametrize("mode", ["chain_of_note", "raw"])
def test_positive_control_arm_changes_a_score_ordered_set(mode: str) -> None:
    off = pack_evidence(HITS, query_type="single-hop", config={"evidence_packing": mode})
    on = pack_evidence(HITS, query_type="single-hop", config={"evidence_packing": mode, _ARM: "all"})
    assert on != off
    assert _dias(off) == ["D3:4", "D1:2", "D2:7", "D1:9"]
    assert _dias(on) == ["D1:2", "D1:9", "D2:7", "D3:4"]


#: Already in time order, with speakers alternating so the multi-hop interleave keeps it.
IN_ORDER = [
    _hit("Noah moved to Lisbon in spring.", "D1:2", "Noah", 8.0),
    _hit("Emma said she never liked dogs.", "D2:7", score=7.0),
    _hit("Noah started a pottery class.", "D2:9", "Noah", 6.0),
    _hit("Emma adopted a cat named Miso.", "D3:4", score=9.0),
]


@pytest.mark.parametrize("mode", ["chain_of_note", "raw"])
@pytest.mark.parametrize("qtype", ["single-hop", "temporal", "multi-hop"])
def test_negative_control_set_already_in_time_order_is_unchanged(mode: str, qtype: str) -> None:
    off = pack_evidence(IN_ORDER, query_type=qtype, config={"evidence_packing": mode})
    on = pack_evidence(IN_ORDER, query_type=qtype, config={"evidence_packing": mode, _ARM: "all"})
    assert _dias(off) == ["D1:2", "D2:7", "D2:9", "D3:4"]
    assert on == off


@pytest.mark.parametrize("mode", ["chain_of_note", "raw"])
@pytest.mark.parametrize("qtype,question", CASES)
def test_order_after_selection_keeps_the_selected_set(mode: str, qtype: str, question: str) -> None:
    # A tight budget: the default packer keeps a prefix of its own order. The arm
    # must keep exactly that set and only reorder it.
    off = pack_evidence(HITS, question=question, query_type=qtype, max_chars=230, config={"evidence_packing": mode})
    on = pack_evidence(HITS, question=question, query_type=qtype, max_chars=230, config={"evidence_packing": mode, _ARM: "all"})
    assert 0 < len(_dias(off)) < len(HITS)
    assert sorted(_dias(on)) == sorted(_dias(off))
