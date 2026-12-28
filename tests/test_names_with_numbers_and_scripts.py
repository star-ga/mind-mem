"""A number and a single letter tell two things apart, in every script; a text that says the same thing twice stays one."""

from __future__ import annotations

from pathlib import Path

import pytest

from mind_mem._recall_tokenization import tokenize
from mind_mem.dedup import layer_cosine_dedup, layer_vector_cosine_dedup

NAMED = [
    ("Phase 2 gateway status is green", "Phase 3 gateway status is green"),
    ("Node 3 runs the gateway and the queue for the whole team", "Node 4 runs the gateway and the queue for the whole team"),
    ("Plan A keeps the database on the first host", "Plan B keeps the database on the first host"),
    ("Release 5.0.7 ships the viewer and the bench", "Release 5.0.8 ships the viewer and the bench"),
    ("Release 5.0.5 ships the viewer and the bench", "Release 5.0.1 ships the viewer and the bench"),
    ("Фаза 2 шлюза готова к выпуску", "Фаза 3 шлюза готова к выпуску"),
    ("Этап А проекта закрыт", "Этап Б проекта закрыт"),
    ("Φάση 2 της πύλης είναι έτοιμη", "Φάση 3 της πύλης είναι έτοιμη"),
    ("المرحلة ٢ من البوابة جاهزة", "المرحلة ٣ من البوابة جاهزة"),
    ("गेटवे चरण २ तैयार है", "गेटवे चरण ३ तैयार है"),
    ("网关第2阶段已经完成部署", "网关第3阶段已经完成部署"),
]
SAME = [
    ("Phase 2 gateway status is green", "The Phase 2 gateway status is green"),
    ("We use PostgreSQL 16 for the store", "We use PostgreSQL 16 for the store."),
    ("Фаза 2 шлюза готова к выпуску", "фаза 2 шлюза готова к выпуску!"),
    ("Мы храним решения в базе данных", "Мы храним решения в базе данных."),
    ("网关第2阶段已经完成部署", "网关第2阶段已经完成部署。"),
    (
        "Decided on 2026-01-02 to keep the queue in Redis for the gateway",
        "Decided on 2026-01-03 to keep the queue in Redis for the gateway",
    ),
]
DIFFERENT = [
    ("Мы храним решения в базе", "Команда едет в отпуск летом"),
    ("数据库使用主从复制", "团队夏天去海边度假"),
]


def _kept(one: str, other: str) -> int:
    return len(layer_cosine_dedup([{"_id": "D-1", "score": 2, "excerpt": one}, {"_id": "D-2", "score": 1, "excerpt": other}]))


@pytest.mark.parametrize(("one", "other"), NAMED + DIFFERENT)
def test_two_things_stay_two_results(one: str, other: str) -> None:
    assert _kept(one, other) == 2


@pytest.mark.parametrize(("one", "other"), SAME)
def test_one_thing_said_twice_is_one_result(one: str, other: str) -> None:
    assert _kept(one, other) == 1


def test_the_vector_layer_tells_numbered_names_apart(monkeypatch, tmp_path) -> None:
    from mind_mem import recall_vector

    class Alike:
        def __init__(self, config=None) -> None: ...

        def embed(self, texts):
            return [[1.0, 0.0] for _text in texts]

        def cosine_similarity(self, one, other) -> float:
            return 1.0

    monkeypatch.setattr(recall_vector, "VectorBackend", Alike)
    rows = [{"excerpt": text} for text in ("Phase 2 is green", "Phase 3 is green", "phase 2 is green")]
    assert layer_vector_cosine_dedup(rows, workspace=str(tmp_path)) == rows[:2]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Phase 2 don't project's a_b _ x", ["Phase", "2", "don", "project", "a_b", "x"]),
        ("naïve l'homme don\u2019t", ["naïve", "l", "homme", "don"]),
        ("हिन्दी में काम", ["हिन्दी", "में", "काम"]),
        ("数据库PostgreSQL 库", ["数据", "据库", "PostgreSQL", "库"]),
    ],
)
def test_the_words_of_a_text(text: str, expected: list[str]) -> None:
    from mind_mem.word_split import words

    assert words(text) == expected


def test_the_recall_tokenizer_keeps_numbers_and_other_scripts() -> None:
    assert tokenize("Phase 2") == ["phase", "2"]
    assert tokenize("Фаза 2 шлюза") == ["фаза", "2", "шлюза"]
    assert tokenize("the a an is") == []


def test_a_block_id_a_date_and_an_article_name_nothing() -> None:
    from mind_mem.word_split import name_words

    assert name_words("[D-20260101-001] decided on 2026-01-02 10:30 by a team, A good plan", frozenset("a")) == frozenset()
    assert name_words("Plan A, node 3b", frozenset("a")) == {"A", "3b"}


def test_only_a_name_on_each_side_sets_two_texts_apart() -> None:
    from mind_mem.word_split import named_apart

    assert named_apart(frozenset("2"), frozenset("3"))
    assert not named_apart(frozenset("2"), frozenset())
    assert not named_apart(frozenset("2"), frozenset("23"))


def _workspace(root: Path, texts: list[str]) -> str:
    from mind_mem.init_workspace import init

    init(str(root))
    head = "Date: 2026-01-01\nStatus: active\nStatement:"
    body = "".join(f"[D-20260101-{n:03d}]\n{head} {text}\n\n---\n\n" for n, text in enumerate(texts, 1))
    (root / "decisions" / "DECISIONS.md").write_text(body, encoding="utf-8")
    return str(root)


UNSPACED = {
    "数据库使用主从复制保证可用": "主从复制",
    "网关第2阶段已经完成部署": "第2阶段",
    "データベースは毎晩バックアップします": "バックアップ",
    "ระบบสำรองข้อมูลทุกคืน": "สำรองข้อมูล",
}


@pytest.mark.parametrize("leg", ["scan", "sqlite", "hybrid", "tool"])
def test_a_part_of_a_sentence_without_spaces_is_found(tmp_path: Path, leg: str) -> None:
    import json

    from mind_mem.hybrid_recall import HybridBackend
    from mind_mem.mcp.infra.workspace import use_workspace
    from mind_mem.mcp.tools.recall import recall as tool
    from mind_mem.recall import recall
    from mind_mem.sqlite_index import build_index, query_index

    ws = _workspace(tmp_path, [*UNSPACED, "The gateway keeps its queue in Redis"])
    if leg != "scan":
        build_index(ws)

    def ask(question: str) -> list[dict]:
        if leg == "tool":
            with use_workspace(ws):
                return json.loads(tool(question, limit=3))["results"]
        return {"scan": recall, "sqlite": query_index, "hybrid": lambda w, q, limit: HybridBackend({}).search(q, w, limit=limit)}[leg](
            ws, question, limit=3
        )

    found = [str((ask(part) or [{"_id": ""}])[0]["_id"]) for part in UNSPACED.values()]
    assert found == [f"D-20260101-{n:03d}" for n in range(1, len(UNSPACED) + 1)]


def test_the_digit_of_a_date_has_the_year_as_neighbour() -> None:
    from mind_mem.lone_digits import digit_neighbours, terms_for

    neighbours = digit_neighbours("board 5 May 2026")
    assert terms_for(["board", "5", "2026"], neighbours, [["5", "2026", "board"]]) == ["board", "5", "2026"]
    assert terms_for(["board", "5", "2026"], neighbours, [["18", "june", "2026", "board", "5x"]]) == ["board", "2026"]


def test_the_letter_of_an_id_is_no_word_of_a_block() -> None:
    from mind_mem._recall_detection import extract_field_tokens

    assert extract_field_tokens({"_id": "D-20260101-001"})["_id"] == ["20260101", "001"]


@pytest.mark.parametrize("indexed", [False, True])
def test_a_number_that_only_counts_pulls_no_block_up(tmp_path: Path, indexed: bool) -> None:
    from mind_mem.recall import recall
    from mind_mem.sqlite_index import build_index, query_index

    ws = _workspace(tmp_path, ["The gateway keeps the queue in Redis", "Phase 3 is green", "We hold 3 copies of 3 disks"])
    if indexed:
        build_index(ws)
    hits = (query_index if indexed else recall)(ws, "Give me 3 facts about the gateway queue", limit=5)
    assert [hit["_id"] for hit in hits] == ["D-20260101-001"]
    assert [hit["_id"] for hit in (query_index if indexed else recall)(ws, "phase 3", limit=5)][:1] == ["D-20260101-002"]


@pytest.mark.parametrize("indexed", [False, True])
def test_recall_finds_a_numbered_name_first_and_a_russian_text_at_all(tmp_path: Path, indexed: bool) -> None:
    from mind_mem.recall import recall
    from mind_mem.sqlite_index import build_index, query_index

    phases = [f"Phase {n} gateway status is green" for n in range(1, 10)]
    ws = _workspace(tmp_path, [*phases, "Мы храним решения в базе данных"])
    if indexed:
        build_index(ws)

    def first(query: str) -> str:
        hits = query_index(ws, query, limit=3) if indexed else recall(ws, query, limit=3)
        return str(hits[0]["_id"]) if hits else ""

    found = [first(f"Phase {n} gateway status") for n in range(1, 10)]
    assert found == [f"D-20260101-{n:03d}" for n in range(1, 10)]
    assert first("решения в базе") == "D-20260101-010"
