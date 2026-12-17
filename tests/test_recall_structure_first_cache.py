"""Structure-first recall: an edited file gets a new heading tree, rare query terms weigh more, and the cache holds under threads."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

import mind_mem.recall_structure_first as sf
from mind_mem._recall_tokenization import tokenize

RESTRICT_ONE = sf.StructureFirstConfig(enabled=True, mode="restrict", top_k=1)


def _hits(*lines: int, rel: str = "n.md") -> list[dict]:
    return [{"_id": f"L{line}", "file": rel, "line": line, "score": 1.0} for line in lines]


def _kept(ws: Path, query: str, hits: list[dict]) -> list[str]:
    kept = sf.apply_structure_first(hits, workspace=str(ws), query_tokens=tokenize(query), config=RESTRICT_ONE)
    return [hit["_id"] for hit in kept]


def _boosted(ws: Path, query: str, rel: str) -> bool:
    """True when the one hit at line 3 of *rel* sits under a heading that matches *query*."""
    cfg = sf.StructureFirstConfig(enabled=True, mode="boost", top_k=1)
    hits = sf.apply_structure_first(_hits(3, rel=rel), workspace=str(ws), query_tokens=tokenize(query), config=cfg)
    return hits[0]["score"] == sf.DEFAULT_BOOST


@pytest.fixture(autouse=True)
def _empty_cache(monkeypatch):
    monkeypatch.setattr(sf, "_tree_cache", {})


def test_an_edited_file_is_parsed_again(tmp_path):
    path = tmp_path / "n.md"
    path.write_text("## alpha\n\nx\n\n## gamma\n\ny\n", encoding="utf-8")
    assert _kept(tmp_path, "alpha", _hits(3, 7)) == ["L3"]
    size = path.stat().st_size
    path.write_text("## gamma\n\nx\n\n## alpha\n\ny\n", encoding="utf-8")  # same size, headings swapped
    os.utime(path, ns=(10**18, 10**18))
    assert path.stat().st_size == size
    assert _kept(tmp_path, "alpha", _hits(3, 7)) == ["L7"]


def test_an_unchanged_file_is_served_from_the_cache(tmp_path, monkeypatch):
    (tmp_path / "n.md").write_text("## alpha\n\nx\n", encoding="utf-8")
    assert _boosted(tmp_path, "alpha", "n.md")
    parsed: list[str] = []
    monkeypatch.setattr(sf, "parse_heading_tree", lambda text: parsed.append(text) or [])
    assert _boosted(tmp_path, "alpha", "n.md")
    assert parsed == []


def test_a_rare_query_term_outranks_a_repeated_common_one(tmp_path):
    # "shared" heads two sections, "rare" one: with inverse document frequency the rare section ranks first.
    (tmp_path / "n.md").write_text("## shared alpha shared\n\nx\n\n## rare\n\ny\n\n## shared\n\nz\n", encoding="utf-8")
    assert _kept(tmp_path, "shared rare", _hits(3, 7, 11)) == ["L7"]


HEADINGS = [
    "quartz relay",
    "quartz quartz quartz relay pump",
    "relay",
    "pump valve gauge sensor relay",
    "valve",
    "quartz valve",
    "gauge gauge relay quartz pump valve sensor",
    "sensor",
]


def _reference_bm25_order(query: str) -> list[int]:
    """Section indexes best first by Okapi BM25, written apart from the module.

    k1 1.2, b 0.75, idf log((N - df + 0.5) / (df + 0.5) + 1).
    """
    import math

    docs = [tokenize("n.md " + "## " + text) for text in HEADINGS]
    avg = sum(map(len, docs)) / len(docs)
    terms = set(tokenize(query))
    scores = []
    for doc in docs:
        total = 0.0
        for term in terms:
            tf, df = doc.count(term), sum(term in d for d in docs)
            if tf:
                idf = math.log((len(docs) - df + 0.5) / (df + 0.5) + 1)
                total += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(doc) / avg))
        scores.append(total)
    return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))


@pytest.mark.parametrize(
    "query",
    ["quartz relay", "relay sensor", "pump valve", "quartz gauge sensor", "sensor sensor sensor quartz", "valve valve valve gauge relay"],
)
def test_the_section_ranking_is_plain_bm25(tmp_path, query):
    lines = []
    text = ""
    for heading in HEADINGS:
        text += f"## {heading}\n\nbody\n\n"
        lines.append(text.count("\n") - 1)
    (tmp_path / "n.md").write_text(text, encoding="utf-8")
    hits = _hits(*lines)
    order = _reference_bm25_order(query)
    for k in range(1, len(order) + 1):
        cfg = sf.StructureFirstConfig(enabled=True, mode="restrict", top_k=k)
        kept = sf.apply_structure_first(hits, workspace=str(tmp_path), query_tokens=tokenize(query), config=cfg)
        assert {lines.index(h["line"]) for h in kept} == set(order[:k]), (query, k)


def test_the_cache_stays_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "_MAX_CACHED_TREES", 3)
    for n in range(6):
        (tmp_path / f"f{n}.md").write_text(f"## head{n}\n\nx\n", encoding="utf-8")
        assert _boosted(tmp_path, f"head{n}", f"f{n}.md")
    assert len(sf._tree_cache) == 3
    assert sorted(os.path.basename(p) for p in sf._tree_cache) == ["f3.md", "f4.md", "f5.md"]


def test_a_parsed_again_file_becomes_the_newest_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "_MAX_CACHED_TREES", 4)
    for n in range(3):
        (tmp_path / f"f{n}.md").write_text(f"## head{n}\n\nx\n", encoding="utf-8")
        assert _boosted(tmp_path, f"head{n}", f"f{n}.md")
    (tmp_path / "f0.md").write_text("## head0 zircon\n\nx\n", encoding="utf-8")
    assert _boosted(tmp_path, "zircon", "f0.md")
    for n in (3, 4):
        (tmp_path / f"f{n}.md").write_text(f"## head{n}\n\nx\n", encoding="utf-8")
        assert _boosted(tmp_path, f"head{n}", f"f{n}.md")
    assert [os.path.basename(p) for p in sf._tree_cache] == ["f2.md", "f0.md", "f3.md", "f4.md"]


def test_threads_that_fill_the_cache_at_once_never_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "_MAX_CACHED_TREES", 4)
    for n in range(40):
        (tmp_path / f"f{n}.md").write_text(f"## head{n}\n\nx\n", encoding="utf-8")
    errors: list[BaseException] = []
    start = threading.Barrier(8)

    def work(offset: int) -> None:
        try:
            start.wait()
            for round_ in range(30):
                n = (offset * 5 + round_) % 40
                assert _boosted(tmp_path, f"head{n}", f"f{n}.md")
        except BaseException as exc:  # noqa: BLE001 - collected and asserted below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(sf._tree_cache) <= 4
