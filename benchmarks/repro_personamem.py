# Copyright 2026 STARGA, Inc.
"""PersonaMem (v2 text benchmark, multiple choice) through mind-mem recall, one case per child process.

The data (published under CC BY 4.0) is downloaded at run time into a local
cache, never committed; the benchmark CSV is refused unless its sha256 is the
one pinned with ``--sha256``, and every chat-history file's hash is recorded
in ``dataset.json``.

Layout read: ``benchmark/text/benchmark.csv`` with the columns ``persona_id``,
``user_query``, ``correct_answer``, ``incorrect_answers`` (a JSON list),
``pref_type`` and the chat-history link column chosen with ``--context``
(``chat_history_32k_link`` by default). A chat history is a JSON list of
``{"role", "content"}`` messages (or an object holding that list under
``chat_history``). The options are the correct answer and the incorrect ones,
in an order fixed by a hash of the persona and the query, so no RNG state is
involved. PersonaMem marks no gold turns, so retrieval hit@k is not reported.

    python3 benchmarks/repro_personamem.py --sha256 <pinned csv sha256> \\
        --answerer llm --answerer-model <model> --out benchmarks/results/personamem/<run>
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from typing import Any, Callable

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.memqa_harness import (  # noqa: E402
    DatasetError,
    add_common_args,
    describe,
    fetch,
    run_benchmark,
    settings_from,
    stable_order,
)

BENCHMARK = "PersonaMem"
BASE = "https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/main/"
CSV_PATH = "benchmark/text/benchmark.csv"
CONTEXTS = ("chat_history_32k_link", "chat_history_128k_link")
REQUIRED = ("persona_id", "user_query", "correct_answer", "incorrect_answers", "pref_type")


class PersonaMemFormatError(DatasetError):
    """A row or a chat history is not in the published PersonaMem layout."""


def _query_text(raw: str) -> str:
    try:
        parsed = json.loads(raw)
    except ValueError:
        return raw
    if isinstance(parsed, dict) and "content" in parsed:
        return str(parsed["content"])
    return raw


def _messages(data: Any, where: str) -> list[dict[str, Any]]:
    if isinstance(data, dict) and "chat_history" in data:
        data = data["chat_history"]
    if not isinstance(data, list) or not all(isinstance(m, dict) and "content" in m for m in data):
        raise PersonaMemFormatError(f"{where}: chat history must be a list of {{role, content}} messages")
    return data


def normalise(csv_text: str, context: str, load_history: Callable[[str], Any], limit: int = 0) -> list[dict[str, Any]]:
    """Benchmark rows -> engine cases, in file order. ``load_history(link)`` returns the parsed history."""
    reader = csv.DictReader(io.StringIO(csv_text))
    missing = [c for c in (*REQUIRED, context) if c not in (reader.fieldnames or [])]
    if missing:
        raise PersonaMemFormatError(f"{CSV_PATH}: missing column(s) {missing}")
    cases = []
    for pos, row in enumerate(reader):
        if limit and pos >= limit:
            break
        where = f"{CSV_PATH} row {pos + 1}"
        try:
            wrong = json.loads(row["incorrect_answers"])
        except ValueError as exc:
            raise PersonaMemFormatError(f"{where}: incorrect_answers is not a JSON list") from exc
        if not isinstance(wrong, list) or not wrong:
            raise PersonaMemFormatError(f"{where}: incorrect_answers must be a non-empty list")
        query = _query_text(row["user_query"])
        answers = [str(row["correct_answer"])] + [str(w) for w in wrong]
        order = stable_order(f"{row['persona_id']}\x00{query}", answers)
        turns = []
        for i, msg in enumerate(_messages(load_history(row[context]), where)):
            turns.append({"id": str(i), "session": 1, "text": f"{msg.get('role', 'unknown')}: {msg['content']}", "time": ""})
        cases.append(
            {
                "case_id": f"{pos:06d}-{row['persona_id']}",
                "category": str(row["pref_type"]) or "unknown",
                "question": query,
                "options": [answers[i] for i in order],
                "answer_index": order.index(0),
                "gold_turn_ids": [],
                "turns": turns,
            }
        )
    return cases


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--context", choices=CONTEXTS, default=CONTEXTS[0])
    ap.add_argument("--cache-dir", default=os.path.join(os.path.expanduser("~"), ".cache", "mind-mem-bench", "personamem"))
    add_common_args(ap)
    a = ap.parse_args(argv)
    root = os.path.dirname(os.path.abspath(a.data_path)) if a.data_path else a.cache_dir
    csv_local = a.data_path or os.path.join(a.cache_dir, CSV_PATH)
    raw, csv_digest = fetch(BASE + CSV_PATH, csv_local, a.sha256, download=not a.data_path)
    hashes = {CSV_PATH: csv_digest}

    def load_history(link: str) -> Any:
        rel = link.split("/resolve/main/", 1)[-1].lstrip("/")
        if not rel or ".." in rel.split("/"):
            raise PersonaMemFormatError(f"unusable chat-history link {link!r}")
        data, digest = fetch(BASE + rel, os.path.join(root, rel), download=not a.data_path)
        hashes[rel] = digest
        return json.loads(data.decode("utf-8"))

    cases = normalise(raw.decode("utf-8"), a.context, load_history, a.limit)
    sampling = f"first {a.limit} rows in file order" if a.limit else f"all {len(cases)} rows"
    dataset = describe(f"PersonaMem v2 text ({a.context})", BASE + CSV_PATH, hashes, cases)
    return run_benchmark(BENCHMARK, cases, dataset, settings_from(a, sampling), a.out, a.case_timeout)


if __name__ == "__main__":
    sys.exit(main())
