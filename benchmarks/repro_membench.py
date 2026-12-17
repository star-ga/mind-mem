# Copyright 2026 STARGA, Inc.
"""MemBench (first-agent, multiple choice) through mind-mem recall, one case per child process.

The data is not redistributed: no license is stated on the published files,
so this harness downloads them at run time into a local cache, refuses any
file whose sha256 differs from the one pinned with ``--sha256``, and records
the hash in ``dataset.json``.

Layout read (``FirstAgent/<file>.json``): ``{topic: [item, ...]}``, where an
item carries ``tid``, ``message_list`` (a flat list of turns, or a list of
sessions of turns) and ``QA`` with ``question``, ``choices`` (a dict keyed by
letter, or a list), ``ground_truth`` (a letter) and ``target_step_id`` (a list
of ``[session, turn]`` pairs). A turn has ``user_message``/``user``,
``assistant_message``/``assistant`` and optionally ``time``. A missing field
stops the run with the case named; nothing is guessed.

    python3 benchmarks/repro_membench.py --file simple --sha256 <pinned> \\
        --answerer llm --answerer-model <model> --out benchmarks/results/membench/<run>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.memqa_harness import DatasetError, add_common_args, describe, fetch, run_benchmark, settings_from  # noqa: E402

BENCHMARK = "MemBench"
SOURCE = "https://huggingface.co/datasets/import-myself/Membench/resolve/main/FirstAgent/{file}.json"
FILES = ("simple", "highlevel")


class MemBenchFormatError(DatasetError):
    """An item is not in the published MemBench layout."""


def _need(obj: Any, key: str, where: str) -> Any:
    if not isinstance(obj, dict) or key not in obj:
        raise MemBenchFormatError(f"{where}: missing field {key!r}")
    return obj[key]


def _first(turn: dict[str, Any], keys: tuple[str, ...], where: str) -> str:
    for key in keys:
        if key in turn:
            return str(turn[key])
    raise MemBenchFormatError(f"{where}: turn has none of {keys}")


def _sessions(message_list: Any, where: str) -> list[list[dict[str, Any]]]:
    if not isinstance(message_list, list) or not message_list:
        raise MemBenchFormatError(f"{where}: message_list must be a non-empty list")
    if all(isinstance(s, list) for s in message_list):
        return message_list
    if all(isinstance(t, dict) for t in message_list):
        return [message_list]
    raise MemBenchFormatError(f"{where}: message_list mixes sessions and turns")


def _options(choices: Any, where: str) -> list[str]:
    if isinstance(choices, dict) and choices:
        return [str(choices[k]) for k in sorted(choices)]
    if isinstance(choices, list) and choices:
        return [str(c) for c in choices]
    raise MemBenchFormatError(f"{where}: choices must be a non-empty dict or list")


def normalise(data: Any, file: str) -> list[dict[str, Any]]:
    """Published items -> engine cases, in a fixed order (topic, then position)."""
    if not isinstance(data, dict):
        raise MemBenchFormatError(f"{file}: top level must be {{topic: [items]}}")
    cases = []
    for topic in sorted(data):
        for pos, item in enumerate(data[topic]):
            where = f"{file}/{topic}[{pos}]"
            qa = _need(item, "QA", where)
            options = _options(_need(qa, "choices", where), where)
            truth = str(_need(qa, "ground_truth", where)).strip().upper()
            idx = ord(truth[:1] or "?") - ord("A")
            if not 0 <= idx < len(options):
                raise MemBenchFormatError(f"{where}: ground_truth {truth!r} names no option")
            turns = []
            for s, session in enumerate(_sessions(_need(item, "message_list", where), where)):
                for t, turn in enumerate(session):
                    user = _first(turn, ("user_message", "user"), where)
                    reply = _first(turn, ("assistant_message", "assistant"), where)
                    turns.append(
                        {"id": f"{s}:{t}", "session": s + 1, "text": f"user: {user} assistant: {reply}", "time": str(turn.get("time", ""))}
                    )
            gold = [f"{int(p[0])}:{int(p[1])}" for p in _need(qa, "target_step_id", where)]
            cases.append(
                {
                    "case_id": f"{file}/{topic}/{item.get('tid', pos)}",
                    "category": f"{file}/{topic}",
                    "question": str(_need(qa, "question", where)),
                    "options": options,
                    "answer_index": idx,
                    "gold_turn_ids": gold,
                    "turns": turns,
                }
            )
    return cases


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", choices=FILES, default="simple")
    ap.add_argument("--cache-dir", default=os.path.join(os.path.expanduser("~"), ".cache", "mind-mem-bench", "membench"))
    add_common_args(ap)
    a = ap.parse_args(argv)
    url = SOURCE.format(file=a.file)
    local = a.data_path or os.path.join(a.cache_dir, f"{a.file}.json")
    raw, digest = fetch(url, local, a.sha256, download=not a.data_path)
    cases = normalise(json.loads(raw.decode("utf-8")), a.file)
    sampling = f"first {a.limit} of {len(cases)} cases in file order" if a.limit else f"all {len(cases)} cases"
    cases = cases[: a.limit] if a.limit else cases
    dataset = describe(f"MemBench FirstAgent/{a.file}", url, {f"{a.file}.json": digest}, cases)
    return run_benchmark(BENCHMARK, cases, dataset, settings_from(a, sampling), a.out, a.case_timeout)


if __name__ == "__main__":
    sys.exit(main())
