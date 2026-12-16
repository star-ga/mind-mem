# Copyright 2026 STARGA, Inc.
"""Session summary ids stay unique when several processes summarise on one day.

N processes write M summaries each into ONE workspace folder. Afterwards the
day's file holds exactly N*M summary blocks under N*M distinct ids, every id a
writer was told is in the file, and the same transcript summarised twice at
once is written once: when the shared transcript exists before the workers
start, and when the workers race to create it. A worker never writes over a
transcript that exists.
"""

from __future__ import annotations

import collections
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor

import pytest
from _write_workers import summary_transcript_bytes, summary_worker

from mind_mem.init_workspace import init

_SPAWN = multiprocessing.get_context("spawn")


def _day_text(workspace: str) -> str:
    folder = os.path.join(workspace, "summaries", "daily")
    return "".join(open(os.path.join(folder, name), encoding="utf-8").read() for name in sorted(os.listdir(folder)))


def _workspace(tmp_path) -> str:
    path = str(tmp_path / "ws")
    os.makedirs(os.path.join(path, "transcripts"))
    init(path)
    return path


def test_processes_summarising_one_day_get_distinct_session_ids(tmp_path) -> None:
    workspace = _workspace(tmp_path)
    with ProcessPoolExecutor(max_workers=6, mp_context=_SPAWN) as pool:
        returned = [i for batch in pool.map(summary_worker, [(workspace, f"w{n}", 6) for n in range(6)]) for i in batch]
    headers = re.findall(r"^\[(SESS-\d{8}-\d{3})\]", _day_text(workspace), re.M)
    assert len(returned) == 36 and all(returned)
    assert len(headers) == 36, f"the file holds {len(headers)} summary blocks for 36 writes"
    assert len(set(headers)) == 36, collections.Counter(headers).most_common(3)
    assert set(returned) == set(headers)


@pytest.mark.parametrize("made_first", [True, False], ids=["made-before-the-workers", "made-by-the-workers"])
def test_one_transcript_summarised_by_two_processes_is_written_once(made_first: bool, tmp_path) -> None:
    workspace = _workspace(tmp_path)
    if made_first:  # no worker rewrites it while the other hashes it
        with open(os.path.join(workspace, "transcripts", "t-same-0.jsonl"), "xb") as handle:
            handle.write(summary_transcript_bytes("same", 0))
    with ProcessPoolExecutor(max_workers=2, mp_context=_SPAWN) as pool:
        returned = [i for batch in pool.map(summary_worker, [(workspace, "same", 1)] * 2) for i in batch]
    assert len(re.findall(r"^\[SESS-\d{8}-\d{3}\]", _day_text(workspace), re.M)) == 1
    assert sorted(i is None for i in returned) == [False, True]
