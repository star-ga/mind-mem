# Copyright 2026 STARGA, Inc.
"""The list of what was sent to a vector service keeps every name, also when several programs write it at one time."""

from __future__ import annotations

import subprocess
import sys

from mind_mem.vector_sent import SentIds

_ADD = "import sys\nfrom mind_mem.vector_sent import SentIds\nfor n in range(15): SentIds(sys.argv[1], 'place').add([f'{sys.argv[2]}-{n}'])"


def test_programs_that_write_at_one_time_lose_no_name(tmp_path) -> None:
    SentIds(str(tmp_path), "other").add(["kept"])
    runs = [subprocess.Popen([sys.executable, "-c", _ADD, str(tmp_path), str(k)]) for k in range(4)]
    assert [run.wait(60) for run in runs] == [0] * 4
    sent = SentIds(str(tmp_path), "place")
    assert sent.ids() == {f"{k}-{n}" for k in range(4) for n in range(15)}
    sent.remove(["0-0"])
    assert "0-0" not in sent.ids() and SentIds(str(tmp_path), "other").ids() == {"kept"}
