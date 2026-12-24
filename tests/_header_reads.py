# Copyright 2026 STARGA, Inc.
"""The one exception of the encrypted-start sweep: a missing salt may read headers.

Every other cause of a refused start opens no corpus file. With the salt file
gone, only the files can say whether the workspace is sealed, so the start
reads the header of each. For that cause alone, the sweep holds these:

- each such open is read-only, made by ``sealed_presence._read_header``, and
  reads at most the 6 bytes of a header (counted at the read);
- the walk runs once for a start and stops at the first sealed file;
- the key folder is equal before and after (the files and their times are
  held by each sweep's own state check).

Any open outside ``_read_header`` stays an open of a corpus file, which every
sweep refuses for every cause. A cause takes the exception only by its entry in
:data:`MAY_READ_HEADERS`, with its reason.
"""

from __future__ import annotations

import os
import sys
from typing import Any

#: The causes that may read corpus headers before the refusal, each with its reason. Any other cause opens none.
MAY_READ_HEADERS: dict[str, str] = {
    "missing-salt": "only the files can say if a workspace is sealed: the start reads 6 bytes of each header, never a block",
}
#: Cases of a sweep that are no refusal, each with its reason: their behaviour has a cell of its own.
NOT_A_REFUSAL: dict[tuple[str, str], str] = {
    ("missing-salt", "unsealed"): "nothing is sealed, so a salt is made as before (test_salt_missing_refuses.py)",
}
HEADER_FILE, HEADER_FUNCTION, HEADER_BYTES = "sealed_presence.py", "_read_header", 6

STATE: dict[str, Any] = {"cause": "", "ws": "", "keys": None, "opens": [], "reads": [], "walks": 0}

#: The lines a child process runs to record the same: ``rec["headers"]``, ``rec["reads"]``, ``rec["walks"]``.
CHILD = """
def in_header_read(f):
    while f is not None:
        if f.f_code.co_name == "_read_header" and f.f_code.co_filename.endswith("sealed_presence.py"):
            return True
        f = f.f_back
    return False
rec.setdefault("headers", []); rec.setdefault("reads", []); rec["walks"] = 0
import mind_mem.sealed_presence as _sp
_real_read, _real_find = _sp._read, _sp.find_sealed
def _read(fd, n):
    rec["reads"].append(n)
    return _real_read(fd, n)
def _find(*a, **k):
    rec["walks"] += 1
    return _real_find(*a, **k)
_sp._read, _sp.find_sealed = _read, _find
"""


def refusal_cases(cases: list[str], states: tuple[str, ...] = ("sealed", "unsealed")) -> list[tuple[str, str]]:
    """Every (case, state) pair of a sweep that must refuse: the pairs of :data:`NOT_A_REFUSAL` are left out."""
    return [(c, st) for st in states for c in cases if (c.split(":")[1], st) not in NOT_A_REFUSAL]


def in_header_read(frame: Any = None) -> bool:
    """Whether the current call runs inside the walk's one header read."""
    f = frame if frame is not None else sys._getframe(1)
    while f is not None:
        if f.f_code.co_name == HEADER_FUNCTION and f.f_code.co_filename.endswith(HEADER_FILE):
            return True
        f = f.f_back
    return False


def _keys(ws: str) -> dict[str, bytes | None]:
    root = os.path.join(ws, ".mind-mem-keys")
    if not os.path.lexists(root):
        return {"<absent>": None}
    out: dict[str, bytes | None] = {}
    for base, dirs, names in os.walk(root):
        for name in sorted(dirs + names):
            path = os.path.join(base, name)
            out[os.path.relpath(path, root)] = open(path, "rb").read() if os.path.isfile(path) else None  # noqa: SIM115
    return out


def _install() -> None:
    import mind_mem.sealed_presence as sp

    if getattr(sp._read, "_header_rule", False):
        return
    real_read, real_find = sp._read, sp.find_sealed

    def read(fd: int, n: int) -> bytes:
        STATE["reads"].append(n)
        return real_read(fd, n)

    def find(*a: Any, **k: Any) -> Any:
        STATE["walks"] += 1
        return real_find(*a, **k)

    read._header_rule = True  # type: ignore[attr-defined]
    sp._read, sp.find_sealed = read, find


def begin(cause: str | None, ws: str, named: Any = None) -> Any:
    """The case under way: its cause (``None`` for the good passphrase) and the key folder as it stands; returns *named*."""
    _install()
    STATE.update(cause=cause or "", ws=ws, keys=_keys(ws), opens=[], reads=[], walks=0)
    return named


def restart() -> None:
    """A new block of the same case: its own opens, reads and walks."""
    STATE.update(opens=[], reads=[], walks=0)


def note_open(path: str, flags: int | None) -> None:
    STATE["opens"].append((path, flags))


def check(headers: list | None = None, reads: list | None = None, walks: int | None = None) -> None:
    """Hold the rule for the case under way, on this process's records or on a child's (*headers*, *reads*, *walks*)."""
    from mind_mem.encryption import _MAGIC, has_magic

    opens = [tuple(h) for h in (STATE["opens"] if headers is None else headers)]
    reads = STATE["reads"] if reads is None else reads
    walks = STATE["walks"] if walks is None else walks
    if STATE["cause"] not in MAY_READ_HEADERS:
        assert opens == [], f"cause {STATE['cause']!r} read corpus headers: {opens[:3]}"
        return
    if not opens:  # a door that refused before any start (a missing passphrase, a scope) reads nothing
        return
    assert walks == 1, f"the walk ran {walks} times for one start"
    assert len(reads) == len(opens) and all(n <= HEADER_BYTES for n in reads), f"header reads of {reads} bytes"
    assert all(flags is None or flags & (os.O_WRONLY | os.O_RDWR) == 0 for _p, flags in opens), "a header open that can write"
    sealed = []
    for path, _flags in opens:
        with open(path, "rb") as fh:
            sealed.append(has_magic(fh.read(len(_MAGIC))))
    assert True not in sealed[:-1], "the walk did not stop at the first sealed file"
    assert _keys(STATE["ws"]) == STATE["keys"], "the key folder changed"
