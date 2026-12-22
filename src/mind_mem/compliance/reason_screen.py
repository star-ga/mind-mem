# Copyright 2026 STARGA, Inc.
"""The pre-write screen of an operator's reason: the reason of a rollback and of a rejection.

A rollback writes its reason into the snapshot's ``APPLY_RECEIPT.md`` and into
the proposal file; a rejection writes its reason into the proposal file. Each
door calls :func:`screen_reason` before its first state change, so the
workspace's ``v4.redaction`` policy decides what reaches disk:

* ``off`` (the default): the reason is stored as written. The chain does not
  run: no detector is built, nothing is scanned and the ledger gets no entry.
* ``flag``: the reason is stored as written, and the ledger gets one entry
  with the detector counts.
* ``redact``: each finding is stored as ``[REDACTED:<detector>]``, with one
  ledger entry.
* ``reject``: a finding refuses the door before any state change, with one
  ledger entry. The refusal names the detectors and the count, never a value.

A malformed policy and a configured detector that fails while scanning refuse
too, with the reply keys of ``propose_update``. A ledger that does not take the
entry refuses with ``redaction_refused``: no reason is stored without its entry. The proposal-status sink
(``_mark_proposal_status``) stays free of policy: crash recovery writes
program text through it (fixed words, snapshot ids, record ids), and a refusal
there would leave a journal pending with no end.

The ledger entry comes before the state change. A door that refuses after the
screen says so through :class:`LateRefusal`, which appends a second entry: the
text of the first one was not stored.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import NamedTuple

from ..observability import get_logger

__all__ = [
    "CONFIG_INVALID",
    "DETECTOR_FAILED",
    "REFUSAL_KEYS",
    "REFUSED",
    "LateRefusal",
    "ReasonRefusal",
    "ScreenedReason",
    "screen_reason",
]

_log = get_logger("compliance.reason_screen")

#: The reply keys of a refusal, the same keys ``propose_update`` returns.
REFUSED = "redaction_refused"
CONFIG_INVALID = "compliance_config_invalid"
DETECTOR_FAILED = "compliance_detector_failed"
REFUSAL_KEYS = (REFUSED, CONFIG_INVALID, DETECTOR_FAILED)


@dataclass(frozen=True)
class ReasonRefusal:
    """Why a door refuses a reason: one of :data:`REFUSAL_KEYS` and a message that holds no input text."""

    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.key}: {self.message}"


class ScreenedReason(NamedTuple):
    """The text a door may store, its refusal (``None`` to go on), and the detector counts of the pass."""

    text: str
    refusal: ReasonRefusal | None
    counts: dict[str, int]


class LateRefusal:
    """The passes of one door whose text is not on disk yet; :meth:`refused` records that it never got there.

    As a context manager it also counts an exception that leaves the block as the refusal. The door calls
    :meth:`stored` once the text is on disk. A door whose last steps write the text and can still fail gives
    :meth:`ask` the question that decides it.
    """

    def __init__(self) -> None:
        self._open: list[tuple[str, str, int]] = []
        self._kept: Callable[[], bool] | None = None

    def screened(self, ws: str, target: str, seq: int) -> None:
        self._open.append((ws, target, seq))

    def stored(self) -> None:
        self._open.clear()

    def ask(self, kept: Callable[[], bool]) -> None:
        """From here on a refusal first asks *kept*: when the text is on disk, there is nothing to take back."""
        self._kept = kept

    def _on_disk(self) -> bool:
        try:
            return self._kept is not None and self._kept()
        except Exception as exc:  # no answer is no proof: the second entry is written
            _log.error("late_refusal_not_decided", error=f"{type(exc).__name__}: {exc}")
            return False

    def refused(self) -> None:
        from .audit import record_not_stored

        passes = list(self._open)
        self._open.clear()
        if passes and self._on_disk():
            return
        for ws, target, seq in passes:
            try:
                record_not_stored(ws, target, seq)
            except Exception as exc:  # the refusal of the door must still reach its caller
                _log.error("late_refusal_not_recorded", target=target, seq=seq, error=f"{type(exc).__name__}: {exc}")

    def __enter__(self) -> LateRefusal:
        return self

    def __exit__(self, kind: type[BaseException] | None, exc: BaseException | None, trace: TracebackType | None) -> None:
        if kind is not None:
            self.refused()


def _refused(key: str, message: str, counts: dict[str, int] | None = None) -> ScreenedReason:
    return ScreenedReason("", ReasonRefusal(key, message), dict(counts or {}))


def _no_entry(target: str, exc: Exception) -> ScreenedReason:
    _log.error("redaction_entry_not_recorded", target=target, error=f"{type(exc).__name__}: {exc}")
    return _refused(REFUSED, f"{target}: the audit ledger did not take the entry of the screen, so the reason is not stored")


def store_policy_folder(store_path: str) -> str:
    """The folder whose policy screens a reason written into the ledger file *store_path* when no workspace is named.

    ``<ws>/memory/<file>`` belongs to *ws*, and so does a file one folder below a ``mind-mem.json``. The folder above
    any other file is unrelated to it, so the file's own folder decides and takes the audit entry.
    """
    folder = os.path.dirname(os.path.realpath(store_path))
    above = os.path.dirname(folder)
    return above if os.path.basename(folder) == "memory" or os.path.isfile(os.path.join(above, "mind-mem.json")) else folder


def screen_reason(ws: str, reason: str, *, target: str, late: LateRefusal | None = None) -> ScreenedReason:
    """*reason* as the workspace's ``v4.redaction`` policy lets it reach disk under the ledger *target*.

    The caller runs it before its first state change, so a refusal changes nothing but the
    ledger entry of a pass that ran. ``off`` returns the reason as written and touches nothing else.
    A door that can still refuse after the screen passes *late*.
    """
    from .audit import record_redaction
    from .detectors import DetectorSpecError
    from .redaction import MODE_OFF, RedactionConfigError, RedactionRefused, redact, redaction_chain_for_workspace, resolve_mode

    if not reason:
        return ScreenedReason(reason, None, {})
    try:
        mode = resolve_mode(ws)
        if mode == MODE_OFF:
            return ScreenedReason(reason, None, {})
        result = redact(reason, mode=mode, detectors=redaction_chain_for_workspace(ws))
    except RedactionRefused as exc:  # the message names the detectors and the count, never the value
        try:
            record_redaction(ws, exc.result, target=target)
        except Exception as failure:  # the finding refuses the door with or without its entry
            return _no_entry(target, failure)
        return _refused(REFUSED, f"{target}: {exc}", exc.result.counts)
    except RedactionConfigError as exc:
        return _refused(CONFIG_INVALID, f"the redaction policy is malformed: {exc}")
    except DetectorSpecError:  # no plugin text and no input text in the reply
        return _refused(DETECTOR_FAILED, f"{target}: a configured detector could not complete valid screening")
    try:
        entry = record_redaction(ws, result, target=target)
    except Exception as exc:
        return _no_entry(target, exc)
    if late is not None and entry is not None:
        late.screened(ws, target, entry.seq)
    return ScreenedReason(result.text, None, result.counts)
