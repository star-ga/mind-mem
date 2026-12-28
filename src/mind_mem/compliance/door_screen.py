# Copyright 2026 STARGA, Inc.
"""The redaction policy at the one place that each call which stores something passes on its way in.

The MCP tools (their decorator), the routes of ``mm http-serve`` (its
dispatcher), the key route of REST and the ``mm`` commands (``main``) hand the
arguments of a storing call to :func:`screened`. A new tool, route or command
that stores is screened with no line of its own. ``v4.redaction`` decides:

* ``off``: the arguments go on as they are, at the cost of one look at the config.
* ``flag``: they go on as they are, and the audit ledger names what was found.
* ``redact``: a free text (:data:`FREE_TEXTS`) goes on with each finding
  replaced. Every other argument says who, what or where, an entity name and a
  path included. Rewritten, it would name something else, so a finding there
  refuses the call.
* ``reject``: any finding refuses the call.

A refusal comes before the body of the door, so nothing is stored. A call with a
free text leaves one ledger entry. A call with names only leaves one when
something was found. A policy that does not parse refuses a free text, and its
names are looked at with every built-in detector, so a delete or an undo still
works.

A door in :data:`OWN_SCREEN` gives its text to the same detectors itself and
has an answer of its own for a refusal. A question is not stored as a memory, so
the reading doors are not here. What the search log keeps of a question goes
through :func:`kept_question`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

from ..v4.feature_flags import is_enabled_quiet
from .detectors import DetectorSpecError, resolve_detectors
from .reason_screen import CONFIG_INVALID, REFUSED
from .redaction import MODE_FLAG, MODE_REDACT, REDACTION_FLAG, RedactionConfigError, redact, redaction_chain_for_workspace, resolve_mode
from .text_screen import TextRefused, TextScreen, _texts_in, _with_texts

__all__ = ["FREE_TEXTS", "OWN_SCREEN", "WRITES_NO_MEMORY", "kept_question", "screened"]

#: The arguments that hold words of a person or a model, by name. Every other argument is a name and is never rewritten.
FREE_TEXTS: Final = frozenset(
    {"statement", "rationale", "reason", "fact", "observation", "previous_query", "new_query", "body", "title", "evidence"}
)

#: MCP tools that screen each of their texts themselves, with the answer that their callers know.
OWN_SCREEN: Final = frozenset({"propose_update", "propose_slot_update", "staged_change", "reject_proposal", "rollback_proposal"})

#: Admin tools that put no text into the workspace: they read it, build the index again, run another program or write a folder
#: that the operator named. Every other storing tool refuses in a workspace with sealed files and no passphrase.
WRITES_NO_MEMORY: Final = frozenset(
    {"arch_baseline", "arch_check_rules", "arch_delta", "arch_history", "arch_metric_explain", "arch_session_end", "arch_session_start"}
    | {"decrypt_file", "encrypt_file", "export_memory", "load_core", "memory_verify", "reindex", "sign_model_tool", "unload_core"}
    | {"vault_sync", "verify_chain"}
)

#: The last name of a place that ``_texts_in`` gives: ``.payload.items[2]`` is ``items``.
_LAST_NAME = re.compile(r"([^.\[\]]+)(?:\[\d+\])*\Z")


def _is_free(place: str) -> bool:
    found = _LAST_NAME.search(place)
    return found is not None and found.group(1) in FREE_TEXTS


def _names_hold_a_finding(workspace: str, names: Mapping[str, str]) -> bool:
    """Look at the *names* of a call; with a policy that does not parse, with every built-in detector."""
    text = "\n".join(names.values())
    try:
        return bool(redact(text, mode=MODE_FLAG, detectors=redaction_chain_for_workspace(workspace)).findings)
    except (RedactionConfigError, DetectorSpecError):
        return bool(redact(text, mode=MODE_FLAG, detectors=resolve_detectors(None)).findings)


def screened(workspace: str, door: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The *arguments* of one storing call as the policy lets them reach disk; :class:`TextRefused` stops the call."""
    texts = {place: text for place, text in _texts_in(dict(arguments), "") if text.strip()}
    if not texts:
        return dict(arguments)
    names = {place: text for place, text in texts.items() if not _is_free(place)}
    try:
        screen = TextScreen(workspace)
    except TextRefused:
        if len(names) < len(texts):
            raise
        screen = None
    if screen is not None and screen.is_off:
        return dict(arguments)
    if len(names) == len(texts):
        if not _names_hold_a_finding(workspace, names):
            return dict(arguments)
        if screen is None:
            raise TextRefused(CONFIG_INVALID, f"{door}: an argument holds a finding, and the redaction policy is malformed")
    assert screen is not None  # with no policy only names are left, and both ways out are above
    clean = screen.texts(texts, target=door, fixed=tuple(names))
    return dict(_with_texts(dict(arguments), "", {**dict(_texts_in(dict(arguments), "")), **clean}))


def kept_question(workspace: str, question: str, config: Mapping[str, Any]) -> str:
    """What the search log keeps of *question*: with the policy on ``redact`` or ``reject``, the text without its findings.

    *config* is the settings that the recall already holds, so a recall with the policy off reads no file for this.
    A search is answered in each mode. A policy that does not parse, or a detector that fails, keeps no text.
    """
    block = config.get("v4") if isinstance(config, Mapping) else None
    if isinstance(block, Mapping) and REDACTION_FLAG in block:
        section = block[REDACTION_FLAG]
        on = isinstance(section, Mapping) and section.get("enabled") is True
    else:
        on = is_enabled_quiet(REDACTION_FLAG)
    if not on:
        return question
    try:
        if resolve_mode(workspace) == MODE_FLAG:
            return question
        return redact(question, mode=MODE_REDACT, detectors=redaction_chain_for_workspace(workspace)).text
    except (RedactionConfigError, DetectorSpecError):
        return f"[{REFUSED}]"
