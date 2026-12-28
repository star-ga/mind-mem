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

from ..audit_context import current_audit_context
from ..v4.feature_flags import UNREADABLE, flag_section_for_workspace
from .detectors import DetectorSpecError, resolve_detectors
from .reason_screen import CONFIG_INVALID, REFUSED
from .redaction import (
    MODE_FLAG,
    MODE_OFF,
    MODE_REDACT,
    REDACTION_FLAG,
    RedactionConfigError,
    mode_of,
    redact,
    redaction_chain_for_workspace,
)
from .text_screen import TextRefused, TextScreen, _texts_in, _with_texts, is_field_name

__all__ = ["FREE_TEXTS", "OWN_SCREEN", "WRITES_NO_MEMORY", "kept_question", "policy_is_on", "screened"]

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

#: The names that the frame below gives itself.
_CALL_FIELDS: Final = frozenset({".call", ".arguments", ".call.request id", ".call.claimed actor", ".call.purpose"})

#: An id that a program drew: 32 hexadecimal digits, as a rule with hyphens.
_RANDOM_ID: Final = re.compile(r"[0-9a-fA-F]{8}-?(?:[0-9a-fA-F]{4}-?){3}[0-9a-fA-F]{12}")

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


def _said_of_the_call() -> dict[str, str]:
    """What the request says of itself (its id, its actor, its purpose): it goes into the evidence chain with the write."""
    context = current_audit_context()
    if context is None or not context.supplied:
        return {}
    asked = context.request_id or ""
    if _RANDOM_ID.fullmatch(asked):  # its digits can pass the check of a card number
        asked = ""
    return {"request id": asked, "claimed actor": context.actor_claimed or "", "purpose": context.purpose or ""}


def screened(workspace: str, door: str, arguments: Mapping[str, Any], *, repairs: bool = False) -> dict[str, Any]:
    """The *arguments* of one storing call as the policy lets them reach disk; :class:`TextRefused` stops the call.

    A malformed policy stops it too. A call that *repairs* the settings or stores nothing goes on then, when its names
    hold nothing that a built-in detector finds.
    """
    given = {"call": _said_of_the_call(), "arguments": dict(arguments)}
    texts = {place: text for place, text in _texts_in(given, "") if text.strip() and not is_field_name(place, _CALL_FIELDS)}
    if not texts:
        return dict(arguments)
    names = {place: text for place, text in texts.items() if not _is_free(place)}
    try:
        screen = TextScreen(workspace)
    except TextRefused:
        if not repairs or len(names) < len(texts):
            raise
        if _names_hold_a_finding(workspace, names):
            raise TextRefused(CONFIG_INVALID, f"{door}: an argument holds a finding, and the redaction policy is malformed") from None
        return dict(arguments)
    if screen.is_off or (len(names) == len(texts) and not _names_hold_a_finding(workspace, names)):
        return dict(arguments)
    clean = screen.texts(texts, target=door, fixed=tuple(names))
    return dict(_with_texts(given, "", {**dict(_texts_in(given, "")), **clean})["arguments"])


def _mode_here(config: Mapping[str, Any], workspace: str) -> str:
    """The mode for a caller that holds the settings of *workspace*. When they name no policy, the file is asked: settings
    that do not parse are empty for the caller, and are no "off"."""
    block = config.get("v4") if isinstance(config, Mapping) else None
    if block is not None and not isinstance(block, Mapping):
        return mode_of(UNREADABLE)
    if isinstance(block, Mapping) and REDACTION_FLAG in block:
        return mode_of(block[REDACTION_FLAG])
    return mode_of(flag_section_for_workspace(workspace, REDACTION_FLAG))


def policy_is_on(config: Mapping[str, Any], workspace: str) -> bool:
    """True when the settings *config* turn the policy on, in any mode, or are malformed: then no answer is kept in a cache."""
    try:
        return _mode_here(config, workspace) != MODE_OFF
    except RedactionConfigError:
        return True


def kept_question(workspace: str, question: str, config: Mapping[str, Any]) -> str:
    """What the search log keeps of *question*: with the policy on ``redact`` or ``reject``, the text without its findings.

    *config* is the settings that the recall already holds, so a recall with the policy off asks only if the file changed.
    A search is answered in each mode. A policy that does not parse, or a detector that fails, keeps no text.
    """
    try:
        mode = _mode_here(config, workspace)
        if mode in (MODE_OFF, MODE_FLAG):
            return question
        return redact(question, mode=MODE_REDACT, detectors=redaction_chain_for_workspace(workspace)).text
    except (RedactionConfigError, DetectorSpecError):
        return f"[{REFUSED}]"
