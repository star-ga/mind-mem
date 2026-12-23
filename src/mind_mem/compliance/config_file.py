# Copyright 2026 STARGA, Inc.
"""Whether the configuration can answer for a control that screens a text before it is written.

The redaction and provenance policies are read workspace-first: the workspace's own ``mind-mem.json`` answers,
and when it says nothing about the control, the active configuration does (``MIND_MEM_CONFIG``, then the
resolver of :mod:`mind_mem.v4.feature_flags`). A file that is there and cannot be used — it cannot be read (a
folder in its place, mode 000, a dangling link), it does not parse, or its top level, its ``v4`` or the control's
section is there and is no object (``"redaction": true``) — used to read as "off", with no word. The operator may
have asked for ``redact`` or ``reject`` in it, or believes a bare ``true`` turned the control on, so off is the one
answer that is surely wrong: the doors that screen a text refuse with ``compliance_config_invalid`` instead, and
nothing is written. ``false`` and ``null`` say off and stay off. No file at all is the default, as before: off.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..file_share import read_text
from ..path_redact import public_cause

__all__ = ["CONFIG_NAME", "unusable_config"]

CONFIG_NAME = "mind-mem.json"


def _judge(path: str, section: str) -> tuple[str | None, bool]:
    """``(why it cannot be used, whether it answers for the section)`` of the file at *path*, present or not."""
    if not os.path.lexists(path):
        return None, False
    name = os.path.basename(path)
    try:
        data = json.loads(read_text(Path(path)))
    except (OSError, ValueError) as exc:  # the type only: the text of a parse error can quote the file
        return f"{name} cannot be used ({public_cause(exc).split(':', 1)[0]})", False
    if not isinstance(data, dict):
        return f"{name} cannot be used (its top level is no object)", False
    block = data.get("v4")
    if block is None or block is False:  # says that no v4 control is on
        return None, False
    if not isinstance(block, dict):
        return f"{name} cannot be used (v4 is no object)", False
    if section not in block:
        return None, False
    value = block[section]
    return (
        None if value is None or value is False or isinstance(value, dict) else f"{name} cannot be used (v4.{section} is no object)"
    ), True


def unusable_config(workspace: str, section: str) -> str | None:
    """Why the configuration cannot answer for ``v4.<section>`` of *workspace*, or None when it can (or is absent).

    The workspace's file comes first. Only when it is absent or says nothing about the section is the active
    configuration judged, as the flag probe then reads it. The answer names the file and the kind of fault, never
    its content.
    """
    if workspace:
        why, answers = _judge(os.path.join(workspace, CONFIG_NAME), section)
        if why is not None or answers:
            return why
    from ..v4.feature_flags import _config_path

    try:
        active = str(_config_path())
    except Exception as exc:  # a resolver that fails cannot answer either
        return f"the active configuration cannot be found ({type(exc).__name__})"
    return _judge(active, section)[0]
