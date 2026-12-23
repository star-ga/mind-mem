# Copyright 2026 STARGA, Inc.
"""Is a file compiled code? By its name or by its first bytes, so a new name does not hide it.

The repository, the wheel and the sdist hold source only. ``public_text_gates.py`` asks it for each
tracked file, ``check_built_integrity.py`` for each file of the two archives before a release.
"""

from __future__ import annotations

import re

#: ``libx.so``, ``libx.so.1.2``, ``x.dll``, ``x.dylib``, ``x.pyd``, ``x.a``, ``x.o``, ``x.lib``, ``x.obj``, ``x.exe``, ``x.wasm``
_NAME = re.compile(r"\.(?:so(?:\.\d+)*|dll|dylib|pyd|a|o|lib|obj|exe|wasm)$", re.IGNORECASE)
_MAGIC = (
    b"\x7fELF",
    b"!<arch>\n",
    b"\x00asm",
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
)
#: How many first bytes :func:`is_native` needs; a PE file names its header at byte 0x3C.
HEAD = 4096


def is_native(name: str, head: bytes) -> bool:
    """True for compiled code: *name* has the suffix of a library, object or program, or *head* starts as one."""
    if _NAME.search(name) or head.startswith(_MAGIC):
        return True
    if not head.startswith(b"MZ") or len(head) < 0x40:
        return False
    at = int.from_bytes(head[0x3C:0x40], "little")
    return head[at : at + 4] == b"PE\0\0"
