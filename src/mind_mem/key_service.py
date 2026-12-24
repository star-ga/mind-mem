# Copyright 2026 STARGA, Inc.
"""Is a workspace in key service mode, and does a key folder open a record of that mode?

The mode (``v4.tenant_kms``) seals with a data key that lies in the key folder, wrapped under a master key that only the
environment holds. Which mode a workspace is in is a fact of that workspace: its own ``mind-mem.json`` says so, and each
sealed file says it in its first bytes. It is not a fact of the process, whose ``MIND_MEM_WORKSPACE`` can name another
workspace or none.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

__all__ = ["KeyServiceProblem", "cipher_of", "workspace_mode"]


class KeyServiceProblem(ValueError):
    """Why a record of the key service mode cannot be opened here. The text holds no key and no path."""


def workspace_mode(keys_dir: str) -> bool:
    """True when the ``mind-mem.json`` beside the key folder *keys_dir* turns the key service mode on."""
    from .file_share import read_text
    from .v4.feature_flags import _flag_is_on

    try:
        data = json.loads(read_text(os.path.join(os.path.dirname(keys_dir), "mind-mem.json")))
    except (OSError, ValueError):
        return False
    block = data.get("v4") if isinstance(data, dict) else None
    return isinstance(block, dict) and _flag_is_on(block, "tenant_kms")


def cipher_of(files: Mapping[str, bytes]) -> Any:
    """The cipher of the wrapped data key among the *files* of a key folder. Writes nothing and makes no key.

    Raises:
        KeyServiceProblem: with the real cause: no master key, no ``cryptography``, no data key, or another master key.
    """
    from .encryption import _KMS_DEK_FILE, _KMS_MASTER_ENV, _KmsEnvelopeCipher
    from .tenant_kms import WrappedDEK, create_master_key_from_env, require_production_crypto, unwrap_tenant_dek

    if not os.environ.get(_KMS_MASTER_ENV, "").strip():
        raise KeyServiceProblem(f"the master key of the key service is not set ({_KMS_MASTER_ENV})")
    try:
        require_production_crypto()
    except RuntimeError as exc:
        raise KeyServiceProblem("the package 'cryptography' is not installed, and the key service mode needs it") from exc
    if _KMS_DEK_FILE not in files:
        raise KeyServiceProblem(f"the key folder holds no data key of the key service ({_KMS_DEK_FILE})")
    try:
        master = create_master_key_from_env(_KMS_MASTER_ENV)
    except (RuntimeError, ValueError) as exc:
        raise KeyServiceProblem(f"the master key in {_KMS_MASTER_ENV} is not a usable key") from exc
    try:
        return _KmsEnvelopeCipher(unwrap_tenant_dek(master, WrappedDEK.from_b64(files[_KMS_DEK_FILE].decode("ascii").strip())))
    except Exception as exc:  # any failure to unwrap: the key is another one, or the data key is damaged
        raise KeyServiceProblem(f"the master key in {_KMS_MASTER_ENV} does not open the data key of the key folder") from exc
