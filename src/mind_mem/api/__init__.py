from typing import Any

from fastapi import FastAPI

from . import rest
from .rest import create_app, run

app: FastAPI

__all__ = ["app", "create_app", "run"]


def __getattr__(name: str) -> Any:
    """``app`` is the default application of :mod:`.rest`, built at its first use."""
    if name != "app":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return rest.app
