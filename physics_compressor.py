"""Deprecated compatibility shim.

The pre-revision ``PhysicsInformedCompressor`` was removed: its loss contained
the undefined ``L_nonlinear`` term, its scaler saw the test set, and it reported
a mixed-unit aggregate error.  The replacement is the single documented
architecture in ``molcompress.models.QPrepAE``.

Importing this module succeeds, but the old names raise an explanatory
``AttributeError`` so that stale scripts fail loudly rather than silently using
the wrong model.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

_REPLACEMENTS = {
    "PhysicsInformedCompressor": "molcompress.models.QPrepAE",
    "FEATURE_NAMES": "molcompress.config.FEATURES",
    "HOMO_NAME": "'homo' (see molcompress.config.FEATURES)",
    "LUMO_NAME": "'lumo' (see molcompress.config.FEATURES)",
    "GAP_NAME": "'gap' (see molcompress.config.FEATURES)",
}

__all__: list[str] = []


def __getattr__(name: str):
    if name in _REPLACEMENTS:
        raise AttributeError(
            f"physics_compressor.{name} was removed in the Q-PREP revision; "
            f"use {_REPLACEMENTS[name]} instead."
        )
    raise AttributeError(f"module 'physics_compressor' has no attribute {name!r}")
