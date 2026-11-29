# SPDX-License-Identifier: Apache-2.0
"""Entry points of the data-layer tools. They import lazily, so a missing dependency ends in one
line that says what to run instead of a traceback."""

from __future__ import annotations

import importlib
import sys

from ._install_hints import SETUP_COMMAND

# Top-level packages that only the data layer needs.
_DATA_LAYER_PACKAGES = {"lancedb", "lance", "lerobot_lancedb", "lerobot", "pyarrow", "pandas", "datasets", "av"}


def _run(module: str, function: str) -> int:
    try:
        entry = getattr(importlib.import_module(module), function)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] not in _DATA_LAYER_PACKAGES:
            raise
        print(f"The gr00t-bonsai data layer is not set up in this environment ({exc.name} is missing).", file=sys.stderr)
        print(f"Run:  {SETUP_COMMAND}", file=sys.stderr)
        return 1
    except ImportError as exc:
        from .data_setup import in_gr00t_env

        if not in_gr00t_env():
            raise
        # lerobot needs a newer huggingface-hub and numpy than Isaac-GR00T pins, so only the
        # reader used for training works here.
        print(f"This tool does not run inside an Isaac-GR00T environment ({exc}).", file=sys.stderr)
        print(f"Use a separate environment:  pip install gr00t-bonsai && {SETUP_COMMAND}", file=sys.stderr)
        return 1
    return entry() or 0


def convert() -> int:
    return _run("gr00t_bonsai.convert", "main_convert")


def attach() -> int:
    return _run("gr00t_bonsai.convert", "main_attach")


def curate() -> int:
    return _run("gr00t_bonsai.curate", "main_curate")


def vector_curate() -> int:
    return _run("gr00t_bonsai.vector_curate", "main_vector_curate")
