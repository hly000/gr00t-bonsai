# SPDX-License-Identifier: Apache-2.0
"""Install instructions shown when the data layer's dependencies are missing or too old."""

from __future__ import annotations

DATA_LAYER_INSTALL = (
    'pip install --pre --extra-index-url https://pypi.fury.io/lancedb/ "gr00t-bonsai[cloud]" '
    '"lerobot-lancedb[s3] @ git+https://github.com/lancedb/lerobot-lancedb.git"'
)

LEROBOT_LANCEDB_HINT = (
    "The gr00t-bonsai data layer needs lerobot-lancedb from its GitHub main branch: the PyPI "
    "release does not include lerobot_lancedb._source yet. It also needs lancedb>=0.42.0b26, "
    "which is published on LanceDB's own package index, not on PyPI. Install both with:\n  "
    + DATA_LAYER_INSTALL
)


def raise_for_missing_lerobot_lancedb(exc: ModuleNotFoundError) -> None:
    """Re-raise ``exc`` with install instructions if it is about ``lerobot_lancedb``."""
    if (exc.name or "").split(".")[0] == "lerobot_lancedb":
        raise ModuleNotFoundError(LEROBOT_LANCEDB_HINT, name=exc.name) from exc
    raise exc
