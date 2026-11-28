# SPDX-License-Identifier: Apache-2.0
"""What to tell the user when the data layer's dependencies are missing or too old."""

from __future__ import annotations

SETUP_COMMAND = "gr00t-bonsai-data-setup"

LEROBOT_LANCEDB_HINT = (
    "The gr00t-bonsai data layer is not set up in this environment: it needs the GitHub version of "
    "lerobot-lancedb and a lancedb prerelease, and neither is on PyPI. Run:\n  " + SETUP_COMMAND
)


def raise_for_missing_lerobot_lancedb(exc: ModuleNotFoundError) -> None:
    """Re-raise ``exc`` with setup instructions if it is about ``lerobot_lancedb``."""
    if (exc.name or "").split(".")[0] == "lerobot_lancedb":
        raise ModuleNotFoundError(LEROBOT_LANCEDB_HINT, name=exc.name) from exc
    raise exc
