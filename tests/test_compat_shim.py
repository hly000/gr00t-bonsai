# SPDX-License-Identifier: Apache-2.0
"""The deprecated ``gr00t_lancedb`` import path re-exports ``gr00t_bonsai``."""

from __future__ import annotations

import subprocess
import sys


_SHIM_SCRIPT = r"""
import sys
import warnings

warnings.simplefilter("always", DeprecationWarning)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", DeprecationWarning)
    from gr00t_lancedb import LowMemAdamW, CpuShadowEMA
    import gr00t_lancedb.turbo as old_turbo
    from gr00t_bonsai import LowMemAdamW as NewAdamW, CpuShadowEMA as NewEMA
    import gr00t_bonsai.turbo as new_turbo

assert LowMemAdamW is NewAdamW
assert CpuShadowEMA is NewEMA
assert old_turbo is new_turbo
assert any(issubclass(item.category, DeprecationWarning) and "gr00t_bonsai" in str(item.message) for item in caught)
print("ok")
"""


def test_deprecated_import_path_reexports_and_warns():
    proc = subprocess.run(
        [sys.executable, "-c", _SHIM_SCRIPT],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ok" in proc.stdout
