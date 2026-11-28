# SPDX-License-Identifier: Apache-2.0
"""The data-layer modules explain how to install lerobot-lancedb when its GitHub-only module is missing."""

from __future__ import annotations

import importlib
import sys

import pytest

from gr00t_bonsai._install_hints import DATA_LAYER_INSTALL, raise_for_missing_lerobot_lancedb


def test_hint_replaces_a_missing_lerobot_lancedb_module() -> None:
    original = ModuleNotFoundError("No module named 'lerobot_lancedb._source'", name="lerobot_lancedb._source")
    with pytest.raises(ModuleNotFoundError) as info:
        raise_for_missing_lerobot_lancedb(original)
    assert DATA_LAYER_INSTALL in str(info.value)
    assert info.value.name == "lerobot_lancedb._source"
    assert info.value.__cause__ is original


def test_other_missing_modules_are_re_raised_unchanged() -> None:
    original = ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")
    with pytest.raises(ModuleNotFoundError) as info:
        raise_for_missing_lerobot_lancedb(original)
    assert info.value is original


@pytest.mark.parametrize("module", ["gr00t_bonsai.convert", "gr00t_bonsai.curate", "gr00t_bonsai.vector_curate"])
def test_data_layer_import_shows_the_install_command(module: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("lerobot_lancedb")
    for name in [m for m in sys.modules if m in ("gr00t_bonsai.convert", "gr00t_bonsai.curate", "gr00t_bonsai.vector_curate")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "lerobot_lancedb._source", None)  # as if lerobot-lancedb were the PyPI 0.3.1
    with pytest.raises(ModuleNotFoundError, match="git\\+https://github.com/lancedb/lerobot-lancedb.git"):
        importlib.import_module(module)
