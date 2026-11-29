# SPDX-License-Identifier: Apache-2.0
"""The data-layer modules explain how to install lerobot-lancedb when its GitHub-only module is missing."""

from __future__ import annotations

import importlib
import sys

import pytest

from gr00t_bonsai import data_setup
from gr00t_bonsai._install_hints import SETUP_COMMAND, raise_for_missing_lerobot_lancedb


def test_hint_replaces_a_missing_lerobot_lancedb_module() -> None:
    original = ModuleNotFoundError("No module named 'lerobot_lancedb._source'", name="lerobot_lancedb._source")
    with pytest.raises(ModuleNotFoundError) as info:
        raise_for_missing_lerobot_lancedb(original)
    assert SETUP_COMMAND in str(info.value)
    assert info.value.name == "lerobot_lancedb._source"
    assert info.value.__cause__ is original


def test_other_missing_modules_are_re_raised_unchanged() -> None:
    original = ModuleNotFoundError("No module named 'pyarrow'", name="pyarrow")
    with pytest.raises(ModuleNotFoundError) as info:
        raise_for_missing_lerobot_lancedb(original)
    assert info.value is original


@pytest.mark.parametrize("module", ["gr00t_bonsai.convert", "gr00t_bonsai.curate", "gr00t_bonsai.vector_curate"])
def test_data_layer_import_shows_the_install_command(module: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # ImportError too: inside an Isaac-GR00T environment lerobot_lancedb is installed but only its reader path imports.
    pytest.importorskip("lerobot_lancedb", exc_type=ImportError)
    for name in [m for m in sys.modules if m in ("gr00t_bonsai.convert", "gr00t_bonsai.curate", "gr00t_bonsai.vector_curate")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "lerobot_lancedb._source", None)  # as if lerobot-lancedb were the PyPI 0.3.1
    with pytest.raises(ModuleNotFoundError, match=SETUP_COMMAND):
        importlib.import_module(module)


@pytest.fixture
def fake_pip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_setup, "_installer", lambda: (["python", "-m", "pip", "install"], ["--pre"]))


def test_setup_commands_use_the_lancedb_index_and_a_pinned_lerobot_lancedb(fake_pip: None) -> None:
    everything, replace = data_setup.install_commands(gr00t=False)
    assert data_setup.LANCEDB_INDEX in everything
    assert any(part.startswith("lancedb>=0.42") for part in everything)
    assert not any(part.startswith("gr00t-bonsai") for part in everything)  # never reinstalls itself
    pinned = f"@{data_setup.LEROBOT_LANCEDB_COMMIT}"
    assert everything[-1].endswith(pinned) and replace[-1].endswith(pinned)
    # PyPI and GitHub builds of lerobot-lancedb share a version number, so the second step must force it.
    assert "--force-reinstall" in replace and "--no-deps" in replace


def test_dry_run_prints_commands_and_installs_nothing(
    fake_pip: None, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_setup.subprocess, "run", lambda *a, **k: pytest.fail("dry run must not run anything"))
    assert data_setup.main(["--dry-run", "--standalone"]) == 0
    out = capsys.readouterr().out
    assert out.count("+ ") == 2 and "lerobot-lancedb" in out


def test_check_reports_the_pypi_build_of_lerobot_lancedb(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_setup.metadata, "version", lambda name: "0.41.0")
    monkeypatch.setattr(data_setup.metadata, "files", lambda name: ["lerobot_lancedb/__init__.py", "lerobot_lancedb/reader.py"])
    assert data_setup.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert "lancedb 0.41.0 is older" in out and "lerobot_lancedb._source is missing" in out


def test_uv_is_used_when_the_environment_has_no_pip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_setup.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(data_setup.shutil, "which", lambda name: "/usr/bin/uv")
    base, pre = data_setup._installer()
    assert base[:3] == ["/usr/bin/uv", "pip", "install"] and "--python" in base and pre[0] == "--prerelease=allow"


def test_cli_prints_one_line_when_the_data_layer_is_missing(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from gr00t_bonsai import _cli

    def missing(name: str):
        raise ModuleNotFoundError("No module named 'lancedb'", name="lancedb")

    monkeypatch.setattr(_cli.importlib, "import_module", missing)
    assert _cli.convert() == 1
    err = capsys.readouterr().err
    assert SETUP_COMMAND in err and "Traceback" not in err


def test_cli_does_not_hide_unrelated_import_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from gr00t_bonsai import _cli

    def missing(name: str):
        raise ModuleNotFoundError("No module named 'somethingelse'", name="somethingelse")

    monkeypatch.setattr(_cli.importlib, "import_module", missing)
    with pytest.raises(ModuleNotFoundError):
        _cli.curate()


def test_gr00t_mode_installs_a_pinned_list_without_dependencies(fake_pip: None) -> None:
    (command,) = data_setup.install_commands(gr00t=True)
    assert "--no-deps" in command and data_setup.LANCEDB_INDEX in command
    packages = [part for part in command if "==" in part or " @ " in part]
    assert all("==" in part or data_setup.LEROBOT_LANCEDB_COMMIT in part for part in packages)
    names = {part.split("==")[0].split(" @ ")[0] for part in packages}
    assert {"lancedb", "lerobot", "lerobot-lancedb", "pytest"} <= names
    # nothing that Isaac-GR00T pins itself may be in the list
    assert not names & {"torch", "transformers", "huggingface-hub", "numpy", "datasets", "pyarrow", "pandas"}


def test_gr00t_mode_is_detected_from_the_installed_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_setup.metadata, "version", lambda name: "1.7.0")
    assert data_setup.in_gr00t_env()

    def missing(name: str):
        raise data_setup.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(data_setup.metadata, "version", missing)
    assert not data_setup.in_gr00t_env()


def test_cli_explains_itself_inside_a_gr00t_environment(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from gr00t_bonsai import _cli

    def broken(name: str):
        raise ImportError("cannot import name 'httpx' from 'huggingface_hub.utils'")

    monkeypatch.setattr(_cli.importlib, "import_module", broken)
    monkeypatch.setattr(data_setup, "in_gr00t_env", lambda: True)
    assert _cli.convert() == 1
    assert "separate environment" in capsys.readouterr().err
    monkeypatch.setattr(data_setup, "in_gr00t_env", lambda: False)
    with pytest.raises(ImportError):
        _cli.convert()
