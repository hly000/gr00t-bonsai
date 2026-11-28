# SPDX-License-Identifier: Apache-2.0
"""``gr00t-bonsai-data-setup``: install the data layer's dependencies into the current environment.

``pip install "gr00t-bonsai[cloud]"`` cannot do this on its own, because two requirements are not
on PyPI and package metadata can name neither an extra index nor a git URL:

* ``lancedb>=0.42.0b26`` is a prerelease published on LanceDB's own index;
* ``lerobot-lancedb`` is needed at a GitHub commit newer than its PyPI release. Both report
  version 0.3.1, so pip has to be told to replace the PyPI build.

    gr00t-bonsai-data-setup              # install and verify
    gr00t-bonsai-data-setup --check      # only verify
    gr00t-bonsai-data-setup --dry-run    # print the commands
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import importlib.util
import re
import shlex
import shutil
import subprocess
import sys

LANCEDB_INDEX = "https://pypi.fury.io/lancedb/"
# The commit the published runs and CI were checked against.
LEROBOT_LANCEDB_COMMIT = "4cd7a3e42030ff185e3d62ecbf0715c3b6ecae8f"
LEROBOT_LANCEDB_URL = f"git+https://github.com/lancedb/lerobot-lancedb.git@{LEROBOT_LANCEDB_COMMIT}"
MIN_LANCEDB = (0, 42, 0)
# Modules of lerobot-lancedb that exist on GitHub but not in the PyPI 0.3.1 release.
GITHUB_ONLY_MODULES = ("lerobot_lancedb._source", "lerobot_lancedb.mp4_index")
STORAGE_EXTRAS = ("lance", "s3", "gcs")
_EXTRA_MARKER = re.compile(r"""extra\s*==\s*['"]([^'"]+)['"]""")


def extra_requirements(extras: tuple[str, ...] = STORAGE_EXTRAS) -> list[str]:
    """Requirements of this package's data-layer extras, without the self-references between them."""
    found: list[str] = []
    for req in metadata.requires("gr00t-bonsai") or []:
        spec, _, marker = req.partition(";")
        match = _EXTRA_MARKER.search(marker)
        name = re.split(r"[\s\[<>=!~(]", spec.strip(), maxsplit=1)[0].lower().replace("_", "-")
        if match and match.group(1) in extras and name not in ("gr00t-bonsai", "lerobot-lancedb"):
            found.append(spec.strip())
    return found


def _installer() -> tuple[list[str], str]:
    """``(command prefix, flag that allows prereleases)`` for pip, or for uv in an environment without pip."""
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install"], "--pre"
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", sys.executable], "--prerelease=allow"
    raise SystemExit("Neither pip nor uv is available for this Python; install one of them and re-run.")


def install_commands() -> list[list[str]]:
    """Two steps: resolve everything, then replace a lerobot-lancedb that pip considers already satisfied."""
    base, pre = _installer()
    source = f"lerobot-lancedb[s3] @ {LEROBOT_LANCEDB_URL}"
    everything = [*base, pre, "--extra-index-url", LANCEDB_INDEX, *extra_requirements(), "lerobot[dataset]>=0.7.0", source]
    replace = [*base, "--force-reinstall", "--no-deps", f"lerobot-lancedb @ {LEROBOT_LANCEDB_URL}"]
    return [everything, replace]


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def problems() -> list[str]:
    """Empty when the data layer can be imported with new enough dependencies."""
    found: list[str] = []
    try:
        lancedb_version = metadata.version("lancedb")
    except metadata.PackageNotFoundError:
        found.append("lancedb is not installed")
    else:
        if _version_tuple(lancedb_version) < MIN_LANCEDB:
            found.append(f"lancedb {lancedb_version} is older than 0.42.0b26")
    importlib.invalidate_caches()
    for module in GITHUB_ONLY_MODULES:
        try:
            missing = importlib.util.find_spec(module) is None
        except ModuleNotFoundError:
            missing = True
        if missing:
            found.append(f"{module} is missing (lerobot-lancedb is not installed, or is the PyPI build)")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gr00t-bonsai-data-setup", description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="verify the environment without installing")
    parser.add_argument("--dry-run", action="store_true", help="print the install commands without running them")
    args = parser.parse_args(argv)

    if not args.check:
        for command in install_commands():
            print("+ " + " ".join(shlex.quote(part) for part in command), flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True)
        if args.dry_run:
            return 0

    # A fresh interpreter, so that modules imported before the install are not what gets checked.
    if not args.check:
        return subprocess.run([sys.executable, "-m", "gr00t_bonsai.data_setup", "--check"]).returncode
    found = problems()
    for line in found:
        print(f"not ready: {line}")
    if found:
        print("Run gr00t-bonsai-data-setup to fix this.")
        return 1
    print("gr00t-bonsai data layer is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
