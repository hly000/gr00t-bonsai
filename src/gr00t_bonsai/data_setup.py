# SPDX-License-Identifier: Apache-2.0
"""``gr00t-bonsai-data-setup``: install the data layer's dependencies into the current environment.

``pip install "gr00t-bonsai[cloud]"`` cannot do this on its own, because two requirements are not
on PyPI and package metadata can name neither an extra index nor a git URL:

* ``lancedb>=0.42.0b26`` is a prerelease published on LanceDB's own index;
* ``lerobot-lancedb`` is needed at a GitHub commit newer than its PyPI release. Both report
  version 0.3.1, so pip has to be told to replace the PyPI build.

    gr00t-bonsai-data-setup              # install and verify
    gr00t-bonsai-data-setup --gr00t      # force the Isaac-GR00T mode (default: detected)

Inside an Isaac-GR00T environment the command switches to a different mode. lerobot declares
``huggingface-hub>=1.31`` and ``numpy>=2`` while GR00T pins ``transformers`` to a release that
needs ``huggingface-hub<1.0`` and ``numpy<2``, so a normal install upgrades those and breaks GR00T.
There it installs a fixed list of packages with ``--no-deps`` (the set the published runs used)
and changes nothing GR00T installed. That is enough to train from a Lance dataset; converting a
dataset needs the full lerobot stack, so run ``gr00t-lance-convert`` from a separate environment.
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
# Added with --no-deps on top of Isaac-GR00T's own `uv sync` (commit 708617f): the package set of the
# published RTX 4090 runs, minus what only the benchmarks used. pytest is for run_online_turbo.sh's
# kernel parity gate.
GR00T_OVERLAY = (
    "lancedb==0.42.0b36",
    "lance-namespace==0.13.0",
    "lance-namespace-urllib3-client==0.13.0",
    "deprecation==2.1.0",
    "lerobot==0.7.0",
    "av==15.1.0",
    "draccus==0.11.5",
    "mergedeep==1.3.4",
    "mypy-extensions==1.2.0",
    "typing-inspect==0.9.0",
    "toml==0.10.2",
    "pyyaml-include==1.4.1",
    "boto3==1.44.12",
    "botocore==1.44.12",
    "jmespath==1.1.0",
    "s3transfer==0.19.3",
    "pytest==9.2.0",
    "iniconfig==2.3.1",
    "pluggy==1.7.0",
)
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


def _installer() -> tuple[list[str], list[str]]:
    """``(command prefix, flags that allow the lancedb prerelease)`` for pip, or for uv in an environment without pip."""
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install"], ["--pre"]
    uv = shutil.which("uv")
    if uv:
        # uv stops at the first index that has a package name; lancedb is on both.
        return [uv, "pip", "install", "--python", sys.executable], ["--prerelease=allow", "--index-strategy", "unsafe-best-match"]
    raise SystemExit("Neither pip nor uv is available for this Python; install one of them and re-run.")


def in_gr00t_env() -> bool:
    """True when Isaac-GR00T is installed in this environment."""
    try:
        metadata.version("gr00t")
    except metadata.PackageNotFoundError:
        return False
    return True


def install_commands(gr00t: bool | None = None) -> list[list[str]]:
    """Standalone: resolve everything, then replace a lerobot-lancedb that pip considers already satisfied.
    Isaac-GR00T environment: one ``--no-deps`` install of a fixed list, so nothing GR00T installed changes."""
    base, pre = _installer()
    if in_gr00t_env() if gr00t is None else gr00t:
        pinned = [*GR00T_OVERLAY, f"lerobot-lancedb @ {LEROBOT_LANCEDB_URL}"]
        return [[*base, "--no-deps", *pre, "--extra-index-url", LANCEDB_INDEX, *pinned]]
    source = f"lerobot-lancedb[s3] @ {LEROBOT_LANCEDB_URL}"
    everything = [*base, *pre, "--extra-index-url", LANCEDB_INDEX, *extra_requirements(), "lerobot[dataset]>=0.7.0", source]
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
    # Look at the installed files instead of importing: in an Isaac-GR00T environment importing
    # lerobot_lancedb pulls in parts of lerobot that the training path never touches and that fail there.
    try:
        files = {str(f) for f in (metadata.files("lerobot-lancedb") or [])}
    except metadata.PackageNotFoundError:
        files = set()
    for module in GITHUB_ONLY_MODULES:
        if module.replace(".", "/") + ".py" not in files:
            found.append(f"{module} is missing (lerobot-lancedb is not installed, or is the PyPI build)")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gr00t-bonsai-data-setup", description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="verify the environment without installing")
    parser.add_argument("--dry-run", action="store_true", help="print the install commands without running them")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gr00t", dest="gr00t", action="store_true", default=None, help="Isaac-GR00T mode: add pinned packages with --no-deps")
    mode.add_argument("--standalone", dest="gr00t", action="store_false", help="full install, for an environment without Isaac-GR00T")
    args = parser.parse_args(argv)

    if not args.check:
        gr00t = in_gr00t_env() if args.gr00t is None else args.gr00t
        if gr00t:
            print("Isaac-GR00T environment: adding pinned packages with --no-deps; GR00T's own packages are not changed.")
        for command in install_commands(gr00t):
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
