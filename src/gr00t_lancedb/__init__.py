# SPDX-License-Identifier: Apache-2.0
"""Deprecated import path for :mod:`gr00t_bonsai`.

``import gr00t_lancedb`` and ``import gr00t_lancedb.submodule`` still work, but
emit a :class:`DeprecationWarning`. New code should import ``gr00t_bonsai``.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
import warnings

warnings.warn(
    "The 'gr00t_lancedb' import path is deprecated and will be removed in a future "
    "release. Import 'gr00t_bonsai' instead.",
    DeprecationWarning,
    stacklevel=2,
)

import gr00t_bonsai as _bonsai  # noqa: E402

__version__ = _bonsai.__version__
__all__ = list(getattr(_bonsai, "__all__", []))


def __getattr__(name: str):
    return getattr(_bonsai, name)


def __dir__() -> list[str]:
    return dir(_bonsai)


class _Gr00tLancedbAliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``gr00t_lancedb.*`` to the already-shipped ``gr00t_bonsai.*`` modules."""

    _PREFIX = "gr00t_lancedb."
    _REAL = "gr00t_bonsai."

    def find_spec(self, fullname, path=None, target=None):  # noqa: ARG002
        if not fullname.startswith(self._PREFIX):
            return None
        real_name = self._REAL + fullname[len(self._PREFIX) :]
        try:
            module = importlib.import_module(real_name)
        except ImportError:
            return None
        return importlib.machinery.ModuleSpec(
            fullname, self, is_package=hasattr(module, "__path__")
        )

    def create_module(self, spec):
        real_name = self._REAL + spec.name[len(self._PREFIX) :]
        return importlib.import_module(real_name)

    def exec_module(self, module):  # noqa: ARG002
        return None


if not any(type(f).__name__ == "_Gr00tLancedbAliasFinder" for f in sys.meta_path):
    sys.meta_path.insert(0, _Gr00tLancedbAliasFinder())
