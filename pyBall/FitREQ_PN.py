"""FitHBonds access to the canonical FireCore FitREQ_PN Python API.

The executed binding is owned by FireCore.  Its relative ``cpp_utils_`` import
resolves to this package, therefore the library is loaded from
``FitHBonds/cpp/Build/libs/Molecular`` after the local CMake build.
"""

from pathlib import Path


_SOURCE = Path(__file__).resolve().parents[2] / "FireCore" / "pyBall" / "FitREQ_PN.py"
if not _SOURCE.is_file():
    raise ImportError(f"Canonical FireCore PN binding is missing: {_SOURCE}")

exec(compile(_SOURCE.read_bytes(), str(_SOURCE), "exec"), globals(), globals())
