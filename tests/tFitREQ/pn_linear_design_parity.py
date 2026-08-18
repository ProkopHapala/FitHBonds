#!/usr/bin/env python3
"""Verify that the PN variable-projection design matches the legacy design.

Each shared library owns global C++ state, so the two implementations run in
separate child interpreters.  This is deliberately a design-matrix test rather
than a fitted-parameter test: it catches any mismatch before the FitHBonds scan
is switched to the canonical PN library.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


REPO_DIR = Path(__file__).resolve().parents[2]
HBOND_DIR = REPO_DIR.parent
XYZ = REPO_DIR / "inputs" / "H2O-A1_H2O-D1-y.xyz"
DATA = HBOND_DIR / "data"


def write_dofs(path: Path) -> None:
    path.write_text(
        "O_3 3 -4 0 -1 -1 0 0 0 -1 1\n"
        "H_O 3 0 4 1 1 0 0 0 1 1\n"
    )


def evaluate(engine: str, dofs: Path, output: Path, sr: int) -> None:
    sys.path.insert(0, str(REPO_DIR))
    if engine == "legacy":
        from pyBall import FitREQ as fit
        fit.setVerbosity(0, 0, -1, -1, -1, -1)
    else:
        from pyBall import FitREQ_PN as fit
        fit.setVerbosity(0, 0, -1, -1, -1, -1, -1)
    fit.clearSamples()
    fit.loadTypes(str(DATA / "ElementTypes.dat"), str(DATA / "AtomTypes.dat"))
    fit.loadDOFSelection(str(dofs))
    fit.setGlobalParams(kMorse=1.7, Lepairs=1.0)
    nsamples = fit.loadXYZ(str(XYZ), bAddEpairs=True, bOutXYZ=False)
    fit.setLinearEpairSR(sr, 1.0, 5.0, 2, 2)
    npar = fit.getNLinearCols()
    mapping = np.asarray(fit.getLinearFitsMapping(), dtype=np.int32)
    phi = np.vstack([fit.evalSamplePhi_HcorrEpair(i, hkind=2, npar=npar) for i in range(nsamples)])
    base = np.asarray([fit.evalSampleBaseMorseCoul(i) for i in range(nsamples)])
    normal, rhs, sumwb2 = fit.buildNormalEqs_HcorrEpair(hkind=2)
    np.savez(output, mapping=mapping, phi=phi, base=base, normal=normal, rhs=rhs, sumwb2=sumwb2)


def run_child(engine: str, dofs: Path, output: Path, sr: int) -> None:
    command = [sys.executable, str(Path(__file__).resolve()), "--engine", engine, "--dofs", str(dofs), "--output", str(output), "--sr", str(sr)]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise SystemExit(f"{engine} evaluator failed with exit status {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("legacy", "pn"))
    parser.add_argument("--dofs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sr", type=int, default=3, choices=range(1, 10))
    args = parser.parse_args()
    if args.engine:
        evaluate(args.engine, args.dofs, args.output, args.sr)
        return
    with tempfile.TemporaryDirectory(prefix="fitreq_linear_parity_") as directory:
        work = Path(directory)
        dofs = work / "water_h.dat"
        old = work / "legacy.npz"
        pn = work / "pn.npz"
        write_dofs(dofs)
        run_child("legacy", dofs, old, args.sr)
        run_child("pn", dofs, pn, args.sr)
        old_data = np.load(old)
        pn_data = np.load(pn)
        for key in ("mapping", "phi", "base", "normal", "rhs", "sumwb2"):
            if not np.allclose(old_data[key], pn_data[key], rtol=1e-12, atol=1e-12):
                delta = np.max(np.abs(old_data[key] - pn_data[key]))
                raise SystemExit(f"linear design parity FAILED for {key}: max |delta|={delta:.3e}")
    print(f"linear design parity SR{args.sr}: PASS")


if __name__ == "__main__":
    main()
