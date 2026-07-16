#!/usr/bin/env python3
"""Small numerical check of the channel-resolved Hcorr/Epair linear design.

This deliberately does not fit a production model.  It verifies that the
streamed C++ normal equations equal an explicitly assembled design matrix for
the first few water-dimer scan configurations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[5]
FIT_DIR = ROOT / "FIT"
REPO_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR))

from pyBall import FitREQ as fit  # noqa: E402


def main() -> None:
    section = "H2O-A1_H2O-D1-y"
    xyz = FIT_DIR / "10-refs" / "xyz" / f"{section}.xyz"
    element_types = FIT_DIR / "data" / "ElementTypes.dat"
    atom_types = FIT_DIR / "data" / "AtomTypes.dat"

    # loadDOFSelection initializes typeREQs.  The initial O_3/H_O H values in
    # AtomTypes.dat have opposite signs, which activates their Hcorr channel.
    dofs = Path("/tmp/fithbonds_linear_design_hcorr.dat")
    dofs.write_text(
        "O_3 3 -4 0 -1 -1 0 0 0 -1\n"
        "H_O 3 0 4 1 1 0 0 0 1\n"
    )

    fit.clearSamples()
    fit.setVerbosity(0, 0, -1, -1, -1, -1)
    fit.loadTypes(str(element_types), str(atom_types))
    fit.loadDOFSelection(str(dofs))
    fit.setGlobalParams(kMorse=1.7, Lepairs=1.0)
    nsamples = fit.loadXYZ(str(xyz), bAddEpairs=True, bOutXYZ=False)
    fit.setEpairBasis(2, 2)
    fit.setLinearEpairCutoff(5.0)

    ncheck = min(24, nsamples)
    npar = fit.getNLinearCols()
    refs = fit.export_Erefs(n=nsamples)
    design = np.vstack([fit.evalSamplePhi_HcorrEpair(i, hkind=1, npar=npar)
                        for i in range(ncheck)])
    target = np.array([refs[i] - fit.evalSampleBaseMorseCoul(i)
                       for i in range(ncheck)])

    # The C++ routine accumulates every sample.  Restrict it to the same rows
    # by using a zero/one weight vector, then restore the default state.
    weights = np.zeros(nsamples)
    weights[:ncheck] = 1.0
    fit.setWeights(weights)
    atwa, atwb, sumwb2 = fit.buildNormalEqs_HcorrEpair(hkind=1)
    fit.setWeights(np.ones(nsamples))

    err_a = np.max(np.abs(atwa - design.T @ design))
    err_b = np.max(np.abs(atwb - design.T @ target))
    err_0 = abs(sumwb2 - target @ target)
    print(f"samples={nsamples} checked={ncheck} columns={npar}")
    print("channel mapping:", fit.getLinearFitsMapping())
    print(f"max |ATWA-A.T@A| = {err_a:.3e}")
    print(f"max |ATWb-A.T@b| = {err_b:.3e}")
    print(f"|sumWB2-b.T@b| = {err_0:.3e}")
    fit.clearSamples()
    if max(err_a, err_b, err_0) > 1e-10:
        raise SystemExit("linear design consistency check failed")


if __name__ == "__main__":
    main()
