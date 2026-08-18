#!/usr/bin/env python3
"""Check PN linear VdW/Hcorr features against the PN physical evaluator."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
HBOND = REPO.parent


def write_dofs(path: Path) -> None:
    path.write_text(
        "O_3 3 -4 0 -1 -1 0 0 0 -0.4 1\n"
        "H_O 3 0 4 1 1 0 0 0 0.3 1\n"
    )


def main() -> None:
    import sys
    sys.path.insert(0, str(REPO))
    from pyBall import FitREQ_PN as fit

    xyz = REPO / "inputs" / "H2O-A1_H2O-D1-y.xyz"
    data = HBOND / "data"
    with tempfile.TemporaryDirectory(prefix="fitreq_pn_vdw_") as directory:
        dofs = Path(directory) / "water_h.dat"
        write_dofs(dofs)
        fit.clearSamples()
        fit.setVerbosity(0, 0, -1, -1, -1, -1, -1)
        fit.loadTypes(str(data / "ElementTypes.dat"), str(data / "AtomTypes.dat"))
        fit.loadDOFSelection(str(dofs))
        nsamples = fit.loadXYZ(str(xyz), bAddEpairs=False, bOutXYZ=False)
        for name, ivdw in (("lj12", 1), ("lj8", 2), ("lj9", 3), ("morse", 4), ("buck", 5)):
            for hkind in (1, 2):
                fit.setGlobalParams(kMorse=1.7, Lepairs=1.0)
                fit.setLinearVdW(ivdw)
                npar = fit.getNLinearCols()
                mapping = fit.getLinearFitsMapping()
                hcol = next(col for kind, _, _, col in mapping if kind == 2)
                phi = np.vstack([fit.evalSamplePhi_HcorrEpair(i, hkind=hkind, npar=npar) for i in range(nsamples)])
                base = np.asarray([fit.evalSampleBaseMorseCoul(i) for i in range(nsamples)])
                fit.setModel(ivdW=ivdw, iCoul=1, iHbond=hkind, Epairs=-1, iEpairs=0, kMorse=1.7, Lepairs=1.0, bPN=True)
                _, physical, _ = fit.getEs(bOmp=False, bDOFtoTypes=True, bEs=True, bFs=False)
                # O_3.H * H_O.H; other real-atom products are non-negative and inactive.
                linear = base + (-0.4 * 0.3) * phi[:, hcol]
                if not np.allclose(physical, linear, rtol=1e-12, atol=1e-12):
                    delta = np.max(np.abs(physical - linear))
                    raise SystemExit(f"{name} H{hkind} parity FAILED: max |delta|={delta:.3e}")
                print(f"{name} H{hkind}: PASS")
        fit.clearSamples()


if __name__ == "__main__":
    main()
