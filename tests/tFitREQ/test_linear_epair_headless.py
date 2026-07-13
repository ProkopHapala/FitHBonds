import os
import sys
import tempfile

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(THIS_DIR, '..', '..'))
sys.path.insert(0, REPO_DIR)

from pyBall import FitREQ as fit


DOFS = """E 3 -10.0 10.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0
E_h 3 -10.0 10.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0
"""

XYZ = """6
# n0 3 Etot -0.120000
O_3  0.000  0.000  0.000 -0.834
H_O  0.957  0.000  0.000  0.417
H_O -0.239  0.927  0.000  0.417
O_3  2.800  0.000  0.000 -0.834
H_O  3.757  0.000  0.000  0.417
H_O  2.561  0.927  0.000  0.417
6
# n0 3 Etot -0.080000
O_3  0.000  0.000  0.000 -0.834
H_O  0.957  0.000  0.000  0.417
H_O -0.239  0.927  0.000  0.417
O_3  3.200  0.000  0.000 -0.834
H_O  4.157  0.000  0.000  0.417
H_O  2.961  0.927  0.000  0.417
"""


def main():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False) as f:
        f.write(XYZ)
        xyz_path = f.name
    with tempfile.NamedTemporaryFile(mode='w', suffix='.dat', delete=False) as f:
        f.write(DOFS)
        dof_path = f.name
    try:
        fit.clearSamples()
        fit.loadTypes()
        fit.loadDOFSelection(dof_path)
        fit.setGlobalParams(kMorse=1.8, Lepairs=0.7)
        nsamp = fit.loadXYZ(xyz_path, bAddEpairs=True, bOutXYZ=False)
        assert nsamp == 2, nsamp
        weights = np.array([0.5, 2.0])
        fit.setWeights(weights)

        basis_names = ['polyExp', 'polyGauss', 'smoothstep']
        all_pass = True
        for ibasis, name in enumerate(basis_names, start=1):
            for npow in [2, 4]:
                fit.setEpairBasis(ibasis, npow)
                atwa_cpp, atwb_cpp, sumwb2_cpp = fit.buildNormalEqs_Epair()
                npar = atwb_cpp.size
                assert npar > 0, f'No epair correction columns for basis={name} npow={npow}'
                e_ref = fit.export_Erefs(n=nsamp)
                A = np.vstack([fit.evalSampleCorrectionPhi_Epair(i, npar) for i in range(nsamp)])
                base = np.array([fit.evalSampleBaseAtoms(i) for i in range(nsamp)])
                b = e_ref - base
                atwa_ref = A.T @ (weights[:, None] * A)
                atwb_ref = A.T @ (weights * b)
                sumwb2_ref = np.dot(weights, b * b)

                np.testing.assert_allclose(atwa_cpp, atwa_ref, rtol=1e-12, atol=1e-12,
                    err_msg=f'ATWA mismatch basis={name} npow={npow}')
                np.testing.assert_allclose(atwb_cpp, atwb_ref, rtol=1e-12, atol=1e-12,
                    err_msg=f'ATWb mismatch basis={name} npow={npow}')
                np.testing.assert_allclose(sumwb2_cpp, sumwb2_ref, rtol=1e-12, atol=1e-12,
                    err_msg=f'sumWB2 mismatch basis={name} npow={npow}')
                assert np.allclose(atwa_cpp, atwa_cpp.T), f'ATWA not symmetric basis={name} npow={npow}'
                assert np.all(np.isfinite(atwa_cpp)), f'ATWA not finite basis={name} npow={npow}'
                print(f'PASS basis={name:16s} npow={npow} npar={npar} sumWB2={sumwb2_cpp:.12e}')

        # Also test the backward-compat wrapper (R4blobLorentz name → polyGauss) for backward compat
        fit.setEpairBasis(2, 2)  # polyGauss
        atwa_old, atwb_old, sumwb2_old = fit.buildNormalEqs_EpairR4blobLorentz()
        atwa_gen, atwb_gen, sumwb2_gen = fit.buildNormalEqs_Epair()
        np.testing.assert_allclose(atwa_old, atwa_gen, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(atwb_old, atwb_gen, rtol=1e-14, atol=1e-14)
        print(f'PASS backward compat: R4blobLorentz wrapper == polyGauss dispatcher')
        print(f'ALL {len(basis_names)*2+1} tests passed')
    finally:
        fit.clearSamples()
        os.remove(xyz_path)
        os.remove(dof_path)


if __name__ == '__main__':
    main()
