#!/usr/bin/env python3
"""Compare the legacy FitHBonds and FireCore PN fixed baselines.

The two bindings intentionally run in separate Python processes: both shared
libraries export global C++ state, so loading them together would make a test
of the dynamic loader rather than of the physical model.  This check covers
the common fixed Morse + point-charge Coulomb baseline before a headless
FitHBonds workflow is migrated to the PN library.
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
FIRECORE_DIR = HBOND_DIR / "FireCore"
DEFAULT_XYZ = REPO_DIR / "inputs" / "H2O-A1_H2O-D1-y.xyz"
DEFAULT_DATA = HBOND_DIR / "data"


def zero_h_dofs(path: Path) -> None:
    """Initialize the only active water H values without adding corrections."""
    path.write_text(
        "O_3 3 -1e-12 1e-12 0 0 0 0 0 0 1\n"
        "H_O 3 -1e-12 1e-12 0 0 0 0 0 0 1\n"
    )


def evaluate_legacy(xyz: Path, data_dir: Path, dofs: Path, output: Path, k_morse: float) -> None:
    sys.path.insert(0, str(REPO_DIR))
    from pyBall import FitREQ as fit  # noqa: PLC0415

    fit.clearSamples()
    fit.setVerbosity(0, 0, -1, -1, -1, -1)
    fit.loadTypes(str(data_dir / "ElementTypes.dat"), str(data_dir / "AtomTypes.dat"))
    fit.loadDOFSelection(str(dofs))
    fit.setGlobalParams(kMorse=k_morse, Lepairs=1.0)
    nsamples = fit.loadXYZ(str(xyz), bAddEpairs=False, bOutXYZ=False)
    energies = np.array([fit.evalSampleBaseMorseCoul(i) for i in range(nsamples)])
    fit.clearSamples()
    np.save(output, energies)


def evaluate_pn(xyz: Path, data_dir: Path, dofs: Path, output: Path, k_morse: float) -> None:
    sys.path.insert(0, str(FIRECORE_DIR))
    from pyBall import FitREQ_PN as fit  # noqa: PLC0415

    fit.setVerbosity(0, 0, -1, -1, -1, -1, -1)
    fit.loadTypes(str(data_dir / "ElementTypes.dat"), str(data_dir / "AtomTypes.dat"))
    fit.loadDOFSelection(str(dofs))
    fit.setModel(
        ivdW=4,
        iCoul=1,
        iHbond=0,
        Epairs=-1,
        iEpairs=0,
        kMorse=k_morse,
        Lepairs=1.0,
        bPN=True,
        svdW=1.0,
        sCoul=1.0,
        sHcorr=0.0,
        sEpairs=0.0,
        SRcut=3.0,
    )
    nsamples = fit.loadXYZ(str(xyz), bAddEpairs=False, bOutXYZ=False)
    _, energies, _ = fit.getEs(bOmp=False, bDOFtoTypes=True, bEs=True, bFs=False)
    if len(energies) != nsamples:
        raise RuntimeError(f"PN returned {len(energies)} energies for {nsamples} samples")
    np.save(output, energies)


def child_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--engine", choices=("legacy", "pn"), required=True)
    parser.add_argument("--xyz", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dofs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k-morse", type=float, required=True)


def run_child(engine: str, xyz: Path, data_dir: Path, dofs: Path, output: Path, k_morse: float) -> None:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--engine", engine,
        "--xyz", str(xyz),
        "--data-dir", str(data_dir),
        "--dofs", str(dofs),
        "--output", str(output),
        "--k-morse", str(k_morse),
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode:
        sys.stdout.write(completed.stdout)
        sys.stderr.write(completed.stderr)
        raise SystemExit(f"{engine} evaluator failed with exit status {completed.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xyz", type=Path, default=DEFAULT_XYZ)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--k-morse", type=float, default=1.7)
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--atol", type=float, default=1e-12)
    parser.add_argument("--engine", choices=("legacy", "pn"))
    parser.add_argument("--dofs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.engine:
        required = (args.dofs, args.output)
        if any(value is None for value in required):
            parser.error("--engine requires --dofs and --output")
        if args.engine == "legacy":
            evaluate_legacy(args.xyz, args.data_dir, args.dofs, args.output, args.k_morse)
        else:
            evaluate_pn(args.xyz, args.data_dir, args.dofs, args.output, args.k_morse)
        return

    if not args.xyz.is_file():
        raise SystemExit(f"Missing XYZ input: {args.xyz}")
    for filename in ("AtomTypes.dat", "ElementTypes.dat"):
        if not (args.data_dir / filename).is_file():
            raise SystemExit(f"Missing canonical type table: {args.data_dir / filename}")

    with tempfile.TemporaryDirectory(prefix="fitreq_baseline_parity_") as directory:
        workdir = Path(directory)
        dofs = workdir / "zero_h.dat"
        legacy_path = workdir / "legacy.npy"
        pn_path = workdir / "pn.npy"
        zero_h_dofs(dofs)
        run_child("legacy", args.xyz, args.data_dir, dofs, legacy_path, args.k_morse)
        run_child("pn", args.xyz, args.data_dir, dofs, pn_path, args.k_morse)
        legacy = np.load(legacy_path)
        pn = np.load(pn_path)

    if legacy.shape != pn.shape:
        raise SystemExit(f"sample-count mismatch: legacy={legacy.shape}, PN={pn.shape}")
    delta = pn - legacy
    rmse = float(np.sqrt(np.mean(delta * delta)))
    max_abs = float(np.max(np.abs(delta)))
    print(f"samples: {len(delta)}")
    print(f"baseline RMSE: {rmse:.12e} eV")
    print(f"baseline max |delta|: {max_abs:.12e} eV")
    if not np.allclose(pn, legacy, rtol=args.rtol, atol=args.atol):
        raise SystemExit("baseline parity FAILED")
    print("baseline parity: PASS")


if __name__ == "__main__":
    main()
