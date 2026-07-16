#!/usr/bin/env python3
"""Compare the FitHBonds fixed atom-only baseline with FIT reference residuals.

This is intentionally a diagnostic, not a fitting driver.  It loads one of the
multi-frame XYZ scans already used by FIT/10-refs, evaluates the fixed Morse +
Coulomb model in FitHBonds with electron pairs disabled, and compares

    E_DFT - E_FitHBonds_baseline

against FIT's *_G_ref_nocoul_novdw.dat target.  The first milestone for the
new fitting path is agreement here; only then should Hcorr/Epair coefficients
be introduced.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np


EV_TO_KCAL = 23.060547831
ROOT = Path(__file__).resolve().parents[5]
FIT_DIR = ROOT / "FIT"
REPO_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR))

from pyBall import FitREQ as fit  # noqa: E402


def read_energy_map(path: Path) -> dict[tuple[float, float], float]:
    values: dict[tuple[float, float], float] = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        angle, distance, energy = map(float, line.split()[:3])
        values[(round(angle, 6), round(distance, 6))] = energy
    return values


def read_xyz_metadata(path: Path) -> list[tuple[float, float, float]]:
    frames: list[tuple[float, float, float]] = []
    with path.open() as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            natoms = int(line)
            comment = handle.readline()
            distance = float(re.search(r"\bx0\s+([-+0-9.Ee]+)", comment).group(1))
            angle = float(re.search(r"\b[yz]\s+([-+0-9.Ee]+)", comment).group(1))
            energy = float(re.search(r"\bEtot\s+([-+0-9.Ee]+)", comment).group(1))
            for _ in range(natoms):
                handle.readline()
            frames.append((angle, distance, energy * EV_TO_KCAL))
    return frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", default="H2O-A1_H2O-D1-y")
    parser.add_argument("--xyz", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--total", type=Path)
    parser.add_argument("--atom-types", type=Path, default=FIT_DIR / "data" / "AtomTypes.dat")
    parser.add_argument("--element-types", type=Path, default=FIT_DIR / "data" / "ElementTypes.dat")
    parser.add_argument("--k-morse", type=float, default=1.7)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    xyz = args.xyz or FIT_DIR / "10-refs" / "xyz" / f"{args.section}.xyz"
    target = args.target or FIT_DIR / "10-refs" / "dat" / f"{args.section}_G_ref_nocoul_novdw.dat"
    total = args.total or FIT_DIR / "10-refs" / "dat" / f"{args.section}_G_ref.dat"
    if not xyz.is_file():
        raise SystemExit(f"Missing scan XYZ: {xyz}")
    if not target.is_file():
        raise SystemExit(f"Missing residual target: {target}")
    if not total.is_file():
        raise SystemExit(f"Missing total reference map: {total}")

    frames = read_xyz_metadata(xyz)
    ref_residual = read_energy_map(target)
    ref_total = read_energy_map(total)
    if not frames:
        raise SystemExit(f"No frames found in {xyz}")

    # Keep Hcorr identically zero: only the fixed Morse+Coulomb baseline belongs
    # in this first comparison.  The file is created in /tmp and never changes
    # the repository's existing DOF selections.
    dof_file = Path("/tmp/fithbonds_baseline_parity_hzero.dat")
    dof_file.write_text(
        "O_3 3 -1e-12 1e-12 -0.5 -0.5 0 0 0 0\n"
        "H_O 3 -1e-12 1e-12  0.5  0.5 0 0 0 0\n"
    )

    fit.clearSamples()
    fit.setVerbosity(0, 0, -1, -1, -1, -1)
    fit.loadTypes(str(args.element_types), str(args.atom_types))
    fit.loadDOFSelection(str(dof_file))
    fit.setGlobalParams(kMorse=args.k_morse, Lepairs=1.0)
    nsamples = fit.loadXYZ(str(xyz), bAddEpairs=False, bOutXYZ=False)
    fit.setup(imodel=2, EvalJ=-1, WriteJ=-1, CheckRepulsion=-1,
              Regularize=-1, AddRegError=-1, Epairs=-1,
              BroadcastFDOFs=-1, UdateDOFbounds=-1, useTypeQ=-1)
    _, baseline_ev, _ = fit.getEs(bOmp=False, bDOFtoTypes=True, bEs=True, bFs=False)
    fit.clearSamples()

    if nsamples != len(frames):
        raise SystemExit(f"FitHBonds loaded {nsamples} samples, XYZ parser found {len(frames)}")

    rows = []
    for index, ((angle, distance, dft_kcal), baseline) in enumerate(zip(frames, baseline_ev, strict=True)):
        key = (round(angle, 6), round(distance, 6))
        if key not in ref_residual or key not in ref_total:
            continue
        if not (np.isfinite(dft_kcal) and np.isfinite(ref_total[key]) and np.isfinite(ref_residual[key])):
            continue
        residual = dft_kcal - baseline * EV_TO_KCAL
        rows.append((index, angle, distance, dft_kcal, ref_total[key], dft_kcal - ref_total[key],
                     baseline * EV_TO_KCAL, residual, ref_residual[key], residual - ref_residual[key]))
    if not rows:
        raise SystemExit("No XYZ frames matched points in the FIT residual map")

    data = np.asarray(rows, dtype=float)
    xyz_error = data[:, 5]
    delta = data[:, 9]
    print(f"Section: {args.section}")
    print(f"Loaded/matched samples: {nsamples}/{len(rows)}")
    print(f"XYZ Etot vs G_ref RMSE: {np.sqrt(np.mean(xyz_error**2)):.6e} kcal/mol")
    print(f"Baseline residual parity RMSE: {np.sqrt(np.mean(delta**2)):.6f} kcal/mol")
    print(f"Baseline residual parity max |delta|: {np.max(np.abs(delta)):.6f} kcal/mol")
    print("# index angle distance XYZ_DFT_kcal G_ref_kcal XYZ_minus_G_ref baseline_kcal residual_kcal FIT_target_kcal delta_kcal")
    for row in rows[:12]:
        print("%5d %8.2f %8.3f %12.6f %12.6f %12.3e %12.6f %12.6f %12.6f %12.6f" % tuple(row))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.output, data,
                   header="index angle distance XYZ_DFT_kcal G_ref_kcal XYZ_minus_G_ref baseline_kcal residual_kcal FIT_target_kcal delta_kcal")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
