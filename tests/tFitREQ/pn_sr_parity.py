#!/usr/bin/env python3
"""Compare one fitted SR1--SR9 archive against FireCore FitREQ_PN."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np


REPO_DIR = Path(__file__).resolve().parents[2]
HBOND_DIR = REPO_DIR / "data" / "hbond"
FIRECORE_DIR = REPO_DIR.parents[2] / "FireCore"
sys.path.insert(0, str(FIRECORE_DIR))

from pyBall import FitREQ_PN as fit  # noqa: E402


def write_dofs(result: np.lib.npyio.NpzFile) -> Path:
    basis = str(result["basis"])
    if not basis.startswith("sr") or int(basis[2:]) not in range(1, 10):
        raise ValueError("this diagnostic is restricted to SR1--SR9")

    values: dict[tuple[str, int], float] = {}
    for name, value in zip(result["h_names"].astype(str), result["h_values"], strict=True):
        values[(name, 3)] = float(value)

    epair_names = result["epair_names"].astype(str)
    epair_values = result["epair_values"]
    if basis == "sr4":
        if len(epair_names) % 2:
            raise ValueError("SR4 archive has an odd number of Epair factors")
        for offset in range(0, len(epair_names), 2):
            if epair_names[offset] != epair_names[offset + 1]:
                raise ValueError("SR4 factors are not paired by Epair type")
            values[(epair_names[offset], 0)] = float(epair_values[offset])
            values[(epair_names[offset], 3)] = float(epair_values[offset + 1])
    else:
        for name, value in zip(epair_names, epair_values, strict=True):
            values[(name, 0)] = float(result["r0"])
            values[(name, 3)] = float(value)

    handle = tempfile.NamedTemporaryFile("w", prefix="pn_sr_parity_", suffix=".dat", delete=False)
    for (name, component), value in values.items():
        handle.write(f"{name:8s} {component:d} -100 100 {value:.16g} {value:.16g} 0 0 0 {value:.16g} 1\n")
    handle.close()
    return Path(handle.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--input-dir", type=Path, default=REPO_DIR / "inputs")
    args = parser.parse_args()

    with np.load(args.result, allow_pickle=False) as result:
        basis = str(result["basis"])
        sr = int(basis.removeprefix("sr"))
        dofs = write_dofs(result)
        try:
            fit.setVerbosity(0, 0, -1, -1, -1, -1, -1)
            fit.loadTypes(str(HBOND_DIR / "ElementTypes.dat"), str(HBOND_DIR / "AtomTypes.dat"))
            fit.loadDOFSelection(str(dofs))
            fit.setModel(
                ivdW=4,
                iCoul=1,
                iHbond=1,
                Epairs=1,
                iEpairs=sr,
                kMorse=1.7,
                Lepairs=float(result["lepairs"]),
                bPN=True,
                svdW=1.0,
                sCoul=1.0,
                sHcorr=1.0,
                sEpairs=1.0,
                SRcut=float(result["cutoff"]),
            )
            nsamples = 0
            for section in result["section"].astype(str):
                nsamples += fit.loadXYZ(str(args.input_dir / f"{section}.xyz"), bAddEpairs=True, bAppend=nsamples > 0)
            _, energies, _ = fit.getEs(bOmp=False, bDOFtoTypes=True)
            expected = result["model"]
        finally:
            dofs.unlink(missing_ok=True)

    if len(energies) != len(expected):
        raise RuntimeError(f"sample count mismatch: PN={len(energies)}, archive={len(expected)}")
    delta = energies - expected
    print(f"{args.result.name}")
    print(f"samples: {len(delta)}")
    print(f"RMSE: {np.sqrt(np.mean(delta * delta)) * fit.ev2kcal:.12g} kcal/mol")
    print(f"max |delta|: {np.max(np.abs(delta)) * fit.ev2kcal:.12g} kcal/mol")
    print(f"first delta: {delta[0] * fit.ev2kcal:.12g} kcal/mol")


if __name__ == "__main__":
    main()
