#!/usr/bin/env python3
"""Fit Hcorr mixing coefficients and linear Epair channels by Gauss-Newton.

The Hcorr part retains the physical mixing rule H_ij = H_i H_j.  Epair basis
coefficients are eliminated by linear least squares at every H iteration.
This is deliberately headless and uses the FIT water/reference XYZ scans as
input; it does not alter the GUI or its legacy parameter layout.
"""

from __future__ import annotations

import argparse
import re
import tempfile
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear


EV_TO_KCAL = 23.060547831
REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from pyBall import FitREQ as fit  # noqa: E402


def type_names(path: Path) -> list[str]:
    """Mirror AtomTypes.dat order, including the leading wildcard type."""
    names: list[str] = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if len(fields) >= 13:
            names.append(fields[0])
    return names


def type_h_parameters(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and not fields[0].startswith("#") and len(fields) >= 13:
            values[fields[0]] = float(fields[12])
    return values


def parse_h_values(values: list[str]) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in values:
        try:
            name, value = item.split("=", 1)
            result[name] = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid --h value {item!r}; use TYPE=VALUE") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one --h TYPE=VALUE is required")
    return result


def make_dof_file(hvalues: dict[str, float]) -> Path:
    handle = tempfile.NamedTemporaryFile("w", prefix="fithbonds_hmix_", suffix=".dat", delete=False)
    for name, value in hvalues.items():
        # Wide bounds are intentional: sign preservation is handled explicitly
        # by the Gauss-Newton line search below.
        handle.write(f"{name} 3 -10 10 {value:.16g} {value:.16g} 0 0 0 {value:.16g}\n")
    handle.close()
    return Path(handle.name)


def join_xyz(paths: list[Path]) -> Path:
    handle = tempfile.NamedTemporaryFile("wb", prefix="fithbonds_scans_", suffix=".xyz", delete=False)
    for path in paths:
        handle.write(path.read_bytes())
        if not path.read_bytes().endswith(b"\n"):
            handle.write(b"\n")
    handle.close()
    return Path(handle.name)


def scan_metadata(paths: list[Path], sections: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the section and polar coordinates in the same order as loadXYZ."""
    names: list[str] = []
    angles: list[float] = []
    distances: list[float] = []
    for path, section in zip(paths, sections, strict=True):
        with path.open() as handle:
            while True:
                line = handle.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                natoms = int(line.split()[0])
                comment = handle.readline()
                distance = re.search(r"\bx0\s+([-+0-9.Ee]+)", comment)
                angle = re.search(r"\b[yz]\s+([-+0-9.Ee]+)", comment)
                if distance is None or angle is None:
                    raise RuntimeError(f"cannot parse scan coordinate in {path}: {comment.strip()}")
                names.append(section)
                angles.append(float(angle.group(1)))
                distances.append(float(distance.group(1)))
                for _ in range(natoms):
                    handle.readline()
    return np.asarray(names), np.asarray(angles), np.asarray(distances)


def solve_epair(B: np.ndarray, target: np.ndarray, lower: np.ndarray | None, upper: np.ndarray | None) -> np.ndarray:
    if B.shape[1] == 0:
        return np.zeros(0)
    if lower is None or upper is None:
        return np.linalg.lstsq(B, target, rcond=1e-12)[0]
    scales = np.linalg.norm(B, axis=0)
    scales[scales == 0.0] = 1.0
    result = lsq_linear(B / scales, target, bounds=(lower * scales, upper * scales), tol=1e-10)
    return result.x / scales


def h_model_and_jacobian(phi_h: np.ndarray, h_pairs: list[tuple[int, int, int]], h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model = np.zeros(phi_h.shape[0])
    jac = np.zeros((phi_h.shape[0], h.size))
    for col, ia, ib in h_pairs:
        feature = phi_h[:, col]
        model += h[ia] * h[ib] * feature
        if ia == ib:
            jac[:, ia] += 2.0 * h[ia] * feature
        else:
            jac[:, ia] += h[ib] * feature
            jac[:, ib] += h[ia] * feature
    return model, jac


def relaxed_pair_products(phi: np.ndarray, target: np.ndarray, h_pairs: list[tuple[int, int, int]]) -> dict[tuple[int, int], float]:
    """Linear D_ij fit used only as a diagnostic/possible initializer."""
    coef = np.linalg.lstsq(phi, target, rcond=1e-12)[0]
    return {(ia, ib): float(coef[col]) for col, ia, ib in h_pairs}


def fit_mixing(phi: np.ndarray, target: np.ndarray, h_pairs: list[tuple[int, int, int]], epair_cols: list[int], h0: np.ndarray, niter: int, fixed: dict[int, float], lower: np.ndarray | None, upper: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, float]:
    h = h0.copy()
    signs = np.sign(h)
    if np.any(signs == 0.0):
        raise ValueError("initial H values must be nonzero so their physical signs are defined")
    B = phi[:, epair_cols]
    free = np.asarray([index for index in range(h.size) if index not in fixed], dtype=int)

    for iteration in range(niter):
        hcorr, jac = h_model_and_jacobian(phi, h_pairs, h)
        beta = solve_epair(B, target - hcorr, lower, upper)
        residual = target - hcorr - B @ beta
        rmse = float(np.sqrt(np.mean(residual * residual)))

        # This simultaneous solve is Gauss-Newton for H and Epair coefficients.
        # Re-solving beta after each accepted H step implements variable projection.
        step = np.zeros(h.size)
        if free.size:
            step[free] = np.linalg.lstsq(np.column_stack((jac[:, free], B)), residual, rcond=1e-12)[0][:free.size]
        accepted = False
        scale = 1.0
        for _ in range(16):
            trial = h + scale * step
            for index, value in fixed.items():
                trial[index] = value
            if np.any(trial * signs <= 0.0):
                scale *= 0.5
                continue
            trial_hcorr, _ = h_model_and_jacobian(phi, h_pairs, trial)
            trial_beta = solve_epair(B, target - trial_hcorr, lower, upper)
            trial_residual = target - trial_hcorr - B @ trial_beta
            trial_rmse = float(np.sqrt(np.mean(trial_residual * trial_residual)))
            if trial_rmse < rmse:
                h, beta, rmse = trial, trial_beta, trial_rmse
                accepted = True
                break
            scale *= 0.5
        print(f"GN {iteration + 1:2d}: RMSE={rmse * EV_TO_KCAL:.6f} kcal/mol step={scale:.3g}" + ("" if accepted else " (stalled)"))
        if not accepted or np.linalg.norm(scale * step) < 1e-10:
            break

    hcorr, _ = h_model_and_jacobian(phi, h_pairs, h)
    beta = solve_epair(B, target - hcorr, lower, upper)
    residual = target - hcorr - B @ beta
    return h, beta, float(np.sqrt(np.mean(residual * residual)))


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", action="append", required=True, help="input XYZ section stem; may be repeated")
    parser.add_argument("--h", action="append", required=True, metavar="TYPE=VALUE", help="initial signed H value; may be repeated")
    parser.add_argument("--fix-h", action="append", metavar="TYPE=VALUE", help="hold an H coefficient fixed to remove mixing-rule scale degeneracy")
    parser.add_argument("--h-kind", choices=("1", "2"), default="1")
    parser.add_argument("--lepairs", type=float, default=1.0)
    parser.add_argument("--k-morse", type=float, default=1.7)
    parser.add_argument("--basis", choices=("poly-exp", "poly-gaussian", "smoothstep", "sr1", "sr2", "sr3", "sr4", "sr5", "sr6", "sr7", "sr8", "sr9"), default="sr2")
    parser.add_argument("--basis-pow", type=int, default=2)
    parser.add_argument("--r0", type=float, default=1.0, help="radial scale/peak position for SR bases")
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--sr4-m", type=int, default=2)
    parser.add_argument("--sr4-n", type=int, default=2)
    parser.add_argument("--energy-cut", type=float, default=5.0, help="fit only samples with DFT energy <= this kcal/mol")
    parser.add_argument("--epair-only", action="store_true", help="omit Hcorr and fit only the linear Epair channels")
    parser.add_argument("--unbounded-epair", action="store_true", help="allow Epair coefficients of either sign (diagnostic only)")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--input-dir", type=Path, default=REPO_DIR / "inputs")
    parser.add_argument("--atom-types", type=Path, default=REPO_DIR / "data" / "hbond" / "AtomTypes.dat")
    parser.add_argument("--element-types", type=Path, default=REPO_DIR / "data" / "hbond" / "ElementTypes.dat")
    parser.add_argument("--output", type=Path, help="optional NPZ result file")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    hvalues = parse_h_values(args.h)
    fixed_values = parse_h_values(args.fix_h) if args.fix_h else {}
    xyz_paths = [args.input_dir / f"{section}.xyz" for section in args.section]
    missing = [str(path) for path in xyz_paths if not path.is_file()]
    if missing:
        raise SystemExit("missing XYZ scans:\n" + "\n".join(missing))

    names = type_names(args.atom_types)
    h_parameters = type_h_parameters(args.atom_types)
    h_indices: dict[int, int] = {}
    for index, (name, value) in enumerate(hvalues.items()):
        if name not in names:
            raise SystemExit(f"unknown atom type in --h: {name}")
        h_indices[names.index(name)] = index
    h0 = np.asarray(list(hvalues.values()), dtype=float)
    fixed: dict[int, float] = {}
    for name, value in fixed_values.items():
        if name not in hvalues:
            raise SystemExit(f"--fix-h type must also appear in --h: {name}")
        index = list(hvalues).index(name)
        h0[index] = value
        fixed[index] = value

    dofs = make_dof_file(hvalues)
    joined = join_xyz(xyz_paths)
    sample_section, sample_angle, sample_distance = scan_metadata(xyz_paths, args.section)
    try:
        fit.clearSamples()
        fit.setVerbosity(0, 0, -1, -1, -1, -1)
        fit.loadTypes(str(args.element_types), str(args.atom_types))
        fit.loadDOFSelection(str(dofs))
        fit.setGlobalParams(kMorse=args.k_morse, Lepairs=args.lepairs)
        nsamples = fit.loadXYZ(str(joined), bAddEpairs=True, bOutXYZ=False)
        if nsamples != len(sample_section):
            raise RuntimeError(f"XYZ metadata/sample mismatch: {len(sample_section)} != {nsamples}")
        legacy_basis = {"poly-exp": 1, "poly-gaussian": 2, "smoothstep": 3}
        if args.basis in legacy_basis:
            fit.setEpairBasis(legacy_basis[args.basis], args.basis_pow)
            fit.setLinearEpairCutoff(args.cutoff)
        else:
            fit.setLinearEpairSR(int(args.basis[2:]), args.r0, args.cutoff, args.sr4_m, args.sr4_n)

        npar = fit.getNLinearCols()
        mapping = fit.getLinearFitsMapping()
        h_pairs: list[tuple[int, int, int]] = []
        epair_cols: list[int] = []
        epair_sign_by_col: dict[int, float] = {}
        epair_label_by_col: dict[int, tuple[str, str, int]] = {}
        missing_h_types: set[int] = set()
        basis_columns = 2 if args.basis == "sr4" else (args.basis_pow if args.basis in legacy_basis else 1)
        for kind, type1, type2, col in mapping:
            if kind == 1:
                sign = np.sign(h_parameters[names[type1]] * h_parameters[names[type2]])
                if sign == 0.0:
                    raise SystemExit(f"cannot infer Epair channel sign for {names[type1]}-{names[type2]}")
                for basis_col in range(col, col + basis_columns):
                    epair_cols.append(basis_col)
                    epair_sign_by_col[basis_col] = sign
                    epair_label_by_col[basis_col] = (names[type1], names[type2], basis_col - col)
            elif kind == 2 and not args.epair_only:
                if type1 in h_indices and type2 in h_indices:
                    h_pairs.append((col, h_indices[type1], h_indices[type2]))
                else:
                    missing_h_types.update((type1, type2))
        epair_cols = sorted(set(epair_cols))
        if missing_h_types:
            missing_names = ", ".join(names[index] for index in sorted(missing_h_types) if index not in h_indices)
            raise SystemExit(f"--h must include every active Hcorr type; missing: {missing_names}")
        if not h_pairs and not args.epair_only:
            raise SystemExit("no Hcorr type pairs match --h values")

        refs = fit.export_Erefs(n=nsamples)
        phi = np.vstack([fit.evalSamplePhi_HcorrEpair(i, hkind=int(args.h_kind), npar=npar) for i in range(nsamples)])
        base = np.array([fit.evalSampleBaseMorseCoul(i) for i in range(nsamples)])
        target = refs - base
        fit_mask = np.isfinite(refs) & (refs * EV_TO_KCAL <= args.energy_cut)
        if not np.any(fit_mask):
            raise SystemExit("energy cutoff excluded every sample")

        relaxed = relaxed_pair_products(phi[fit_mask], target[fit_mask], h_pairs) if h_pairs else {}
        if args.unbounded_epair:
            lower = upper = None
        else:
            lower = np.asarray([0.0 if epair_sign_by_col[col] > 0.0 else -np.inf for col in epair_cols])
            upper = np.asarray([np.inf if epair_sign_by_col[col] > 0.0 else 0.0 for col in epair_cols])
        print(f"samples: total={nsamples} fit={np.count_nonzero(fit_mask)} columns={npar} epair-columns={len(epair_cols)}")
        if args.epair_only:
            print("mode: Epair-only (Hcorr omitted)")
        elif fixed:
            print("fixed H gauge: " + ", ".join(f"{list(hvalues)[index]}={value:g}" for index, value in fixed.items()))
        else:
            print("WARNING: no --fix-h gauge; individual H values may be scale-degenerate")
        print("relaxed H pair products:")
        for (ia, ib), value in relaxed.items():
            print(f"  {list(hvalues)[ia]} * {list(hvalues)[ib]} = {value:.8g}")

        if args.epair_only:
            h = h0
            beta = solve_epair(phi[fit_mask][:, epair_cols], target[fit_mask], lower, upper)
            residual = target[fit_mask] - phi[fit_mask][:, epair_cols] @ beta
            rmse = float(np.sqrt(np.mean(residual * residual)))
        else:
            h, beta, rmse = fit_mixing(phi[fit_mask], target[fit_mask], h_pairs, epair_cols, h0, args.iterations, fixed, lower, upper)
        if not args.epair_only:
            print("final H values:")
            for name, value in zip(hvalues, h, strict=True):
                print(f"  {name} = {value:.10g}")
        print(f"final fit RMSE: {rmse * EV_TO_KCAL:.6f} kcal/mol")

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            hcorr, _ = h_model_and_jacobian(phi, h_pairs, h)
            model = base + hcorr + phi[:, epair_cols] @ beta
            np.savez_compressed(args.output, section=np.asarray(args.section), h_names=np.asarray(list(hvalues)), h_values=h,
                                epair_columns=np.asarray(epair_cols), epair_coefficients=beta, reference=refs, baseline=base,
                                model=model, fit_mask=fit_mask, relaxed_pairs=np.asarray(list(relaxed.items()), dtype=object),
                                sample_section=sample_section, sample_angle=sample_angle, sample_distance=sample_distance,
                                basis=args.basis, lepairs=args.lepairs, r0=args.r0, cutoff=args.cutoff,
                                epair_type=np.asarray([epair_label_by_col[col][0] for col in epair_cols]),
                                host_type=np.asarray([epair_label_by_col[col][1] for col in epair_cols]),
                                basis_term=np.asarray([epair_label_by_col[col][2] for col in epair_cols]))
            print(f"wrote {args.output}")
    finally:
        fit.clearSamples()
        dofs.unlink(missing_ok=True)
        joined.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
