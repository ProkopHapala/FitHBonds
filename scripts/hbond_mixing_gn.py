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
EV_TO_KCAL = 23.060547831
REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from pyBall import FitREQ_PN as fit  # noqa: E402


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
    for path, section in zip(paths, sections):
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


def factorized_model_and_jacobian(phi: np.ndarray, h_pairs: list[tuple[int, int, int]], epair_terms: list[tuple[int, int, int]], h: np.ndarray, epair: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Hcorr and Epair products with their joint Gauss-Newton Jacobian."""
    model = np.zeros(phi.shape[0])
    jac = np.zeros((phi.shape[0], h.size + epair.size))
    for col, ia, ib in h_pairs:
        feature = phi[:, col]
        model += h[ia] * h[ib] * feature
        if ia == ib:
            jac[:, ia] += 2.0 * h[ia] * feature
        else:
            jac[:, ia] += h[ib] * feature
            jac[:, ib] += h[ia] * feature
    for col, ie, ia in epair_terms:
        feature = phi[:, col]
        model += epair[ie] * h[ia] * feature
        jac[:, ia] += epair[ie] * feature
        jac[:, h.size + ie] += h[ia] * feature
    return model, jac


def weighted_rmse(residual: np.ndarray, weights: np.ndarray) -> float:
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0:
        raise ValueError("sum of fit weights must be positive")
    return float(np.sqrt(np.sum(weights * residual * residual) / weight_sum))


def relaxed_pair_products(phi: np.ndarray, target: np.ndarray, h_pairs: list[tuple[int, int, int]], weights: np.ndarray) -> dict[tuple[int, int], float]:
    """Linear D_ij fit used only as a diagnostic/possible initializer."""
    sqrt_weights = np.sqrt(weights)
    coef = np.linalg.lstsq(phi * sqrt_weights[:, None], target * sqrt_weights, rcond=1e-12)[0]
    return {(ia, ib): float(coef[col]) for col, ia, ib in h_pairs}


def fit_factorized(phi: np.ndarray, target: np.ndarray, weights: np.ndarray, h_pairs: list[tuple[int, int, int]], epair_terms: list[tuple[int, int, int]], h0: np.ndarray, epair0: np.ndarray, niter: int, fixed: dict[int, float], epair_only: bool) -> tuple[np.ndarray, np.ndarray, float]:
    h = h0.copy()
    epair = epair0.copy()
    hsigns = np.sign(h)
    esigns = np.sign(epair)
    if np.any(hsigns == 0.0) or np.any(esigns == 0.0):
        raise ValueError("initial H values must be nonzero so their physical signs are defined")
    free_h = [] if epair_only else [index for index in range(h.size) if index not in fixed]
    free = np.asarray(free_h + [h.size + index for index in range(epair.size)], dtype=int)
    sqrt_weights = np.sqrt(weights)

    for iteration in range(niter):
        model, jac = factorized_model_and_jacobian(phi, h_pairs, epair_terms, h, epair)
        residual = target - model
        rmse = weighted_rmse(residual, weights)

        step = np.zeros(h.size + epair.size)
        if free.size:
            step[free] = np.linalg.lstsq(jac[:, free] * sqrt_weights[:, None], residual * sqrt_weights, rcond=1e-12)[0]
        accepted = False
        scale = 1.0
        for _ in range(16):
            trial_h = h + scale * step[:h.size]
            trial_epair = epair + scale * step[h.size:]
            for index, value in fixed.items():
                trial_h[index] = value
            if np.any(trial_h * hsigns <= 0.0) or np.any(trial_epair * esigns <= 0.0):
                scale *= 0.5
                continue
            trial_model, _ = factorized_model_and_jacobian(phi, h_pairs, epair_terms, trial_h, trial_epair)
            trial_residual = target - trial_model
            trial_rmse = weighted_rmse(trial_residual, weights)
            if trial_rmse < rmse:
                h, epair, rmse = trial_h, trial_epair, trial_rmse
                accepted = True
                break
            scale *= 0.5
        print(f"GN {iteration + 1:2d}: weighted RMSE={rmse * EV_TO_KCAL:.6f} kcal/mol step={scale:.3g}" + ("" if accepted else " (stalled)"))
        if not accepted or np.linalg.norm(scale * step) < 1e-10:
            break

    model, _ = factorized_model_and_jacobian(phi, h_pairs, epair_terms, h, epair)
    residual = target - model
    return h, epair, weighted_rmse(residual, weights)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", action="append", required=True, help="input XYZ section stem; may be repeated")
    parser.add_argument("--h", action="append", required=True, metavar="TYPE=VALUE", help="initial signed H value; may be repeated")
    parser.add_argument("--epair", action="append", metavar="TYPE[TERM]=VALUE", help="initial signed Epair factor; may be repeated")
    parser.add_argument("--fix-h", action="append", metavar="TYPE=VALUE", help="hold an H coefficient fixed to remove mixing-rule scale degeneracy")
    parser.add_argument("--h-kind", choices=("1", "2"), default="1")
    parser.add_argument("--lepairs", type=float, default=1.0)
    parser.add_argument("--k-morse", type=float, default=1.7)
    parser.add_argument("--vdw", choices=("lj12", "lj8", "lj9", "morse", "buck"), default="morse",
                        help="FireCore real-atom VdW baseline used for the linear fit")
    parser.add_argument("--basis", choices=("poly-exp", "poly-gaussian", "smoothstep", "sr1", "sr2", "sr3", "sr4", "sr5", "sr6", "sr7", "sr8", "hcorr", "baseline"), default="sr2")
    parser.add_argument("--basis-pow", type=int, default=2)
    parser.add_argument("--r0", type=float, default=1.0, help="radial scale/peak position for SR bases")
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--sr4-m", type=int, default=2)
    parser.add_argument("--sr4-n", type=int, default=2)
    parser.add_argument("--energy-cut", type=float, default=5.0,
                        help="fit only samples with DFT energy <= this kcal/mol; use a high value to disable the cut")
    parser.add_argument("--weight-alpha", type=float, default=4.0,
                        help="section-wise exponential-weight steepness; alpha=0 gives uniform weights")
    parser.add_argument("--weight-amplitude", type=float, default=1.0,
                        help="blend from uniform weights (0) to full section-wise exponential weights (1)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--epair-only", action="store_true", help="omit Hcorr and hold the supplied atomic H values fixed")
    modes.add_argument("--hcorr-only", action="store_true", help="omit Epair corrections and fit only Hcorr")
    modes.add_argument("--baseline-only", action="store_true", help="use the unmodified Morse+Coulomb baseline")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--input-dir", type=Path, default=REPO_DIR / "inputs")
    parser.add_argument("--atom-types", type=Path, default=REPO_DIR / "data" / "AtomTypes.dat")
    parser.add_argument("--element-types", type=Path, default=REPO_DIR / "data" / "ElementTypes.dat")
    parser.add_argument("--output", type=Path, help="optional NPZ result file")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.weight_alpha < 0.0:
        raise SystemExit("--weight-alpha must be non-negative")
    if not 0.0 <= args.weight_amplitude <= 1.0:
        raise SystemExit("--weight-amplitude must be between 0 and 1")
    hvalues = parse_h_values(args.h)
    epair_start_values = parse_h_values(args.epair) if args.epair else {}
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
        fit.setLinearVdW({"lj12": 1, "lj8": 2, "lj9": 3, "morse": 4, "buck": 5}[args.vdw])
        nsamples = fit.loadXYZ(str(joined), bAddEpairs=True, bOutXYZ=False)
        if nsamples != len(sample_section):
            raise RuntimeError(f"XYZ metadata/sample mismatch: {len(sample_section)} != {nsamples}")
        legacy_basis = {"poly-exp": 1, "poly-gaussian": 2, "smoothstep": 3}
        if args.basis in ("hcorr", "baseline"):
            fit.setLinearEpairSR(1, 1.0, 5.0, args.sr4_m, args.sr4_n)
        elif args.basis in legacy_basis:
            fit.setEpairBasis(legacy_basis[args.basis], args.basis_pow)
            fit.setLinearEpairCutoff(args.cutoff)
        else:
            fit.setLinearEpairSR(int(args.basis[2:]), args.r0, args.cutoff, args.sr4_m, args.sr4_n)

        npar = fit.getNLinearCols()
        mapping = fit.getLinearFitsMapping()
        h_pairs: list[tuple[int, int, int]] = []
        epair_terms: list[tuple[int, int, int]] = []
        epair_label_by_col: dict[int, tuple[str, str, int]] = {}
        epair_factor_index: dict[tuple[str, int], int] = {}
        epair_factor_labels: list[tuple[str, int]] = []
        missing_h_types: set[int] = set()
        basis_columns = 2 if args.basis == "sr4" else (args.basis_pow if args.basis in legacy_basis else 1)
        for kind, type1, type2, col in mapping:
            if kind == 1 and not (args.hcorr_only or args.baseline_only):
                epair_type = names[type1]
                host_type = names[type2]
                parent_type = epair_type[2:] if epair_type.startswith("E_") else ""
                if parent_type not in hvalues:
                    raise SystemExit(f"cannot map Epair type {epair_type} to an active atomic H value")
                if type2 not in h_indices:
                    raise SystemExit(f"Epair host type {host_type} is missing from --h")
                for basis_col in range(col, col + basis_columns):
                    basis_term = basis_col - col
                    factor_key = (epair_type, basis_term)
                    if factor_key not in epair_factor_index:
                        epair_factor_index[factor_key] = len(epair_factor_labels)
                        epair_factor_labels.append(factor_key)
                    epair_terms.append((basis_col, epair_factor_index[factor_key], h_indices[type2]))
                    epair_label_by_col[basis_col] = (epair_type, host_type, basis_term)
            elif kind == 2 and not (args.epair_only or args.baseline_only):
                if type1 in h_indices and type2 in h_indices:
                    h_pairs.append((col, h_indices[type1], h_indices[type2]))
                else:
                    missing_h_types.update((type1, type2))
        if missing_h_types:
            missing_names = ", ".join(names[index] for index in sorted(missing_h_types) if index not in h_indices)
            raise SystemExit(f"--h must include every active Hcorr type; missing: {missing_names}")
        if not h_pairs and not (args.epair_only or args.baseline_only):
            raise SystemExit("no Hcorr type pairs match --h values")

        refs = fit.export_Erefs(n=nsamples)
        phi = np.vstack([fit.evalSamplePhi_HcorrEpair(i, hkind=int(args.h_kind), npar=npar) for i in range(nsamples)])
        base = np.array([fit.evalSampleBaseMorseCoul(i) for i in range(nsamples)])
        target = refs - base
        fit_weights = fit.make_reference_weights(
            refs, sample_section,
            energy_cut=args.energy_cut,
            weight_alpha=args.weight_alpha,
            weight_amplitude=args.weight_amplitude,
            ev_to_kcal=EV_TO_KCAL,
        )
        fit_mask = fit_weights > 0.0
        if not np.any(fit_mask):
            raise SystemExit("selected weighting excluded every sample")

        relaxed = relaxed_pair_products(phi[fit_mask], target[fit_mask], h_pairs, fit_weights[fit_mask]) if h_pairs else {}
        epair0_values: list[float] = []
        used_epair_starts: set[str] = set()
        for name, basis_term in epair_factor_labels:
            # SR4 has two factors per Epair type.  An exact TYPE[TERM]
            # override wins; TYPE=VALUE remains convenient for single-term SRs.
            indexed_name = f"{name}[{basis_term}]"
            if indexed_name in epair_start_values:
                epair0_values.append(epair_start_values[indexed_name])
                used_epair_starts.add(indexed_name)
            elif name in epair_start_values:
                epair0_values.append(epair_start_values[name])
                used_epair_starts.add(name)
            else:
                epair0_values.append(h_parameters[name])
        unused_epair_starts = sorted(set(epair_start_values) - used_epair_starts)
        if unused_epair_starts:
            raise SystemExit("--epair does not match any active Epair factor: " + ", ".join(unused_epair_starts))
        epair0 = np.asarray(epair0_values)
        print(
            f"samples: total={nsamples} fit={np.count_nonzero(fit_mask)} "
            f"Ecut={args.energy_cut:g} kcal/mol exp-amplitude={args.weight_amplitude:g} "
            f"exp-alpha={args.weight_alpha:g} weight-sum={np.sum(fit_weights):.6g} "
            f"columns={npar} epair-factors={len(epair0)}"
        )
        if args.baseline_only:
            print("mode: baseline-only (unmodified Morse+Coulomb)")
        elif args.hcorr_only:
            print("mode: Hcorr-only (Epair corrections omitted)")
        elif args.epair_only:
            print("mode: Epair-only (Hcorr omitted; supplied atomic H values fixed)")
        elif fixed:
            print("fixed H gauge: " + ", ".join(f"{list(hvalues)[index]}={value:g}" for index, value in fixed.items()))
        else:
            print("WARNING: no --fix-h gauge; individual H values may be scale-degenerate")
        print("relaxed H pair products:")
        for (ia, ib), value in relaxed.items():
            print(f"  {list(hvalues)[ia]} * {list(hvalues)[ib]} = {value:.8g}")

        if args.baseline_only:
            h, epair = h0, epair0
            rmse = weighted_rmse(target[fit_mask], fit_weights[fit_mask])
        else:
            h, epair, rmse = fit_factorized(phi[fit_mask], target[fit_mask], fit_weights[fit_mask], h_pairs, epair_terms, h0, epair0, args.iterations, fixed, args.epair_only)
        if not (args.epair_only or args.baseline_only):
            print("final H values:")
            for name, value in zip(hvalues, h):
                print(f"  {name} = {value:.10g}")
        print("final Epair factors:")
        for (name, basis_term), value in zip(epair_factor_labels, epair):
            suffix = "" if basis_columns == 1 else f"[{basis_term}]"
            print(f"  {name}{suffix} = {value:.10g}")
        print(f"final weighted fit RMSE: {rmse * EV_TO_KCAL:.6f} kcal/mol")

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            correction, _ = factorized_model_and_jacobian(phi, h_pairs, epair_terms, h, epair)
            model = base + correction
            epair_columns = np.asarray([col for col, _, _ in epair_terms])
            epair_coefficients = np.asarray([epair[ie] * h[ia] for _, ie, ia in epair_terms])
            np.savez_compressed(args.output, section=np.asarray(args.section), h_names=np.asarray(list(hvalues)), h_values=h,
                                epair_names=np.asarray([name for name, _ in epair_factor_labels]), epair_values=epair,
                                epair_factor_terms=np.asarray([term for _, term in epair_factor_labels]),
                                h_initial=h0, epair_initial=epair0,
                                epair_columns=epair_columns, epair_coefficients=epair_coefficients, reference=refs, baseline=base,
                                model=model, fit_mask=fit_mask, fit_weights=fit_weights, fit_weighted_rmse=rmse,
                                relaxed_pairs=np.asarray(list(relaxed.items()), dtype=object),
                                sample_section=sample_section, sample_angle=sample_angle, sample_distance=sample_distance,
                                basis=args.basis, lepairs=args.lepairs, r0=args.r0, cutoff=args.cutoff,
                                h_kind=args.h_kind, k_morse=args.k_morse, vdw=args.vdw, energy_cut=args.energy_cut,
                                weight_scheme="cut_exp_blend", weight_alpha=args.weight_alpha,
                                weight_amplitude=args.weight_amplitude,
                                model_kind=("baseline" if args.baseline_only else "hcorr" if args.hcorr_only else "epair" if args.epair_only else "joint"),
                                epair_type=np.asarray([epair_label_by_col[col][0] for col in epair_columns]),
                                host_type=np.asarray([epair_label_by_col[col][1] for col in epair_columns]),
                                basis_term=np.asarray([epair_label_by_col[col][2] for col in epair_columns]))
            print(f"wrote {args.output}")
    finally:
        fit.clearSamples()
        dofs.unlink(missing_ok=True)
        joined.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
