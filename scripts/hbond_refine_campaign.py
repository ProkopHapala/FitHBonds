#!/usr/bin/env python3
"""Select family-preserving H-bond refinement jobs from cached NPZ results."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Optional

import numpy as np

from hbond_scoring import ranking_key, section_balanced_score


EV_TO_KCAL = 23.060547831


def tag(value: float) -> str:
    return f"{value:.3f}".replace("-", "m").replace(".", "p")


def values_around(value: float, delta: float, lower: float = 0.05, upper: Optional[float] = None) -> list[float]:
    values = (max(lower, value - delta), value, value + delta)
    if upper is not None:
        values = tuple(min(upper, item) for item in values)
    return sorted({round(item, 6) for item in values})


def load_candidates(results: Path, prefix: str) -> list[dict]:
    candidates = []
    for path in sorted(results.glob(f"{prefix}*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["model_kind"].item()) != "joint":
                    continue
                basis = str(data["basis"].item())
                if basis == "sr9":
                    continue
                score = section_balanced_score(
                    data["reference"] * EV_TO_KCAL,
                    data["model"] * EV_TO_KCAL,
                    data["fit_mask"],
                    data["sample_section"].astype(str),
                    data["sample_angle"],
                    data["sample_distance"],
                )
                candidates.append({
                    "path": path,
                    "score": score,
                    "hkind": int(data["h_kind"].item()),
                    "basis": basis,
                    "lepairs": float(data["lepairs"]),
                    "r0": float(data["r0"]),
                    "cutoff": float(data["cutoff"]),
                    "kmorse": float(data["k_morse"]),
                    "ecut": float(data["energy_cut"]),
                })
        except (KeyError, OSError, ValueError):
            continue
    return candidates


def choose_by_family(candidates: list[dict], maximum: int) -> list[dict]:
    best: dict[tuple[int, str, float, float], dict] = {}
    for candidate in candidates:
        # Ecut and SRcut represent independent physical branches.  They must
        # not be collapsed before the final family comparison.
        family = candidate["hkind"], candidate["basis"], candidate["ecut"], candidate["cutoff"]
        if family not in best or ranking_key(candidate["score"]) < ranking_key(best[family]["score"]):
            best[family] = candidate
    if maximum < 0:
        return sorted(best.values(), key=lambda candidate: ranking_key(candidate["score"]))
    by_hkind: dict[int, list[dict]] = {}
    for candidate in best.values():
        by_hkind.setdefault(candidate["hkind"], []).append(candidate)
    per_hkind = max(1, maximum // len(by_hkind))
    selected = []
    for hkind in sorted(by_hkind):
        selected.extend(sorted(by_hkind[hkind], key=lambda candidate: ranking_key(candidate["score"]))[:per_hkind])
    return sorted(selected, key=lambda candidate: ranking_key(candidate["score"]))[:maximum]


def command(environment: dict[str, str], runner: Path) -> str:
    pairs = " ".join(f"{key}={shlex.quote(value)}" for key, value in environment.items())
    return f"{pairs} {shlex.quote(str(runner))}"


def write_plan(path: Path, lines: list[str], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n\n" + f"# {title}\n" + "\n".join(lines) + "\n")
    path.chmod(0o755)


def refine_plan(args: argparse.Namespace, candidates: list[dict]) -> list[str]:
    lines = []
    next_prefix = args.next_prefix.rstrip("_")
    for candidate in choose_by_family(candidates, args.max_families):
        lvalues = values_around(candidate["lepairs"], args.l_step)
        rvalues = [candidate["r0"]] if candidate["basis"] == "sr4" else values_around(candidate["r0"], args.r_step, 0.20)
        kvalues = values_around(candidate["kmorse"], args.k_step, args.k_morse_min, args.k_morse_max)
        label = f"{next_prefix}__HcorrH{candidate['hkind']}__{candidate['basis']}__Ecut{tag(candidate['ecut'])}__C{tag(candidate['cutoff'])}__k{tag(candidate['kmorse'])}"
        common = {
            "sysname": args.sysname, "workers": str(args.workers), "task": "fit", "reference_models": "0",
            "task_label": label, "h_kind": str(candidate["hkind"]), "h_scales": "0.20",
            "k_morse": str(candidate["kmorse"]), "energy_cut": str(candidate["ecut"]), "basis": candidate["basis"],
            "cutoff_values": str(candidate["cutoff"]),
        }
        # Axial stencils are intentionally separate: no 3-D Cartesian product.
        lines.append(command({**common, "lepairs_values": " ".join(map(str, lvalues)), "r0_values": str(candidate["r0"])}, args.runner))
        if candidate["basis"] != "sr4":
            lines.append(command({**common, "lepairs_values": str(candidate["lepairs"]), "r0_values": " ".join(map(str, rvalues))}, args.runner))
        for kmorse in kvalues:
            if abs(kmorse - candidate["kmorse"]) < 1e-9:
                continue
            shifted = {**common, "task_label": label.rsplit("__k", 1)[0] + f"__k{tag(kmorse)}", "k_morse": str(kmorse),
                       "lepairs_values": str(candidate["lepairs"]), "r0_values": str(candidate["r0"])}
            lines.append(command(shifted, args.runner))
    return lines


def restart_plan(args: argparse.Namespace, candidates: list[dict]) -> list[str]:
    lines = []
    next_prefix = args.next_prefix.rstrip("_")
    for candidate in choose_by_family(candidates, args.max_families):
        label = f"{next_prefix}__HcorrH{candidate['hkind']}__{candidate['basis']}__Ecut{tag(candidate['ecut'])}__C{tag(candidate['cutoff'])}__k{tag(candidate['kmorse'])}"
        for index, (hstart, estart) in enumerate(mixed_starts(candidate, args)):
            env = {
                "sysname": args.sysname, "workers": str(args.workers), "task": "fit", "reference_models": "0",
                "task_label": label, "start_label": f"S{index:02d}", "h_kind": str(candidate["hkind"]),
                "h_start_values": hstart, "epair_start_values": estart,
                "k_morse": str(candidate["kmorse"]), "energy_cut": str(candidate["ecut"]), "basis": candidate["basis"],
                "lepairs_values": str(candidate["lepairs"]), "r0_values": str(candidate["r0"]), "cutoff_values": str(candidate["cutoff"]),
            }
            lines.append(command(env, args.runner))
    return lines


def hadamard(order: int) -> np.ndarray:
    matrix = np.ones((1, 1), dtype=int)
    while matrix.shape[0] < order:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix


def mixed_starts(candidate: dict, args: argparse.Namespace) -> list[tuple[str, str]]:
    """Return a bounded fractional low/high design over every nonlinear DOF."""
    with np.load(candidate["path"], allow_pickle=False) as data:
        h_names = data["h_names"].astype(str).tolist()
        h_signs = np.sign(data["h_values"]).astype(float)
        epair_names = data["epair_names"].astype(str).tolist()
        if "epair_factor_terms" in data.files:
            basis_terms = data["epair_factor_terms"].astype(int).tolist()
        elif str(data["basis"].item()) == "sr4":
            counts: dict[str, int] = {}
            basis_terms = []
            for name in epair_names:
                basis_terms.append(counts.get(name, 0))
                counts[name] = basis_terms[-1] + 1
        else:
            basis_terms = [0] * len(epair_names)
        epair_signs = np.sign(data["epair_values"]).astype(float)

    # The Epair factors are in eV; use magnitudes comparable with the observed
    # 1--10 kcal/mol correction scale.  Atomic H factors remain dimensionless.
    names = h_names + [f"{name}[{term}]" for name, term in zip(epair_names, basis_terms)]
    signs = np.concatenate((h_signs, epair_signs))
    low = np.concatenate((np.full(len(h_names), args.h_low), np.full(len(epair_names), args.epair_low))) * signs
    high = np.concatenate((np.full(len(h_names), args.h_high), np.full(len(epair_names), args.epair_high))) * signs
    if np.any(signs == 0.0):
        raise ValueError(f"cannot generate starts from zero-valued factors in {candidate['path']}")

    order = 1
    while order < len(names) + 1:
        order *= 2
    patterns = [np.zeros(len(names), dtype=bool)]
    # The first Sylvester-Hadamard column is constant, so omit it.  The next
    # columns vary independently and give a genuine fractional factorial set.
    for row in hadamard(order)[: max(0, args.start_budget - 1)]:
        patterns.append(row[1:len(names) + 1] > 0)
    starts: list[tuple[str, str]] = []
    for pattern in patterns:
        vector = np.where(pattern, high, low)
        htext = " ".join(f"{name}={value:.8g}" for name, value in zip(h_names, vector[:len(h_names)]))
        etext = " ".join(f"{name}={value:.8g}" for name, value in zip(names[len(h_names):], vector[len(h_names):]))
        if (htext, etext) not in starts:
            starts.append((htext, etext))
        if len(starts) >= args.start_budget:
            break
    return starts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("refine", "restart"))
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--sysname", required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-families", type=int, default=8, help="retain at most this many families, balanced across Hcorr kinds; negative keeps all branches")
    parser.add_argument("--next-prefix", default="holiday1", help="prefix for newly generated result labels")
    parser.add_argument("--l-step", type=float, default=0.10)
    parser.add_argument("--r-step", type=float, default=0.25)
    parser.add_argument("--k-step", type=float, default=0.05)
    parser.add_argument("--k-morse-min", type=float, default=1.60)
    parser.add_argument("--k-morse-max", type=float, default=1.80)
    parser.add_argument("--start-budget", type=int, default=8, help="fractional low/high starts per retained branch")
    parser.add_argument("--h-low", type=float, default=0.20)
    parser.add_argument("--h-high", type=float, default=2.00)
    parser.add_argument("--epair-low", type=float, default=0.05, help="Epair initial magnitude in eV")
    parser.add_argument("--epair-high", type=float, default=0.50, help="Epair initial magnitude in eV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates = load_candidates(args.results, args.prefix)
    if not candidates:
        raise SystemExit(f"no usable {args.prefix} results in {args.results}")
    lines = refine_plan(args, candidates) if args.mode == "refine" else restart_plan(args, candidates)
    write_plan(args.output, lines, f"Generated from {args.prefix}: {len(lines)} runner calls")
    print(f"{args.sysname}: selected {len(choose_by_family(candidates, args.max_families))} families; wrote {len(lines)} calls to {args.output}")


if __name__ == "__main__":
    main()
