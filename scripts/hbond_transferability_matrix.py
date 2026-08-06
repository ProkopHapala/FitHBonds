#!/usr/bin/env python3
"""Build and summarize a cross-system nonlinear-settings transfer matrix."""

from __future__ import annotations

import argparse
import csv
import shlex
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hbond_scoring import ranking_key, section_balanced_score


EV_TO_KCAL = 23.060547831


@dataclass(frozen=True)
class Setting:
    h_kind: int
    basis: str
    lepairs: float
    r0: float
    cutoff: float
    k_morse: float
    energy_cut: float


def tag(value: float) -> str:
    return f"{value:.3f}".replace("-", "m").replace(".", "p")


def load_top_settings(rank_root: Path, top_n: int) -> list[Setting]:
    settings: set[Setting] = set()
    for ranking in sorted(rank_root.glob("*/ranking.dat")):
        rows = [line.split() for line in ranking.read_text().splitlines() if line and not line.startswith("#")]
        for row in rows[:top_n]:
            path = ranking.parent / "results" / row[-1]
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as data:
                if "model_kind" in data.files and str(data["model_kind"].item()) != "joint":
                    continue
                basis = str(data["basis"].item())
                if basis == "sr9":
                    continue
                settings.add(Setting(
                    int(data["h_kind"].item()) if "h_kind" in data.files else 1,
                    basis,
                    float(data["lepairs"]),
                    float(data["r0"]),
                    float(data["cutoff"]),
                    float(data["k_morse"]) if "k_morse" in data.files else 1.7,
                    float(data["energy_cut"]) if "energy_cut" in data.files else 5.0,
                ))
    return sorted(settings, key=lambda item: (item.h_kind, item.basis, item.energy_cut, item.cutoff, item.k_morse, item.lepairs, item.r0))


def write_settings(path: Path, settings: list[Setting]) -> list[tuple[str, Setting]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    identified = [(f"T{index:03d}", setting) for index, setting in enumerate(settings, 1)]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("id", "h_kind", "basis", "lepairs_Ang", "r0_Ang", "srcut_Ang", "k_morse_Ang-1", "energy_cut_kcal"))
        for identifier, setting in identified:
            writer.writerow((identifier, setting.h_kind, setting.basis, setting.lepairs, setting.r0, setting.cutoff, setting.k_morse, setting.energy_cut))
    return identified


def systems(rank_root: Path) -> list[str]:
    return sorted(path.parent.name for path in rank_root.glob("*/ranking.dat"))


def quoted_environment(values: dict[str, str]) -> str:
    return " ".join(f"{key}={shlex.quote(value)}" for key, value in values.items())


def write_plan(path: Path, settings: list[tuple[str, Setting]], system_names: list[str], outdir: Path, runner: Path, workers: int) -> None:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", "", "# Generated cross-system transferability matrix."]
    for system in system_names:
        lines.append(f"mkdir -p {shlex.quote(str(outdir / system))}")
        lines.append("commands=(")
        for identifier, setting in settings:
            label = f"transfer_{identifier}__HcorrH{setting.h_kind}__{setting.basis}__Ecut{tag(setting.energy_cut)}__k{tag(setting.k_morse)}"
            env = {
                "sysname": system, "outdir": str(outdir / system), "task": "fit", "reference_models": "0",
                # Each outer worker runs one independent fit.  Avoid nested
                # process pools by keeping the runner itself single-worker.
                "task_label": label, "workers": "1", "h_kind": str(setting.h_kind), "h_scales": "0.20",
                "basis": setting.basis, "lepairs_values": str(setting.lepairs), "r0_values": str(setting.r0),
                "cutoff_values": str(setting.cutoff), "k_morse": str(setting.k_morse), "energy_cut": str(setting.energy_cut),
            }
            lines.append("  " + shlex.quote(f"{quoted_environment(env)} {shlex.quote(str(runner))}"))
        lines.append(")")
        lines.append(f"printf '%s\\0' \"${{commands[@]}}\" | xargs -0 -r -n1 -P {workers} bash -c")
        lines.append(f"sysname={shlex.quote(system)} outdir={shlex.quote(str(outdir / system))} task=rank {shlex.quote(str(runner))}")
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)


def read_settings(path: Path) -> list[tuple[str, Setting]]:
    with path.open(newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        return [(row["id"], Setting(int(row["h_kind"]), row["basis"], float(row["lepairs_Ang"]), float(row["r0_Ang"]), float(row["srcut_Ang"]), float(row["k_morse_Ang-1"]), float(row["energy_cut_kcal"]))) for row in rows]


def setting_prefix(identifier: str) -> str:
    return f"transfer_{identifier}__"


def score_result(path: Path) -> float:
    with np.load(path, allow_pickle=False) as data:
        score = section_balanced_score(data["reference"] * EV_TO_KCAL, data["model"] * EV_TO_KCAL, data["fit_mask"], data["sample_section"].astype(str), data["sample_angle"], data["sample_distance"])
    return float(score["composite_score"])


def summarize(outdir: Path, settings: list[tuple[str, Setting]], system_names: list[str]) -> None:
    rows: list[tuple[str, str, float]] = []
    by_setting: dict[str, list[float]] = {identifier: [] for identifier, _ in settings}
    for system in system_names:
        system_scores: list[tuple[str, float]] = []
        for identifier, _ in settings:
            paths = list((outdir / system / "results").glob(setting_prefix(identifier) + "*.npz"))
            if len(paths) != 1:
                continue
            value = score_result(paths[0])
            system_scores.append((identifier, value))
            by_setting[identifier].append(value)
        for rank, (identifier, value) in enumerate(sorted(system_scores, key=lambda item: item[1]), 1):
            rows.append((system, identifier, value, rank))
    with (outdir / "matrix_scores.dat").open("w") as handle:
        handle.write("# system setting composite_score within_system_rank\n")
        for system, identifier, value, rank in rows:
            handle.write(f"{system:22s} {identifier:5s} {value:14.8f} {rank:4d}\n")
    ranks: dict[str, list[int]] = {identifier: [] for identifier, _ in settings}
    for _, identifier, _, rank in rows:
        ranks[identifier].append(rank)
    with (outdir / "matrix_summary.dat").open("w") as handle:
        handle.write("# setting mean_within_system_rank mean_composite n_systems h_kind basis Lepairs R0 SRcut kMorse Ecut\n")
        ordered = sorted(settings, key=lambda item: (np.mean(ranks[item[0]]) if ranks[item[0]] else np.inf, np.mean(by_setting[item[0]]) if by_setting[item[0]] else np.inf))
        for identifier, setting in ordered:
            mean_rank = np.mean(ranks[identifier]) if ranks[identifier] else np.inf
            mean_score = np.mean(by_setting[identifier]) if by_setting[identifier] else np.inf
            handle.write(f"{identifier:5s} {mean_rank:23.8f} {mean_score:14.8f} {len(ranks[identifier]):9d} {setting.h_kind:6d} {setting.basis:5s} {setting.lepairs:7.3f} {setting.r0:7.3f} {setting.cutoff:7.3f} {setting.k_morse:7.3f} {setting.energy_cut:7.3f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    settings_file = args.outdir / "settings.tsv"
    if args.summarize:
        summarize(args.outdir, read_settings(settings_file), systems(args.rank_root))
        return
    settings = write_settings(settings_file, load_top_settings(args.rank_root, args.top_n))
    plan = args.outdir / "run_matrix.sh"
    write_plan(plan, settings, systems(args.rank_root), args.outdir, args.runner, args.workers)
    print(f"wrote {len(settings)} transferable settings and {len(settings) * len(systems(args.rank_root))} fits to {plan}")


if __name__ == "__main__":
    main()
