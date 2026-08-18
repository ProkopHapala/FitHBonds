#!/usr/bin/env python3
"""Resumable nonlinear scan around the Hcorr/Epair variable-projection fit.

Each task delegates the actual fit to ``hbond_mixing_gn.py``.  This keeps the
single-model implementation as the diagnostic reference while this driver
handles only model enumeration, restartable storage, and ranking.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np

from hbond_scoring import ranking_key, section_balanced_score


EV_TO_KCAL = 23.060547831
DRIVER = Path(__file__).with_name("hbond_mixing_gn.py")


@dataclass(frozen=True)
class Task:
    basis: str
    lepairs: float
    r0: float
    cutoff: float


def values(text: str, cast: type) -> list:
    return [cast(value) for value in text.split()]


def tag_float(value: float) -> str:
    return f"{value:.3f}".replace("-", "m").replace(".", "p")


def task_name(task: Task, label: str, vdw: str = "morse") -> str:
    return (
        f"{label}__vdW{vdw}__{task.basis}__L{tag_float(task.lepairs)}"
        f"__R{tag_float(task.r0)}__C{tag_float(task.cutoff)}"
    )


def weight_tag(args: argparse.Namespace) -> str:
    return (
        f"Ecut{tag_float(args.energy_cut)}"
        f"__Wamp{tag_float(args.weight_amplitude)}"
        f"__Walpha{tag_float(args.weight_alpha)}"
    )


def valid_result(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            return all(name in data.files for name in ("reference", "model", "fit_mask", "h_values", "sample_section", "epair_type"))
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def result_metrics(path: Path) -> dict[str, Union[float, int]]:
    with np.load(path, allow_pickle=False) as data:
        reference = data["reference"] * EV_TO_KCAL
        model = data["model"] * EV_TO_KCAL
        fit_mask = data["fit_mask"].astype(bool)
        section = data["sample_section"].astype(str)
        angle = data["sample_angle"]
        distance = data["sample_distance"]
    return section_balanced_score(reference, model, fit_mask, section, angle, distance)


def log_tail(path: Path, lines: int = 40) -> str:
    with path.open(errors="replace") as handle:
        content = handle.readlines()
    return "".join(content[-lines:])


def compress_log(path: Path) -> Path:
    """Archive a failed worker log without retaining an uncompressed copy."""
    compressed = path.with_suffix(path.suffix + ".gz")
    with path.open("rb") as source, gzip.open(compressed, "wb") as target:
        shutil.copyfileobj(source, target)
    path.unlink()
    return compressed


def run_task(task: Task, args: argparse.Namespace, output: Path) -> tuple[Path, str]:
    temporary = output.with_suffix(".tmp.npz")
    log_path = output.parent.parent / "logs" / output.with_suffix(".log").name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(DRIVER),
        "--lepairs", str(task.lepairs),
        "--k-morse", str(args.k_morse),
        "--vdw", args.vdw,
        "--basis", task.basis,
        "--r0", str(task.r0),
        "--cutoff", str(task.cutoff),
        "--sr4-m", str(args.sr4_m),
        "--sr4-n", str(args.sr4_n),
        "--h-kind", str(args.h_kind),
        "--energy-cut", str(args.energy_cut),
        "--weight-alpha", str(args.weight_alpha),
        "--weight-amplitude", str(args.weight_amplitude),
        "--iterations", str(args.iterations),
        "--input-dir", str(args.input_dir),
        "--atom-types", str(args.atom_types),
        "--element-types", str(args.element_types),
        "--output", str(temporary),
    ]
    for section in args.section:
        command.extend(("--section", section))
    for hvalue in args.h:
        command.extend(("--h", hvalue))
    for fixed in args.fix_h:
        command.extend(("--fix-h", fixed))
    for value in args.epair:
        command.extend(("--epair", value))
    if task.basis == "baseline":
        command.append("--baseline-only")
    elif task.basis == "hcorr":
        command.append("--hcorr-only")
    elif args.epair_only:
        command.append("--epair-only")

    try:
        with log_path.open("w") as log:
            completed = subprocess.run(command, text=True, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode != 0:
            tail = log_tail(log_path)
            failed_log = compress_log(log_path)
            raise RuntimeError(f"see {failed_log}\n{tail}")
        os.replace(temporary, output)
        # A valid result archive is the durable record for successful fits.
        log_path.unlink(missing_ok=True)
    finally:
        temporary.unlink(missing_ok=True)
    return output, str(log_path)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("fit", "rank", "all"), default="all")
    parser.add_argument("--section", action="append", default=[])
    parser.add_argument("--h", action="append", default=[], metavar="TYPE=VALUE")
    parser.add_argument("--fix-h", action="append", default=[], metavar="TYPE=VALUE")
    parser.add_argument("--epair", action="append", default=[], metavar="TYPE[TERM]=VALUE")
    parser.add_argument("--lepairs-values", help="space-separated values")
    parser.add_argument("--basis", help="space-separated basis names")
    parser.add_argument("--r0-values", help="space-separated values")
    parser.add_argument("--cutoff-values", help="space-separated values")
    parser.add_argument("--label", default="scan")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--k-morse", type=float, default=1.7)
    parser.add_argument("--vdw", choices=("lj12", "lj8", "lj9", "morse", "buck"), default="morse")
    parser.add_argument("--h-kind", choices=("1", "2"), default="1")
    parser.add_argument("--energy-cut", type=float, default=5.0)
    parser.add_argument("--weight-alpha", type=float, default=4.0)
    parser.add_argument("--weight-amplitude", type=float, default=1.0)
    parser.add_argument("--minimum-window", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--sr4-m", type=int, default=2)
    parser.add_argument("--sr4-n", type=int, default=2)
    parser.add_argument("--atom-types", type=Path)
    parser.add_argument("--element-types", type=Path)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epair-only", action="store_true")
    parser.add_argument("--include-hcorr-only", action="store_true")
    parser.add_argument("--include-baseline", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def rank_results(results_dir: Path, outdir: Path) -> None:
    rows = []
    for output in sorted(results_dir.glob("*.npz")):
        if not valid_result(output):
            continue
        with np.load(output, allow_pickle=False) as data:
            task = Task(str(data["basis"].item()), float(data["lepairs"]), float(data["r0"]), float(data["cutoff"]))
            vdw = str(data["vdw"].item()) if "vdw" in data.files else "morse"
        if task.basis == "sr9":
            continue  # Exact SR3 duplicate retained only for plotting old archives.
        score = result_metrics(output)
        rows.append((score, task, vdw, output))
    rows.sort(key=lambda row: ranking_key(row[0]))
    summary = outdir / "ranking.dat"
    with summary.open("w") as handle:
        handle.write("# rank composite_score geometry_failures missing_bound spurious_bound missing_well_penalty spurious_well_penalty rmin_rmse rmin_penalty well_count_mismatch well_position_score well_depth_score emin_rmse map_rmse low_rmse unsafe_score fit_rmse nfit nbound vdw basis lepairs r0 cutoff result\n")
        for rank, (score, task, vdw, output) in enumerate(rows, start=1):
            handle.write(
                f"{rank:5d} {score['composite_score']:15.8f} {score['geometry_failures']:9d} {score['missing_bound']:13d} {score['spurious_bound']:14d} {score['missing_well_penalty']:25.8f} {score['spurious_well_penalty']:26.8f} "
                f"{score['rmin_rmse']:14.8f} {score['rmin_penalty']:12.6f} {score['well_count_mismatch']:19d} {score['well_position_score']:19.6f} {score['well_depth_score']:16.6f} "
                f"{score['emin_rmse']:14.8f} {score['map_rmse']:13.8f} {score['low_rmse']:13.8f} "
                f"{score['unsafe_score']:12.6f} {score['fit_rmse']:13.8f} {score['nfit']:6d} {score['nbound']:6d} "
                f"{vdw:6s} {task.basis:10s} {task.lepairs:7.3f} {task.r0:7.3f} {task.cutoff:7.3f} {output.name}\n"
            )
    print(f"ranking: {len(rows)} models written to {summary}", flush=True)


def fit_results(args: argparse.Namespace, results_dir: Path) -> list[tuple[Task, str]]:
    required = ("section", "h", "lepairs_values", "basis", "r0_values", "cutoff_values", "atom_types", "element_types", "input_dir")
    missing = [name for name in required if not getattr(args, name)]
    if missing:
        raise SystemExit(f"--task fit requires: {', '.join('--' + name.replace('_', '-') for name in missing)}")
    tasks = [
        Task(basis, lepairs, r0, cutoff)
        for basis in values(args.basis, str)
        for lepairs in values(args.lepairs_values, float)
        # SR4 has no R0 parameter; retaining only the first supplied value
        # avoids duplicate calculations with identical physics.
        for r0 in (values(args.r0_values, float)[:1] if basis == "sr4" else values(args.r0_values, float))
        for cutoff in values(args.cutoff_values, float)
    ]
    if args.include_hcorr_only:
        tasks.append(Task("hcorr", 1.0, 1.0, 5.0))
    if args.include_baseline:
        tasks.append(Task("baseline", 1.0, 1.0, 5.0))
    pending: list[tuple[Task, Path]] = []
    for task in tasks:
        output = results_dir / f"{task_name(task, args.label, args.vdw)}__{weight_tag(args)}.npz"
        if not args.force and valid_result(output):
            continue
        pending.append((task, output))
    print(f"scan: total={len(tasks)} cached={len(tasks) - len(pending)} pending={len(pending)} workers={args.workers}", flush=True)

    completed = 0
    failures: list[tuple[Task, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_task, task, args, output): task for task, output in pending}
        for future in concurrent.futures.as_completed(futures):
            task = futures[future]
            completed += 1
            try:
                output, _ = future.result()
                print(f"fit {completed}/{len(pending)}: {output.name}", flush=True)
            except Exception as exc:  # keep independent tasks running
                failures.append((task, str(exc)))
                print(f"ERROR {completed}/{len(pending)}: {task_name(task, args.label, args.vdw)}\n{exc}", file=sys.stderr, flush=True)

    return failures


def main() -> None:
    args = parse_arguments()
    results_dir = args.outdir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    failures = fit_results(args, results_dir) if args.task in ("fit", "all") else []
    if args.task in ("rank", "all"):
        rank_results(results_dir, args.outdir)
    if failures:
        raise SystemExit(f"{len(failures)} task(s) failed; successful results remain cached")


if __name__ == "__main__":
    main()
