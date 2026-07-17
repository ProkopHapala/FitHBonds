#!/usr/bin/env python3
"""Resumable nonlinear scan around the Hcorr/Epair variable-projection fit.

Each task delegates the actual fit to ``hbond_mixing_gn.py``.  This keeps the
single-model implementation as the diagnostic reference while this driver
handles only model enumeration, restartable storage, and ranking.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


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


def task_name(task: Task, label: str) -> str:
    return (
        f"{label}__{task.basis}__L{tag_float(task.lepairs)}"
        f"__R{tag_float(task.r0)}__C{tag_float(task.cutoff)}"
    )


def valid_result(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            return all(name in data.files for name in ("reference", "model", "fit_mask", "h_values", "sample_section", "epair_type"))
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def result_metrics(path: Path, minimum_window: float) -> tuple[float, float, int, int]:
    with np.load(path, allow_pickle=False) as data:
        reference = data["reference"] * EV_TO_KCAL
        model = data["model"] * EV_TO_KCAL
        fit_mask = data["fit_mask"].astype(bool)
    error = model - reference
    fit_mask &= np.isfinite(error) & np.isfinite(reference)
    if not np.any(fit_mask):
        return np.inf, np.inf, 0, 0
    low_mask = fit_mask & (reference <= np.min(reference[fit_mask]) + minimum_window)
    rmse = float(np.sqrt(np.mean(error[fit_mask] ** 2)))
    low_rmse = float(np.sqrt(np.mean(error[low_mask] ** 2))) if np.any(low_mask) else np.inf
    return rmse, low_rmse, int(np.count_nonzero(fit_mask)), int(np.count_nonzero(low_mask))


def log_tail(path: Path, lines: int = 40) -> str:
    with path.open(errors="replace") as handle:
        content = handle.readlines()
    return "".join(content[-lines:])


def run_task(task: Task, args: argparse.Namespace, output: Path) -> tuple[Path, str]:
    temporary = output.with_suffix(".tmp.npz")
    log_path = output.parent.parent / "logs" / output.with_suffix(".log").name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(DRIVER),
        "--lepairs", str(task.lepairs),
        "--k-morse", str(args.k_morse),
        "--basis", task.basis,
        "--r0", str(task.r0),
        "--cutoff", str(task.cutoff),
        "--sr4-m", str(args.sr4_m),
        "--sr4-n", str(args.sr4_n),
        "--h-kind", str(args.h_kind),
        "--energy-cut", str(args.energy_cut),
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
            raise RuntimeError(f"see {log_path}\n{log_tail(log_path)}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output, str(log_path)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", action="append", required=True)
    parser.add_argument("--h", action="append", required=True, metavar="TYPE=VALUE")
    parser.add_argument("--fix-h", action="append", default=[], metavar="TYPE=VALUE")
    parser.add_argument("--lepairs-values", required=True, help="space-separated values")
    parser.add_argument("--basis", required=True, help="space-separated basis names")
    parser.add_argument("--r0-values", required=True, help="space-separated values")
    parser.add_argument("--cutoff-values", required=True, help="space-separated values")
    parser.add_argument("--label", default="scan")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--k-morse", type=float, default=1.7)
    parser.add_argument("--h-kind", choices=("1", "2"), default="1")
    parser.add_argument("--energy-cut", type=float, default=5.0)
    parser.add_argument("--minimum-window", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--sr4-m", type=int, default=2)
    parser.add_argument("--sr4-n", type=int, default=2)
    parser.add_argument("--atom-types", type=Path, required=True)
    parser.add_argument("--element-types", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epair-only", action="store_true")
    parser.add_argument("--include-hcorr-only", action="store_true")
    parser.add_argument("--include-baseline", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    tasks = [
        Task(basis, lepairs, r0, cutoff)
        for basis in values(args.basis, str)
        for lepairs in values(args.lepairs_values, float)
        for r0 in values(args.r0_values, float)
        for cutoff in values(args.cutoff_values, float)
    ]
    if args.include_hcorr_only:
        tasks.append(Task("hcorr", 1.0, 1.0, 5.0))
    if args.include_baseline:
        tasks.append(Task("baseline", 1.0, 1.0, 5.0))
    results_dir = args.outdir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[Task, Path]] = []
    for task in tasks:
        output = results_dir / f"{task_name(task, args.label)}.npz"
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
                print(f"ERROR {completed}/{len(pending)}: {task_name(task, args.label)}\n{exc}", file=sys.stderr, flush=True)

    rows = []
    for task in tasks:
        output = results_dir / f"{task_name(task, args.label)}.npz"
        if not valid_result(output):
            continue
        rmse, low_rmse, nfit, nlow = result_metrics(output, args.minimum_window)
        rows.append((low_rmse, rmse, task, nfit, nlow, output))
    rows.sort(key=lambda row: (row[0], row[1]))
    summary = args.outdir / "ranking.dat"
    with summary.open("w") as handle:
        handle.write("# rank low_rmse_kcal rmse_kcal nfit nminimum basis Lepairs R0 cutoff result\n")
        for rank, (low_rmse, rmse, task, nfit, nlow, output) in enumerate(rows, start=1):
            handle.write(
                f"{rank:5d} {low_rmse:14.8f} {rmse:14.8f} {nfit:6d} {nlow:8d} "
                f"{task.basis:10s} {task.lepairs:7.3f} {task.r0:7.3f} {task.cutoff:7.3f} {output.name}\n"
            )
    print(f"ranking: {len(rows)} models written to {summary}", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} task(s) failed; successful results remain cached")


if __name__ == "__main__":
    main()
