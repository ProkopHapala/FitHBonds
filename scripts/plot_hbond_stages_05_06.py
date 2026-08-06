#!/usr/bin/env python3
"""Plot the stage-05 transfer matrix and per-system stage-06 pooled fits."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hbond_scoring import section_balanced_score
from plot_hbond_varpro import EV_TO_KCAL, plot_result


SYSTEMS = ("C4H3NO2-C4H3NO2", "CH2NH-CH2NH", "H2O-H2O", "HBr-HBr", "HCl-HCl", "HCN-HCN", "HCONH2-HCONH2", "HCOOH-HCOOH", "HF-HF", "NH3-NH3")


def plot_matrix(stage5: Path) -> None:
    rows = [line.split() for line in (stage5 / "matrix_scores.dat").read_text().splitlines() if line and not line.startswith("#")]
    settings = [line.split()[0] for line in (stage5 / "matrix_summary.dat").read_text().splitlines() if line and not line.startswith("#")]
    rank = {(row[0], row[1]): int(row[3]) for row in rows}
    matrix = np.asarray([[rank.get((system, setting), np.nan) for setting in settings] for system in SYSTEMS])
    figure, axis = plt.subplots(figsize=(max(14, .48 * len(settings)), 6.5))
    image = axis.imshow(matrix, aspect="auto", cmap="viridis_r", vmin=1, vmax=np.nanmax(matrix))
    axis.set(xticks=np.arange(len(settings)), xticklabels=settings, yticks=np.arange(len(SYSTEMS)), yticklabels=SYSTEMS, xlabel="transferable nonlinear setting", ylabel="homopair", title="Stage 05: within-system rank (1 is best)")
    axis.tick_params(axis="x", rotation=90)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            axis.text(col, row, f"{matrix[row, col]:.0f}", ha="center", va="center", fontsize=6, color="white" if matrix[row, col] > np.nanmax(matrix) * .55 else "black")
    figure.colorbar(image, ax=axis, label="within-system rank")
    figure.tight_layout(); figure.savefig(stage5 / "transferability_rank_heatmap.png", dpi=180); plt.close(figure)


def system_mask(sections: np.ndarray, system: str) -> np.ndarray:
    molecule = system.partition("-")[0]
    return np.asarray([item.startswith(f"{molecule}-") and f"_{molecule}-" in item for item in sections.astype(str)])


def score_text(data: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, str]:
    score = section_balanced_score(data["reference"][mask] * EV_TO_KCAL, data["model"][mask] * EV_TO_KCAL, data["fit_mask"][mask], data["sample_section"][mask].astype(str), data["sample_angle"][mask], data["sample_distance"][mask])
    return {name: str(value) for name, value in score.items()}


def plot_pooled(stage6: Path, input_dir: Path) -> None:
    for result in sorted((stage6 / "results").glob("*.npz")):
        with np.load(result, allow_pickle=False) as loaded:
            # ``relaxed_pairs`` is an object-array diagnostic and is unused by
            # the renderer; leave it out so this stays pickle-free.
            data = {name: loaded[name] for name in loaded.files if name != "relaxed_pairs"}
        nsamples = len(data["reference"])
        for system in SYSTEMS:
            mask = system_mask(data["sample_section"], system)
            if not np.any(mask):
                continue
            root = stage6 / "plots" / result.stem / system
            archive = root / "results" / "pooled.npz"
            archive.parent.mkdir(parents=True, exist_ok=True)
            subset = {name: (value[mask] if value.ndim and value.shape[0] == nsamples else value) for name, value in data.items()}
            subset["section"] = np.unique(data["sample_section"][mask].astype(str))
            np.savez_compressed(archive, **subset)
            score = score_text(data, mask)
            emin = float(np.nanmin(subset["reference"] * EV_TO_KCAL))
            plot_result(1, archive, score, root / "png", input_dir, emin, -emin, "bwr", "symmetric")
            plot_result(1, archive, score, root / "png", input_dir, emin, emin + 2.0, "viridis", "nearmin")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage5", type=Path, required=True)
    parser.add_argument("--stage6", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    plot_matrix(args.stage5)
    plot_pooled(args.stage6, args.input_dir)


if __name__ == "__main__":
    main()
