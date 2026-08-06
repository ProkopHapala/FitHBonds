"""Section-balanced diagnostics for ranking H-bond potential models."""

from __future__ import annotations

from collections import defaultdict
from typing import Union

import numpy as np
from scipy.signal import find_peaks


E_FLAT = -0.25       # kcal/mol; shallower profiles are treated as unbound
# A lost/model-only minimum becomes a substantial ranking concern only when it
# is appreciably deeper than a nearly flat profile.  Shallow dips still enter
# the continuous Emin and map errors below, but do not become a hard class.
E_RELEVANT_WELL = -0.75  # kcal/mol
R_BOUND = 5.0         # Ang
R_ACCEPTABLE = 0.20   # Ang; geometry is acceptable below this RMSE
HIGH_ENERGY = 5.0     # kcal/mol
UNSAFE_MARGIN = 5.0   # kcal/mol
UNSAFE_SCALE = 20.0   # kcal/mol
WELL_PROMINENCE = 0.05  # kcal/mol; resolves the shallow H2O double well
WELL_SEPARATION = 15.0  # degrees
WELL_ANGLE_SCALE = 15.0  # degrees
WELL_DEPTH_SCALE = 1.0  # kcal/mol

# Composite ranking weights.  They intentionally retain geometry and the
# low-energy map as the dominant terms, while tolerating rmin RMSE <= 0.20 A.
WEIGHT_RMIN = 2.00
WEIGHT_MISSING_WELL = 1.00
WEIGHT_SPURIOUS_WELL = 0.75
WEIGHT_WELL_COUNT = 0.35
WEIGHT_WELL_POSITION = 0.50
WEIGHT_WELL_DEPTH = 0.75
WEIGHT_EMIN = 0.50
WEIGHT_MAP = 0.50
WEIGHT_LOW = 1.50
WEIGHT_UNSAFE = 1.00


def minimum_line(angle: np.ndarray, distance: np.ndarray, energy: np.ndarray) -> dict[float, tuple[float, float]]:
    """Return parabolically interpolated ``(rmin, emin)`` by scan angle."""
    grouped: dict[float, list[tuple[float, float]]] = defaultdict(list)
    for a, r, e in zip(angle, distance, energy):
        if np.isfinite(e):
            grouped[float(a)].append((float(r), float(e)))

    minima: dict[float, tuple[float, float]] = {}
    for a, points in grouped.items():
        points.sort()
        imin = min(range(len(points)), key=lambda index: points[index][1])
        rmin, emin = points[imin]
        if 0 < imin < len(points) - 1:
            x1, y1 = points[imin - 1]
            x2, y2 = points[imin]
            x3, y3 = points[imin + 1]
            denominator = y1 * (x2 - x3) + y2 * (x3 - x1) + y3 * (x1 - x2)
            if abs(denominator) > np.finfo(float).tiny:
                trial_rmin = 0.5 * (y1 * (x2**2 - x3**2) + y2 * (x3**2 - x1**2) + y3 * (x1**2 - x2**2)) / denominator
                trial_emin = (
                    y1 * (trial_rmin - x2) * (trial_rmin - x3) / ((x1 - x2) * (x1 - x3))
                    + y2 * (trial_rmin - x1) * (trial_rmin - x3) / ((x2 - x1) * (x2 - x3))
                    + y3 * (trial_rmin - x1) * (trial_rmin - x2) / ((x3 - x1) * (x3 - x2))
                )
                if np.isfinite(trial_rmin) and np.isfinite(trial_emin):
                    rmin, emin = trial_rmin, trial_emin
        minima[a] = (rmin, emin)
    return minima


def is_bound(rmin: float, emin: float) -> bool:
    return rmin < R_BOUND and emin < E_FLAT


def significant_wells(line: dict[float, tuple[float, float]]) -> list[tuple[float, float]]:
    """Find angular Emin wells while ignoring small grid-scale wiggles."""
    angles = np.asarray(sorted(line), dtype=float)
    energies = np.asarray([line[a][1] for a in angles], dtype=float)
    if len(angles) < 3:
        return []
    spacing = float(np.median(np.diff(angles)))
    minimum_distance = max(1, int(np.ceil(WELL_SEPARATION / spacing))) if spacing > 0.0 else 1
    indices, _ = find_peaks(-energies, prominence=WELL_PROMINENCE, distance=minimum_distance)
    return [(float(angles[index]), float(energies[index])) for index in indices]


def rms(values: list[float]) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if values else 0.0


def section_balanced_score(
    reference: np.ndarray,
    model: np.ndarray,
    fit_mask: np.ndarray,
    section: np.ndarray,
    angle: np.ndarray,
    distance: np.ndarray,
) -> dict[str, Union[float, int]]:
    """Score a model using geometry first, then energetics and safety.

    Continuous quantities are computed per section then averaged, while
    The raw missing/model-only-well counts are diagnostics.  Their ranking
    contribution is continuous and only activates for a well deeper than
    ``E_RELEVANT_WELL``; this avoids a binary classification of shallow dips.
    """
    finite = np.isfinite(reference) & np.isfinite(model)
    error = model - reference
    section_rmin_rmses: list[float] = []
    section_emin_scores: list[float] = []
    section_well_position_scores: list[float] = []
    section_well_depth_scores: list[float] = []
    section_map_scores: list[float] = []
    section_low_scores: list[float] = []
    section_unsafe_scores: list[float] = []
    missing_bound = 0
    spurious_bound = 0
    missing_well_depths: list[float] = []
    spurious_well_depths: list[float] = []
    well_count_mismatch = 0
    n_bound = 0

    for name in dict.fromkeys(section.astype(str)):
        mask = section.astype(str) == name
        refline = minimum_line(angle[mask], distance[mask], reference[mask])
        modline = minimum_line(angle[mask], distance[mask], model[mask])
        ref_wells = significant_wells(refline)
        mod_wells = significant_wells(modline)
        well_count_mismatch += abs(len(ref_wells) - len(mod_wells))
        if len(ref_wells) == len(mod_wells) and ref_wells:
            section_well_position_scores.append(rms([(model_well[0] - ref_well[0]) / WELL_ANGLE_SCALE for ref_well, model_well in zip(ref_wells, mod_wells)]))
            section_well_depth_scores.append(rms([(model_well[1] - ref_well[1]) / WELL_DEPTH_SCALE for ref_well, model_well in zip(ref_wells, mod_wells)]))
        rerrors: list[float] = []
        eerrors: list[float] = []
        for a in sorted(set(refline) & set(modline)):
            ref_rmin, ref_emin = refline[a]
            mod_rmin, mod_emin = modline[a]
            ref_bound = is_bound(ref_rmin, ref_emin)
            mod_bound = is_bound(mod_rmin, mod_emin)
            if ref_bound and not mod_bound:
                missing_bound += 1
                missing_well_depths.append(max(0.0, E_RELEVANT_WELL - ref_emin))
            elif mod_bound and not ref_bound:
                spurious_bound += 1
                spurious_well_depths.append(max(0.0, E_RELEVANT_WELL - mod_emin))
            elif ref_bound and mod_bound:
                n_bound += 1
                rerrors.append(mod_rmin - ref_rmin)
                eerrors.append(mod_emin - ref_emin)
        if rerrors:
            section_rmin_rmses.append(rms(rerrors))
        if eerrors:
            section_emin_scores.append(rms(eerrors))

        valid = mask & finite
        weights = np.where(reference[valid] < 0.0, 4.0, np.where(reference[valid] <= HIGH_ENERGY, 1.0, 0.0))
        if np.any(weights):
            section_map_scores.append(float(np.sqrt(np.sum(weights * error[valid] ** 2) / np.sum(weights))))
        low = valid & (reference <= 0.0)
        if np.any(low):
            section_low_scores.append(float(np.sqrt(np.mean(error[low] ** 2))))
        high = valid & (reference > HIGH_ENERGY)
        if np.any(high):
            unsafe = np.maximum(0.0, reference[high] - model[high] - UNSAFE_MARGIN) / UNSAFE_SCALE
            section_unsafe_scores.append(float(np.sqrt(np.mean(unsafe * unsafe))))

    fit = finite & fit_mask.astype(bool)
    rmin_rmse = float(np.mean(section_rmin_rmses)) if section_rmin_rmses else np.inf
    score: dict[str, Union[float, int]] = {
        "geometry_failures": missing_bound,
        "missing_bound": missing_bound,
        "spurious_bound": spurious_bound,
        "missing_well_penalty": float(np.mean(missing_well_depths)) if missing_well_depths else 0.0,
        "spurious_well_penalty": float(np.mean(spurious_well_depths)) if spurious_well_depths else 0.0,
        "rmin_rmse": rmin_rmse,
        "rmin_penalty": max(0.0, rmin_rmse - R_ACCEPTABLE) / R_ACCEPTABLE,
        "well_count_mismatch": well_count_mismatch,
        # The count mismatch already penalizes a different well topology.  If
        # neither profile contains a resolvable angular well, there is no
        # position/depth discrepancy to add.
        "well_position_score": float(np.mean(section_well_position_scores)) if section_well_position_scores else 0.0,
        "well_depth_score": float(np.mean(section_well_depth_scores)) if section_well_depth_scores else 0.0,
        "emin_rmse": float(np.mean(section_emin_scores)) if section_emin_scores else np.inf,
        "map_rmse": float(np.mean(section_map_scores)) if section_map_scores else np.inf,
        "low_rmse": float(np.mean(section_low_scores)) if section_low_scores else np.inf,
        "unsafe_score": float(np.mean(section_unsafe_scores)) if section_unsafe_scores else 0.0,
        "fit_rmse": float(np.sqrt(np.mean(error[fit] ** 2))) if np.any(fit) else np.inf,
        "nfit": int(np.count_nonzero(fit)),
        "nbound": n_bound,
    }
    score["composite_score"] = (
        WEIGHT_RMIN * float(score["rmin_penalty"])
        + WEIGHT_MISSING_WELL * float(score["missing_well_penalty"])
        + WEIGHT_SPURIOUS_WELL * float(score["spurious_well_penalty"])
        + WEIGHT_WELL_COUNT * float(score["well_count_mismatch"])
        + WEIGHT_WELL_POSITION * float(score["well_position_score"])
        + WEIGHT_WELL_DEPTH * float(score["well_depth_score"])
        + WEIGHT_EMIN * float(score["emin_rmse"])
        + WEIGHT_MAP * float(score["map_rmse"])
        + WEIGHT_LOW * float(score["low_rmse"])
        + WEIGHT_UNSAFE * float(score["unsafe_score"])
    )
    return score


def ranking_key(score: dict[str, Union[float, int]]) -> tuple[Union[float, int], ...]:
    return (
        score["composite_score"],
        score["low_rmse"],
        score["map_rmse"],
        score["fit_rmse"],
    )
