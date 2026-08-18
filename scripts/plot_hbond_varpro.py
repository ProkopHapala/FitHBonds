#!/usr/bin/env python3
"""Render cached variable-projection fits without rerunning any fit."""

from __future__ import annotations

import argparse
import concurrent.futures
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata


EV_TO_KCAL = 23.060547831


def name_float(text: str) -> float:
    return float(text.replace("m", "-").replace("p", "."))


def legacy_parameters(path: Path) -> tuple[str, float, float, float]:
    match = re.search(r"__([^_]+)__L([mp0-9]+)__R([mp0-9]+)__C([mp0-9]+)\.npz$", path.name)
    if match is None:
        raise RuntimeError(f"cannot infer basis parameters from legacy result name {path.name}")
    return match.group(1), name_float(match.group(2)), name_float(match.group(3)), name_float(match.group(4))


def input_metadata(input_dir: Path, sections: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    names, angles, distances = [], [], []
    for section in sections:
        with (input_dir / f"{section}.xyz").open() as handle:
            while line := handle.readline():
                if not line.strip(): continue
                natoms = int(line.split()[0]); comment = handle.readline()
                distance = re.search(r"\bx0\s+([-+0-9.Ee]+)", comment)
                angle = re.search(r"\b[yz]\s+([-+0-9.Ee]+)", comment)
                if distance is None or angle is None: raise RuntimeError(f"cannot parse {section} scan coordinate")
                names.append(section); angles.append(float(angle.group(1))); distances.append(float(distance.group(1)))
                for _ in range(natoms): handle.readline()
    return np.asarray(names), np.asarray(angles), np.asarray(distances)


def map_coordinates(section: str, angle: np.ndarray, distance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    theta = np.radians(angle)
    x = distance * np.cos(theta)
    transverse = distance * np.sin(theta)
    return x, -transverse if section.endswith("-y") else transverse


def short_system_name(path: Path) -> str:
    """Use a compact label for homopairs while preserving heteropair names."""
    sysname = path.parent.parent.name
    molecule1, separator, molecule2 = sysname.partition("-")
    return molecule1 if separator and molecule1 == molecule2 else sysname


def short_section_name(section: str) -> str:
    """Turn ``molecule-A1_molecule-D1-y`` into ``A1-D1-y``."""
    match = re.match(r"^[^-]+-(.+)_[^-]+-(.+)$", section)
    return f"{match.group(1)}-{match.group(2)}" if match else section


def support_mask(section: str, angle: np.ndarray, distance: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    present = {(round(float(a), 6), round(float(r), 6)) for a, r in zip(angle, distance)}
    angles = np.unique(angle)
    radii = np.unique(distance)
    valid = np.zeros((len(angles) - 1, len(radii) - 1), dtype=bool)
    for ia in range(len(angles) - 1):
        for ir in range(len(radii) - 1):
            valid[ia, ir] = all((round(float(a), 6), round(float(r), 6)) in present for a in (angles[ia], angles[ia + 1]) for r in (radii[ir], radii[ir + 1]))
    rho = np.hypot(gx, gy)
    scan_angle = np.degrees(np.arctan2(-gy if section.endswith("-y") else gy, gx))
    inside = (scan_angle >= angles[0]) & (scan_angle <= angles[-1]) & (rho >= radii[0]) & (rho <= radii[-1])
    ia = np.clip(np.searchsorted(angles, scan_angle, side="right") - 1, 0, len(angles) - 2)
    ir = np.clip(np.searchsorted(radii, rho, side="right") - 1, 0, len(radii) - 2)
    return inside & valid[ia, ir]


def project_site(section: str, position: np.ndarray) -> tuple[float, float]:
    return float(position[0]), float(position[2] if section.endswith("-y") else position[1])


def read_sites(input_dir: Path, section: str, lepairs: float) -> list[tuple[float, float, str, bool]]:
    path = input_dir / f"{section}.xyz_epairs.xyz"
    if not path.exists():
        path = input_dir / f"{section}.xyz"
    try:
        with path.open() as handle:
            natoms = int(handle.readline().split()[0])
            comment = handle.readline()
            n0 = int(re.search(r"\bn0\s+(\d+)", comment).group(1))
            atoms = []
            for index in range(natoms):
                fields = handle.readline().split()
                if index < n0:
                    atoms.append((fields[0], np.asarray([float(fields[1]), float(fields[2]), float(fields[3])])))

            core = [(name, position) for name, position in atoms if not name.startswith("E_")]
            sites = [(x, y, name, False) for name, position in core for x, y in [project_site(section, position)]]
            for name, position in atoms:
                if not name.startswith("E_"):
                    continue
                parent = name[2:]
                hosts = [host for host_name, host in core if host_name == parent]
                if not hosts:
                    continue
                host = min(hosts, key=lambda candidate: np.linalg.norm(position - candidate))
                direction = position - host
                length = np.linalg.norm(direction)
                if length <= np.finfo(float).tiny:
                    continue
                x, y = project_site(section, host + lepairs * direction / length)
                sites.append((x, y, name, True))
            return sites
    except (OSError, ValueError, AttributeError):
        return []


def overlay_sites(axis: plt.Axes, input_dir: Path, section: str, lepairs: float) -> None:
    for x, y, label, is_epair in read_sites(input_dir, section, lepairs):
        if not (0.0 <= x <= 5.0 and -5.0 <= y <= 5.0):
            continue
        color = "tab:green" if is_epair else "black"
        axis.scatter(x, y, s=24, c=color, edgecolors="white", linewidths=0.4, zorder=5, clip_on=True)
        axis.text(x + 0.05, y + 0.05, label, fontsize=7, color=color, zorder=6, clip_on=True)


def plot_map(axis: plt.Axes, section: str, angle: np.ndarray, distance: np.ndarray, values: np.ndarray, input_dir: Path, lepairs: float, vmin: float, vmax: float, cmap: str):
    x, y = map_coordinates(section, angle, distance)
    gx, gy = np.meshgrid(np.linspace(0.0, 5.0, 220), np.linspace(-5.0, 5.0, 220))
    grid = griddata(np.column_stack((x, y)), values, (gx, gy), method="linear")
    grid[~support_mask(section, angle, distance, gx, gy)] = np.nan
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad("white")
    image = axis.pcolormesh(gx, gy, grid, shading="auto", cmap=palette, vmin=vmin, vmax=vmax)
    overlay_sites(axis, input_dir, section, lepairs)
    axis.set(xlim=(0, 5), ylim=(-5, 5), aspect="equal", xlabel="X (Ang)", ylabel="Z (Ang)" if section.endswith("-y") else "Y (Ang)")
    return image


def minline(angle: np.ndarray, distance: np.ndarray, energy: np.ndarray) -> np.ndarray:
    grouped: dict[float, list[tuple[float, float]]] = defaultdict(list)
    for a, r, e in zip(angle, distance, energy):
        if np.isfinite(e): grouped[float(a)].append((float(r), float(e)))
    rows = []
    for a, values in sorted(grouped.items()):
        values.sort()
        imin = min(range(len(values)), key=lambda index: values[index][1])
        rmin, emin = values[imin]
        if 0 < imin < len(values) - 1:
            x1, y1 = values[imin - 1]
            x2, y2 = values[imin]
            x3, y3 = values[imin + 1]
            denominator = y1 * (x2 - x3) + y2 * (x3 - x1) + y3 * (x1 - x2)
            if abs(denominator) > np.finfo(float).tiny:
                rmin = 0.5 * (y1 * (x2**2 - x3**2) + y2 * (x3**2 - x1**2) + y3 * (x1**2 - x2**2)) / denominator
                emin = (
                    y1 * (rmin - x2) * (rmin - x3) / ((x1 - x2) * (x1 - x3))
                    + y2 * (rmin - x1) * (rmin - x3) / ((x2 - x1) * (x2 - x3))
                    + y3 * (rmin - x1) * (rmin - x2) / ((x3 - x1) * (x3 - x2))
                )
        rows.append((a, rmin, emin))
    return np.asarray(rows)


def sr_terms(basis: str, r: np.ndarray, r0: float, cutoff: float) -> list[np.ndarray]:
    u = r / cutoff
    smooth = 1.0 - 3.0 * u * u + 2.0 * u * u * u
    inside = r < cutoff
    smooth = np.where(inside, smooth, 0.0)
    if basis == "sr1": return [np.exp(-r / r0) * smooth]
    if basis == "sr2": return [np.exp(-(r / r0) ** 2) * smooth]
    if basis in ("sr3", "sr9"): return [smooth / np.cosh(r / r0)]
    if basis == "sr4":
        v = np.where(inside, 1.0 - u * u, 0.0)
        return [v ** 2, u ** 2 * v ** 2]
    if basis == "sr7": return [smooth / (1.0 + (r / r0) ** 2)]
    if basis == "sr6":
        t = np.where(r < r0, 1.0 - r / r0, (r - r0) / (cutoff - r0))
        return [np.where(inside, 1.0 - 10*t**3 + 15*t**4 - 6*t**5, 0.0)]
    if basis == "sr5":
        a = r0 / cutoff; f1 = (1.0-u)**2; f2 = 16*u*u*f1
        return [np.where(inside, (1.0-a)*f1+a*f2, 0.0)]
    if basis == "sr8":
        a = r0 / cutoff; q = 1.0 - (u-a)**2
        return [np.where(inside, q*q*(1.0-u)**2, 0.0)]
    raise ValueError(f"unsupported plotted basis {basis}")


def plot_result(rank: int, path: Path, score: dict[str, str], outdir: Path, input_dir: Path, vmin: float, vmax: float, cmap: str, suffix: str) -> None:
    with np.load(path, allow_pickle=False) as z:
        reference = z["reference"] * EV_TO_KCAL; model = z["model"] * EV_TO_KCAL; fit_mask = z["fit_mask"].astype(bool)
        if "sample_section" in z.files:
            section = z["sample_section"].astype(str); angle = z["sample_angle"]; distance = z["sample_distance"]
            basis = str(z["basis"].item()); lepairs = float(z["lepairs"]); r0 = float(z["r0"]); cutoff = float(z["cutoff"])
            vdw = str(z["vdw"].item()) if "vdw" in z.files else "morse"
            h_kind = str(z["h_kind"].item()) if "h_kind" in z.files else "1"
            model_kind = str(z["model_kind"].item()) if "model_kind" in z.files else "joint"
            coefficient = z["epair_coefficients"]; etype = z["epair_type"].astype(str); host = z["host_type"].astype(str); term = z["basis_term"]
            h_names = z["h_names"].astype(str); h_values = z["h_values"]
            epair_names = z["epair_names"].astype(str) if "epair_names" in z.files else np.asarray([], dtype=str)
            epair_values = z["epair_values"] if "epair_values" in z.files else np.asarray([])
        else:
            sections = [str(item) for item in z["section"]]
            section, angle, distance = input_metadata(input_dir, sections)
            if len(section) != len(reference): raise RuntimeError(f"legacy result/input sample mismatch for {path.name}")
            basis, lepairs, r0, cutoff = legacy_parameters(path)
            vdw = "morse"
            h_kind = "1"; model_kind = "joint"
            coefficient = np.asarray([]); etype = host = np.asarray([], dtype=str); term = np.asarray([], dtype=int)
            h_names = np.asarray([], dtype=str); h_values = np.asarray([])
            epair_names = np.asarray([], dtype=str); epair_values = np.asarray([])
    sections = list(dict.fromkeys(section))
    finite = np.isfinite(reference) & np.isfinite(model)
    emin = float(np.min(reference[finite])); diff = model - reference
    fig, axes = plt.subplots(len(sections) + 1, 5, figsize=(18, 4.5 * (len(sections) + 1)), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1]})
    fig.subplots_adjust(top=.96, bottom=.04, left=.06, right=.94, hspace=.18, wspace=.02)
    corr = axes[0, 0]
    corr.scatter(reference[~fit_mask], model[~fit_mask], s=5, color="0.7", alpha=.2, label="excluded")
    corr.scatter(reference[fit_mask], model[fit_mask], s=6, color="tab:blue", alpha=.45, label="fit set")
    lo = min(0.0, float(np.nanmin(np.r_[reference, model])))
    hi = 100.0
    global_rmse = float(np.sqrt(np.mean(diff[finite] ** 2)))
    fit_rmse = float(np.sqrt(np.mean(diff[fit_mask & finite] ** 2)))
    corr.plot((lo, hi), (lo, hi), color="0.3"); corr.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="total DFT energy (kcal/mol)", ylabel="total model energy (kcal/mol)", title=f"RMSE all={global_rmse:.3f} kcal/mol\nfit={fit_rmse:.3f} kcal/mol"); corr.set_box_aspect(1)
    corr.legend(frameon=False, fontsize=8)
    function = axes[0, 1]
    if len(coefficient):
        r = np.linspace(0, 7, 500); terms = sr_terms(basis, r, r0, cutoff)
        for pair in sorted(set(zip(etype, host))):
            value = np.zeros_like(r)
            for c, e, h, t in zip(coefficient, etype, host, term):
                if (e, h) == pair: value += c * EV_TO_KCAL * terms[int(t)]
            function.plot(r, value, label=f"{pair[0]}-{pair[1]}")
        function.axhline(0, color="0.5", lw=.8); function.legend(frameon=False, fontsize=7)
    else:
        function.text(.5, .5, "No Epair correction", ha="center", va="center", transform=function.transAxes)
    function.set(xlabel="Epair-host distance (Ang)", ylabel="pair correction (kcal/mol)", title="Fitted Epair functions"); function.yaxis.tick_right(); function.yaxis.set_label_position("right"); function.grid(alpha=.2)
    parameters = axes[0, 3]
    parameters.axis("off")
    if model_kind == "baseline":
        parameter_lines = ["No fitted parameters", "Morse + Coulomb only"]
    else:
        parameter_lines = ["Optimized parameters" if model_kind != "epair" else "Fixed parameters", "atomic H [.]" ]
        parameter_lines.extend(f"  {name:<8s} {value:+.5f}" for name, value in zip(h_names, h_values))
    if len(epair_values):
        parameter_lines.append("Epair amplitudes [kcal/mol]")
        if basis == "sr4":
            for offset in range(0, len(epair_values), 2):
                parameter_lines.append(f"  {epair_names[offset]}.R {epair_values[offset] * EV_TO_KCAL:+.5f}")
                parameter_lines.append(f"  {epair_names[offset]}.H {epair_values[offset + 1] * EV_TO_KCAL:+.5f}")
        else:
            parameter_lines.extend(f"  {name:<8s} {value * EV_TO_KCAL:+.5f}" for name, value in zip(epair_names, epair_values))
    parameters.text(.02, .98, "\n".join(parameter_lines), va="top", ha="left", fontsize=12, family="monospace", transform=parameters.transAxes)
    axes[0, 2].axis("off")
    diagnostics = axes[0, 4]
    diagnostics.axis("off")
    diagnostic_lines = [
        "Ranking diagnostics",
        f"composite score     {float(score.get('composite_score', float('nan'))):.3f}",
        f"missing DFT wells   {score.get('geometry_failures', '?')}",
        f"model-only wells    {score.get('spurious_bound', '?')}",
        f"missing-well pen.   {float(score.get('missing_well_penalty', 0.0)):.3f}",
        f"model-only pen.     {float(score.get('spurious_well_penalty', 0.0)):.3f}",
        f"rmin RMSE           {float(score.get('rmin_rmse', float('nan'))):.3f} Ang",
        f"rmin penalty        {float(score.get('rmin_penalty', float('nan'))):.3f}",
        f"well-count mismatch {score.get('well_count_mismatch', '?')}",
        f"well position score {float(score.get('well_position_score', float('nan'))):.3f}",
        f"well depth score    {float(score.get('well_depth_score', float('nan'))):.3f}",
        f"emin RMSE           {float(score.get('emin_rmse', float('nan'))):.3f} kcal/mol",
        f"map RMSE            {float(score.get('map_rmse', float('nan'))):.3f} kcal/mol",
        f"low RMSE            {float(score.get('low_rmse', float('nan'))):.3f} kcal/mol",
        f"unsafe score        {float(score.get('unsafe_score', float('nan'))):.3f}",
    ]
    diagnostics.text(.02, .98, "\n".join(diagnostic_lines), va="top", ha="left", fontsize=10, family="monospace", transform=diagnostics.transAxes)
    energy_image = difference_image = None
    for row, name in enumerate(sections, 1):
        mask = section == name; a, d = angle[mask], distance[mask]
        refline, modline = minline(a, d, reference[mask]), minline(a, d, model[mask])
        axes[row, 0].plot(refline[:,0], refline[:,1], "-o", ms=2, color="black", label="DFT"); axes[row, 0].plot(modline[:,0], modline[:,1], "-o", ms=2, color="tab:red", label="model")
        label = short_section_name(name)
        axes[row, 0].set(xlabel="angle (deg)", ylabel="rmin (Ang)", title=f"{label} | rmin", xlim=(-90,90), ylim=(1.4,5.0)); axes[row, 0].set_box_aspect(2); axes[row, 0].grid(alpha=.2)
        axes[row, 1].plot(refline[:,0], refline[:,2], "-o", ms=2, color="black", label="DFT"); axes[row, 1].plot(modline[:,0], modline[:,2], "-o", ms=2, color="tab:red", label="model")
        axes[row, 1].set(xlabel="angle (deg)", ylabel="emin (kcal/mol)", title=f"{label} | emin", xlim=(-90,90)); axes[row, 1].set_box_aspect(2); axes[row, 1].grid(alpha=.2); axes[row,1].legend(frameon=False,fontsize=7)
        energy_image = plot_map(axes[row,2], name, a, d, reference[mask], input_dir, lepairs, vmin, vmax, cmap); axes[row,2].set_title(f"{label} | DFT")
        energy_image = plot_map(axes[row,3], name, a, d, model[mask], input_dir, lepairs, vmin, vmax, cmap); axes[row,3].set_title(f"{label} | model")
        difference_image = plot_map(axes[row,4], name, a, d, diff[mask], input_dir, lepairs, vmin, vmax, cmap); axes[row,4].set_title(f"{label} | model - DFT")
    fig.colorbar(energy_image, ax=axes[1:,2:], shrink=.7, label="energy / model - DFT (kcal/mol)")
    if model_kind == "baseline":
        title = f"{vdw.upper()} + Coulomb baseline"
    elif model_kind == "hcorr":
        title = f"Hcorr H{h_kind}"
    else:
        mode = "Epair-only" if model_kind == "epair" else f"Hcorr H{h_kind} + Epair"
        title = f"{vdw.upper()}  {mode} {basis.upper()}  LEpairs={lepairs:.2f} Ang  R0={r0:.2f} Ang  SRcut={cutoff:.2f} Ang"
    fig.suptitle(f"{short_system_name(path)}  {title}")
    outdir.mkdir(parents=True, exist_ok=True); fig.savefig(outdir / f"rank{rank:03d}__{path.stem}-{suffix}.png", dpi=160); plt.close(fig)


def plot_one(rank: int, path: Path, score: dict[str, str], outdir: Path, input_dir: Path) -> str:
    with np.load(path, allow_pickle=False) as data:
        emin = float(np.nanmin(data["reference"] * EV_TO_KCAL))
    plot_result(rank, path, score, outdir, input_dir, emin, -emin, "bwr", "symmetric")
    plot_result(rank, path, score, outdir, input_dir, emin, emin + 2.0, "viridis", "nearmin")
    return f"rank{rank:03d} {path.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--ranking", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--best-n", type=int, default=24)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    ranked: list[tuple[int, Path, dict[str, str]]] = []
    columns: list[str] | None = None
    for line in args.ranking.read_text().splitlines():
        if line.startswith("#"):
            columns = line[1:].split()
            continue
        if not line.strip():
            continue
        fields = line.split()
        if columns is None or len(fields) != len(columns):
            raise SystemExit(f"Cannot parse ranking row: {line}")
        ranked.append((int(fields[0]), args.results_dir / fields[-1], dict(zip(columns, fields))))
    files = [(rank, path, score) for rank, path, score in ranked if path.is_file()]
    references = []
    regular = []
    for rank, path, score in files:
        with np.load(path, allow_pickle=False) as data:
            kind = str(data["model_kind"].item()) if "model_kind" in data.files else "joint"
        (references if kind in ("baseline", "hcorr") else regular).append((rank, path, score))
    if args.best_n >= 0: regular = regular[:args.best_n]
    files = regular + references
    expected = {
        f"rank{rank:03d}__{path.stem}-{suffix}.png"
        for rank, path, _ in files
        for suffix in ("symmetric", "nearmin")
    }
    if args.outdir.exists():
        for stale in args.outdir.glob("rank*.png"):
            if stale.name not in expected:
                stale.unlink()
    workers = max(1, min(args.workers, 4, len(files)))
    print(f"plotting {len(files)} models with {workers} workers", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(plot_one, rank, path, score, args.outdir, args.input_dir) for rank, path, score in files]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            print(f"plot {index}/{len(files)}: {future.result()}", flush=True)


if __name__ == "__main__":
    main()
