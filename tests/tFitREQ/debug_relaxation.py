#!/usr/bin/env python3
"""Focused pre-run diagnostic for FitREQ DOF/type mapping and relaxation forces."""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pyBall import FitREQ as fit
from fitreq_backend import FitReqSession, compute_fit_weights, ev2kcal

DATA_DIR = "/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/confs/wb97m-split"
XYZ = os.path.join(DATA_DIR, "H2O-A1_H2O-D1-y.xyz")
HERE = os.path.dirname(__file__)
DOF_FILES = [
    os.path.join(HERE, "dofSelection_H2O_MorseSR.dat"),
    os.path.join(HERE, "dofSelection_H2O_MorseSR_EhE.dat"),
    os.path.join(HERE, "dofSelection_H2O_MorseSR_linear.dat"),
]


def print_dof_file(path):
    print(f"\n=== DOF FILE: {os.path.basename(path)} ===")
    for line_no, line in enumerate(open(path), 1):
        text = line.split("#", 1)[0].strip()
        if text:
            print(f"  {line_no}: {text}")


def print_sample_type_table(session):
    types = session.get_present_types()
    print("  parsed DOF starts:")
    _, specs = fit.loadDOFnames(session.dof_file, return_specs=True)
    for i, spec in enumerate(specs):
        print(f"    DOF[{i:2d}] {spec['name']}.{spec['comp_char']} "
              f"range=({spec['min']},{spec['max']}) xstart={spec['xstart']} "
              f"reg=({spec['xlo']},{spec['xhi']}) K=({spec['Klo']},{spec['K0']},{spec['Khi']})")

    print("  present types:")
    for item in types:
        ityp = item["ityp"]
        name = item["name"]
        mapped = fit.getTypeFromDOFs(ityp)
        print(f"    type={ityp:3d} name={name:8s} count={item['count']:5d} "
              f"REQH={item['REQH']} DOF-readback={mapped}")

    layout = fit.getSampleLayout(0, 256)
    print(f"  sample[0]: natoms={layout['natoms']} n0={layout['n0']} nep={layout['nep']}")
    for i in range(layout["natoms"]):
        ityp = int(layout["atype"][i])
        host = int(layout["host"][i])
        name = fit.getAtomTypeName(ityp)
        if host >= 0 or name.startswith("E"):
            print(f"    atom={i:3d} type={ityp:3d} name={name:8s} host={host:3d} "
                  f"pos={layout['pos'][i]}")

    epair_types = {}
    for i in range(layout["natoms"]):
        if int(layout["host"][i]) >= 0:
            ityp = int(layout["atype"][i])
            epair_types.setdefault((ityp, fit.getAtomTypeName(ityp)), 0)
            epair_types[(ityp, fit.getAtomTypeName(ityp))] += 1
    print(f"  sample[0] epair types: {epair_types}")


def print_geometry_diagnostics(session, lepairs_values=(0.5, 0.9, 1.0, 1.2, 1.5, 1.8)):
    for lepairs in lepairs_values:
        min_record = None
        for isamp in range(fit.nbatch):
            layout = fit.getSampleLayout(isamp, 256)
            pos = layout["pos"]
            host = layout["host"]
            n0 = layout["n0"]
            nat = layout["natoms"]
            dirs = layout["dirs"]
            bs = layout["bs"]
            runtime_pos = pos.copy()
            for ibond, (host_i, epair_i) in enumerate(bs):
                runtime_pos[epair_i] = pos[host_i] + dirs[ibond] * lepairs
            for host_i, epair_i in bs:
                epair_frag0 = epair_i < n0
                opposite = range(n0, nat) if epair_frag0 else range(0, n0)
                for atom_i in opposite:
                    if host[atom_i] >= 0:
                        continue
                    r = np.linalg.norm(runtime_pos[epair_i] - pos[atom_i])
                    record = (r, isamp, epair_i, atom_i, int(layout['atype'][epair_i]), int(layout['atype'][atom_i]), int(host_i))
                    if min_record is None or record < min_record:
                        min_record = record
        if min_record is None:
            print(f"  geometry Lepairs={lepairs:.3f}: no epair-vs-opposite-fragment pairs found")
            continue
        r, isamp, epair_i, atom_i, epair_type, atom_type, host_i = min_record
        layout = fit.getSampleLayout(isamp, 256)
        print(f"  geometry Lepairs={lepairs:.3f}: min_r={r:.9e} sample={isamp} "
              f"epair={epair_i}(type={epair_type},{fit.getAtomTypeName(epair_type)},host={host_i}) "
              f"real={atom_i}(type={atom_type},{fit.getAtomTypeName(atom_type)}) "
              f"host_pos={layout['pos'][host_i]} real_pos={layout['pos'][atom_i]} dir="
              f"{layout['dirs'][np.where(layout['bs'][:, 1] == epair_i)[0][0]]}")


def evaluate_initial_force(session):
    kcal2eV = 1.0 / ev2kcal
    fit.setEpairBasis(2, 2)
    fit.setEpairPowScheme(0)
    fit.setLinearEpairCutoff(4.0)
    fit.setGlobalParams(kMorse=1.7, Lepairs=1.5)
    fit.setFilter(EmodelCut=115.0 * kcal2eV, EmodelCutStart=46.0 * kcal2eV,
                  ListOverRepulsive=-1, PrintOverRepulsive=-1,
                  DiscardOverRepulsive=-1)
    weights = compute_fit_weights(
        session.get_shifted_energies(),
        kT=5.0 * kcal2eV,
        E_clamp_start=3.0 * kcal2eV,
        E_clamp_max=5.0 * kcal2eV,
    )
    fit.setWeights(weights)
    Es = np.zeros(fit.nbatch)
    Fs = np.zeros(fit.nDOFs)
    err, Es, Fs = fit.getEs(Es=Es, Fs=Fs, bOmp=False, bDOFtoTypes=True, bEs=True, bFs=True)
    print(f"  pre-run getEs: err={err:.12e} finite_E={np.isfinite(Es).sum()}/{Es.size} "
          f"E[min,max]=({np.nanmin(Es):.6e},{np.nanmax(Es):.6e})")
    print(f"  pre-run forces: finite_F={np.isfinite(Fs).sum()}/{Fs.size} "
          f"F[min,max]=({np.nanmin(Fs):.6e},{np.nanmax(Fs):.6e}) "
          f"norm={np.linalg.norm(Fs):.6e}")
    names, specs = fit.loadDOFnames(session.dof_file, return_specs=True)
    for i, name in enumerate(names):
        print(f"    force DOF[{i:2d}] {name:12s} xstart={specs[i]['xstart']:.6e} F={Fs[i]:.6e}")


def run_short_relaxation(session, ialg, nstep, dt, max_step):
    print(f"  calling fit.run(ialg={ialg}, nstep={nstep}, dt={dt}, max_step={max_step}, bClamp=True)")
    err = fit.run(ialg=ialg, iparallel=0, nstep=nstep, Fmax=1e-6,
                  dt=dt, max_step=max_step, damping=0.0, bClamp=True)
    print(f"  short relaxation returned err={err:.12e}")
    Fs = np.zeros(fit.nDOFs)
    _, _, Fs = fit.getEs(Fs=Fs, bOmp=False, bDOFtoTypes=True, bEs=False, bFs=True)
    print(f"  post-run forces: finite={np.isfinite(Fs).all()} "
          f"min={np.nanmin(Fs):.6e} max={np.nanmax(Fs):.6e} norm={np.linalg.norm(Fs):.6e}")
    for i, name in enumerate(fit.loadDOFnames(session.dof_file)):
        print(f"    post-run DOF[{i:2d}] {name:12s} F={Fs[i]:.6e}")
    for item in session.get_present_types():
        vals = fit.getTypeFromDOFs(item["ityp"])
        print(f"    post-run type {item['name']:8s}: R={vals[0]:.6e} E={vals[1]:.6e} Q={vals[2]:.6e} H={vals[3]:.6e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dof", choices=["old", "new", "linear"], default="linear")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--ialg", type=int, choices=[0, 1, 2, 3], default=0)
    parser.add_argument("--nstep", type=int, default=3)
    parser.add_argument("--dt", type=float, default=1e-4)
    parser.add_argument("--max-step", type=float, default=1e-4)
    args = parser.parse_args()
    if not os.path.exists(XYZ):
        raise FileNotFoundError(XYZ)
    dof_index = {"old": 0, "new": 1, "linear": 2}[args.dof]
    dof_path = DOF_FILES[dof_index]
    print_dof_file(dof_path)
    session = FitReqSession(XYZ, dof_path)
    print_sample_type_table(session)
    print_geometry_diagnostics(session)
    evaluate_initial_force(session)
    if args.run:
        run_short_relaxation(session, args.ialg, args.nstep, args.dt, args.max_step)
        print("  RESULT: completed controlled relaxation diagnostic")
    else:
        print("  RESULT: completed pre-run diagnostic without calling fit.run()")


if __name__ == "__main__":
    main()
