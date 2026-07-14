#!/usr/bin/env python3
"""Visualize local coordinate frames and angular basis functions for H-bond donor/acceptor atoms.

For each molecule, defines a local frame on the key atom (O, N, Cl), adds electron pairs,
and plots:
  - 3D: molecule + local frame axes + epair directions
  - 2D: angular distribution of bonds/epairs in local frame + candidate spherical harmonics

Usage:
  python vis_local_frames.py [--no3d] [--no2d] [--save]
"""
import sys, os, argparse
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyBall.AtomicSystem import AtomicSystem
from pyBall import atomicUtils as au

# ========== Molecule definitions ==========

MOLECULES = {
    'H2O':  {'file': 'data/xyz/H2O.xyz',  'key': 'O',  'key_z': 8},
    'CH2O': {'file': 'data/xyz/CH2O.xyz', 'key': 'O',  'key_z': 8},
    'HCN':  {'file': 'data/xyz/HCN.xyz',  'key': 'N',  'key_z': 7},
    'HCl':  {'file': 'data/xyz/HCl.xyz',  'key': 'Cl', 'key_z': 17},
    'NH3':  {'file': 'data/xyz/NH3.xyz',  'key': 'N',  'key_z': 7},
}

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
OUT_DIR = os.path.dirname(os.path.abspath(__file__))  # save images next to this script

# ========== Local frame computation ==========

def compute_local_frame(sys, key_idx):
    """Compute local orthonormal frame (x, y, z) on key atom, based on electron pair directions.

    Convention (z-axis = H-bond acceptor direction):
      - 2 epairs (H2O, CH2O): z = normalize(v1+v2), x = normalize(v1-v2), y = cross(z, x)
        where v1, v2 are key_atom→epair directions. Epairs in xz plane.
      - 1 epair (HCN, NH3, HCl with E+): z = key_atom→epair, x from a bond dir perp to z,
        y = cross(z, x). Rotationally symmetric around z.
      - No epairs: fallback to bond-based frame.

    Returns: (origin, x_axis, y_axis, z_axis) as (3,) arrays
    """
    pos = sys.apos[key_idx]

    # Find electron pairs (E or E+ atoms bonded to key atom)
    epairs = [j for j in sys.ngs[key_idx] if sys.enames[j] in ('E', 'E+')]
    n_ep = len(epairs)
    # Real atom neighbors (not epairs)
    real_neigh = [j for j in sys.ngs[key_idx] if sys.enames[j] not in ('E', 'E+')]

    if n_ep >= 2:
        # 2 epairs (H2O, CH2O): frame from epair directions
        v1 = au.normalize(sys.apos[epairs[0]] - pos)
        v2 = au.normalize(sys.apos[epairs[1]] - pos)
        z = au.normalize(v1 + v2)   # bisector of epair directions (H-bond acceptor axis)
        x = v1 - v2                 # in epair plane, perpendicular to bisector
        if np.linalg.norm(x) < 1e-6:
            # Epairs are symmetric — pick arbitrary perpendicular to z
            if abs(z[2]) < 0.9: x = au.normalize(np.cross(z, [0.,0.,1.]))
            else:               x = au.normalize(np.cross(z, [1.,0.,0.]))
        else:
            x = au.normalize(x)
        y = np.cross(z, x)          # ensures right-handed (x, y, z)
        y = au.normalize(y)
        return pos, x, y, z

    if n_ep == 1:
        # 1 epair or sigma-hole (HCN, NH3, HCl): z along epair direction
        z = au.normalize(sys.apos[epairs[0]] - pos)
        # x from a real bond direction, made perpendicular to z
        if len(real_neigh) > 0:
            v = au.normalize(sys.apos[real_neigh[0]] - pos)
            x = v - z * np.dot(v, z)  # Gram-Schmidt: remove z component
            if np.linalg.norm(x) < 1e-6:
                # Bond is along z — pick arbitrary perpendicular
                if abs(z[2]) < 0.9: x = au.normalize(np.cross(z, [0.,0.,1.]))
                else:               x = au.normalize(np.cross(z, [1.,0.,0.]))
            else:
                x = au.normalize(x)
        else:
            if abs(z[2]) < 0.9: x = au.normalize(np.cross(z, [0.,0.,1.]))
            else:               x = au.normalize(np.cross(z, [1.,0.,0.]))
        y = np.cross(z, x)
        y = au.normalize(y)
        return pos, x, y, z

    # Fallback: no epairs, use bond directions
    vs = [au.normalize(sys.apos[j] - pos) for j in real_neigh]
    n_neigh = len(vs)
    if n_neigh == 0:
        return pos, np.array([1.,0.,0.]), np.array([0.,1.,0.]), np.array([0.,0.,1.])
    if n_neigh == 1:
        z = vs[0]
        if abs(z[2]) < 0.9: x = au.normalize(np.cross(z, [0.,0.,1.]))
        else:               x = au.normalize(np.cross(z, [1.,0.,0.]))
        y = np.cross(z, x); y = au.normalize(y)
        return pos, x, y, z
    # n_neigh >= 2: z = bisector, x = perp in plane, y = normal
    z = au.normalize(vs[0] + vs[1])
    normal = np.cross(vs[0], vs[1])
    if np.linalg.norm(normal) < 1e-6:
        if abs(z[2]) < 0.9: y = au.normalize(np.cross(z, [0.,0.,1.]))
        else:               y = au.normalize(np.cross(z, [1.,0.,0.]))
    else:
        y = au.normalize(normal)
    x = np.cross(y, z); x = au.normalize(x)
    return pos, x, y, z


def to_local_frame(r_global, origin, x_axis, y_axis, z_axis):
    """Transform global coordinates to local frame."""
    dr = r_global - origin
    return np.array([np.dot(dr, x_axis), np.dot(dr, y_axis), np.dot(dr, z_axis)])


# ========== Angular basis functions with radial decay ==========

# Per-molecule selected angular functions (in local frame Cartesian coords)
# H2O: d_xy — captures the 2-fold symmetry of the lone pair plane
# N (HCN, NH3): d_z2 — axial symmetry along bond
# Cl (HCl): d_z2 — axial symmetry along bond
# CH2O (O): d_xz — captures the pi-bond plane asymmetry
ANGULAR_FUNCS = {
    'H2O':  ['f_xz'],
    'CH2O': ['f_xz'],
    'HCN':  ['f_z2'],
    'HCl':  ['f_z2'],
    'NH3':  ['f_z2'],
}

def angular_func(name, x, y, z):
    """Angular part of selected real spherical harmonics in Cartesian form."""
    r2 = x**2 + y**2 + z**2 + 1e-30
    if name == 'p_x':   return np.sqrt(3/(4*np.pi)) * x / np.sqrt(r2)
    if name == 'p_y':   return np.sqrt(3/(4*np.pi)) * y / np.sqrt(r2)
    if name == 'p_z':   return np.sqrt(3/(4*np.pi)) * z / np.sqrt(r2)
    if name == 'd_z2':  return np.sqrt(5/(16*np.pi)) * (2*z**2 - x**2 - y**2) / r2
    if name == 'd_xz':  return np.sqrt(15/(4*np.pi))  * x*z / r2
    if name == 'd_yz':  return np.sqrt(15/(4*np.pi))  * y*z / r2
    if name == 'd_xy':  return np.sqrt(15/(16*np.pi)) * x*y / r2
    if name == 'd_x2-y2': return np.sqrt(15/(16*np.pi)) * (x**2 - y**2) / r2
    # Custom non-linear basis functions:
    #   f_xz: d_xz with x=abs(x) (symmetric along x) and zero for z<0
    #   f_z2: d_z2 with zero for z<0
    if name == 'f_xz':
        val = np.sqrt(15/(4*np.pi)) * np.abs(x) * z / r2
        return np.where(z > 0, val, 0.0)
    if name == 'f_z2':
        val = np.sqrt(5/(16*np.pi)) * z**2 / r2
        return np.where(z > 0, val, 0.0)
    raise ValueError(f"Unknown angular func: {name}")

def orbital_density(name, x, y, z, zeta=2.0, rad='exp'):
    """Orbital amplitude = angular_part * radial_decay.
    rad='exp':  R(r) = r^l * exp(-zeta * r)   (Slater-type)
    rad='gauss': R(r) = r^l * exp(-zeta * r^2) (Gaussian-type)
    """
    r = np.sqrt(x**2 + y**2 + z**2) + 1e-12
    l = 1 if name.startswith('p') else 2 if name.startswith(('d', 'f')) else 0
    if rad == 'exp':
        R = r**l * np.exp(-zeta * r)
    elif rad == 'gauss':
        R = r**l * np.exp(-zeta * r**2)
    else:
        raise ValueError(f"Unknown radial type: {rad}")
    return angular_func(name, x, y, z) * R

def eval_orbital_on_plane(name, plane, N=300, L=3.0, zeta=2.0, rad='exp', z_shift=0.0):
    """Evaluate orbital amplitude on a 2D plane in local frame.
    z_shift: offset along the local axis perpendicular to the plane (e.g. XY plane at z=z_shift).
    """
    rng = np.linspace(-L, L, N)
    if plane == 'xz':
        X, Z = np.meshgrid(rng, rng)
        x, y, z = X, np.zeros_like(X), Z
        xlabel, ylabel = 'x', 'z'
    elif plane == 'xy':
        X, Y = np.meshgrid(rng, rng)
        x, y, z = X, Y, np.full_like(X, z_shift)
        xlabel, ylabel = 'x', 'y'
    elif plane == 'yz':
        Y, Z = np.meshgrid(rng, rng)
        x, y, z = np.zeros_like(Y), Y, Z
        xlabel, ylabel = 'y', 'z'
    else:
        raise ValueError(f"Unknown plane {plane}")
    amp = orbital_density(name, x, y, z, zeta=zeta, rad=rad)
    return (rng, rng), amp, xlabel, ylabel

# ========== 3D Visualization ==========

def plot_3d_molecule(ax, sys, key_idx, origin, x_axis, y_axis, z_axis, title):
    """Plot molecule in 3D with local frame axes and epair directions."""
    # Color map for elements
    elem_colors = {'O': 'red', 'N': 'blue', 'C': 'gray', 'H': 'white', 'Cl': 'green', 'E': 'yellow', 'E+': 'magenta'}
    elem_sizes  = {'O': 200, 'N': 200, 'C': 150, 'H': 80, 'Cl': 250, 'E': 60, 'E+': 100}

    for i in range(len(sys.apos)):
        e = sys.enames[i]
        c = elem_colors.get(e, 'black')
        s = elem_sizes.get(e, 100)
        ax.scatter(*sys.apos[i], c=c, s=s, edgecolors='black', linewidths=0.5, zorder=5)
        ax.text(*sys.apos[i], f' {e}{i}', fontsize=7, zorder=6)

    # Draw bonds
    if sys.bonds is not None:
        for (a, b) in sys.bonds:
            ax.plot(*zip(sys.apos[a], sys.apos[b]), 'k-', linewidth=1.0, alpha=0.5)

    # Draw local frame axes
    scale = 1.5
    for vec, color, label in [(x_axis, 'red', 'x'), (y_axis, 'green', 'y'), (z_axis, 'blue', 'z')]:
        end = origin + vec * scale
        ax.plot(*zip(origin, end), color=color, linewidth=2.5)
        ax.text(*(end * 1.1), label, color=color, fontsize=10, fontweight='bold')

    # Draw epair directions (E atoms)
    for i in range(len(sys.apos)):
        if sys.enames[i] == 'E':
            d = au.normalize(sys.apos[i] - origin)
            end = origin + d * scale * 0.8
            ax.plot(*zip(origin, end), color='orange', linewidth=1.5, linestyle='--')

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(title)
    try: ax.set_aspect('equal')
    except: pass


# ========== 2D Combined orbital + atoms visualization ==========

def plot_orbital_with_atoms(ax, sys, key_idx, origin, x_axis, y_axis, z_axis,
                             plane, func_name, zeta=2.0, rad='exp', L=3.0, N=300, z_shift=0.0):
    """Plot orbital density (imshow) + atom positions on the same 2D plane.
    plane='xy', 'xz', or 'yz' in local frame.
    For 'xy' plane, z_shift offsets the evaluation plane along z.
    """
    # Evaluate orbital on the plane
    (rng_x, rng_y), amp, xlabel, ylabel = eval_orbital_on_plane(
        func_name, plane, N=N, L=L, zeta=zeta, rad=rad, z_shift=z_shift)

    # imshow with diverging colormap
    vmax = np.max(np.abs(amp))
    if vmax < 1e-10: vmax = 1.0
    extent = [-L, L, -L, L]
    im = ax.imshow(amp, origin='lower', extent=extent, cmap='RdBu_r',
                   vmin=-vmax, vmax=vmax, aspect='equal', interpolation='bilinear')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=f'{func_name} amplitude')

    # Overlay atom positions in local frame
    elem_colors = {'O': 'red', 'N': 'blue', 'C': 'gray', 'H': 'white', 'Cl': 'green', 'E': 'yellow', 'E+': 'magenta'}
    elem_sizes  = {'O': 120, 'N': 120, 'C': 100, 'H': 60, 'Cl': 150, 'E': 40, 'E+': 80}

    for i in range(len(sys.apos)):
        p = to_local_frame(sys.apos[i], origin, x_axis, y_axis, z_axis)
        e = sys.enames[i]
        if plane == 'xz':   px, py = p[0], p[2]
        elif plane == 'xy': px, py = p[0], p[1]
        elif plane == 'yz': px, py = p[1], p[2]
        else: continue

        c = elem_colors.get(e, 'black')
        s = elem_sizes.get(e, 80)
        ec = 'black' if e not in ('E', 'E+') else 'orange'
        lw = 1.0 if e in ('H', 'E') else 0.5
        ax.scatter(px, py, c=c, s=s, edgecolors=ec, linewidths=lw, zorder=5)
        label = e if i == key_idx else f'{e}{i}'
        ax.annotate(label, (px, py), fontsize=6, ha='center', va='bottom', zorder=6,
                    color='black', fontweight='bold' if i == key_idx else 'normal')

    # Draw local frame axes in the plane
    ax.axhline(0, color='gray', linewidth=0.3, alpha=0.4)
    ax.axvline(0, color='gray', linewidth=0.3, alpha=0.4)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plane_desc = {'xy': f'XY (z={z_shift})', 'xz': 'XZ (y=0)', 'yz': 'YZ (x=0)'}[plane]
    ax.set_title(f'{func_name}  —  {plane_desc}', fontsize=10)
    ax.set_xlim(-L, L); ax.set_ylim(-L, L)


# ========== Main ==========

def main():
    parser = argparse.ArgumentParser(description='Visualize local frames and angular basis for H-bond molecules')
    parser.add_argument('--no3d', action='store_true', help='Skip 3D plots')
    parser.add_argument('--no2d', action='store_true', help='Skip 2D angular plots')
    parser.add_argument('--save', action='store_true', help='Save figures to PNG')
    parser.add_argument('--mols', nargs='*', default=None, help='Subset of molecules to plot')
    parser.add_argument('--zeta', type=float, default=2.0, help='Radial decay exponent (default 2.0)')
    parser.add_argument('--rad', choices=['exp', 'gauss'], default='exp', help='Radial function type (default exp)')
    parser.add_argument('--L', type=float, default=3.0, help='Plot range in Bohr (default 3.0)')
    args = parser.parse_args()

    mol_names = args.mols if args.mols else list(MOLECULES.keys())

    results = {}
    for name in mol_names:
        if name not in MOLECULES:
            print(f"Unknown molecule: {name}, skipping")
            continue
        cfg = MOLECULES[name]
        fpath = os.path.join(REPO, cfg['file'])
        print(f"\n=== {name} ===  key atom: {cfg['key']}")

        sys = AtomicSystem(fpath, bReadN=True)
        sys.findBonds()
        sys.neighs()

        # Find key atom index
        key_idx = None
        for i, e in enumerate(sys.enames):
            if e == cfg['key']:
                key_idx = i
                break
        if key_idx is None:
            print(f"  ERROR: key atom {cfg['key']} not found in {name}")
            continue
        print(f"  key atom index: {key_idx}, neighbors: {list(sys.ngs[key_idx])}")

        # Add electron pairs
        sys.add_electron_pairs()
        n_epairs = sum(1 for e in sys.enames if e == 'E')
        print(f"  electron pairs added: {n_epairs}")

        # Compute local frame
        origin, x_ax, y_ax, z_ax = compute_local_frame(sys, key_idx)
        print(f"  local frame:")
        print(f"    x = {x_ax}")
        print(f"    y = {y_ax}")
        print(f"    z = {z_ax}")

        # Print atom positions in local frame
        print(f"  atoms in local frame:")
        for i in range(len(sys.apos)):
            p = to_local_frame(sys.apos[i], origin, x_ax, y_ax, z_ax)
            print(f"    [{i}] {sys.enames[i]:>2s}  ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})")

        results[name] = {
            'sys': sys, 'key_idx': key_idx,
            'origin': origin, 'x': x_ax, 'y': y_ax, 'z': z_ax,
        }

    # ========== 3D plots ==========
    if not args.no3d:
        n = len(results)
        ncol = min(n, 3)
        nrow = (n + ncol - 1) // ncol
        fig3d = plt.figure(figsize=(5*ncol, 5*nrow))
        for idx, (name, r) in enumerate(results.items()):
            ax = fig3d.add_subplot(nrow, ncol, idx+1, projection='3d')
            plot_3d_molecule(ax, r['sys'], r['key_idx'], r['origin'],
                             r['x'], r['y'], r['z'], f"{name} — key: {MOLECULES[name]['key']}")
        plt.tight_layout()
        if args.save:
            outpath = os.path.join(OUT_DIR, 'vis_3d_frames.png')
            plt.savefig(outpath, dpi=150)
            print(f"Saved {outpath}")

    # ========== 2D orbital + atoms plots ==========
    if not args.no2d:
        for name, r in results.items():
            funcs = ANGULAR_FUNCS.get(name, ['d_z2'])
            planes = ['xy', 'xz', 'yz']
            n_funcs = len(funcs)
            n_planes = len(planes)
            fig, axes = plt.subplots(n_funcs, n_planes, figsize=(5*n_planes, 5*n_funcs),
                                     squeeze=False)
            for row, fname in enumerate(funcs):
                for col, plane in enumerate(planes):
                    ax = axes[row][col]
                    z_shift = 1.5 if plane == 'xy' else 0.0
                    plot_orbital_with_atoms(
                        ax, r['sys'], r['key_idx'], r['origin'],
                        r['x'], r['y'], r['z'], plane, fname,
                        zeta=args.zeta, rad=args.rad, L=args.L, N=300, z_shift=z_shift)
            fig.suptitle(f"{name} — key: {MOLECULES[name]['key']}  —  {args.rad} radial (zeta={args.zeta})",
                         fontsize=14, y=1.01)
            plt.tight_layout()
            if args.save:
                outpath = os.path.join(OUT_DIR, f"vis_orb_{name}.png")
                plt.savefig(outpath, dpi=150, bbox_inches='tight')
                print(f"Saved {outpath}")

    if not args.save:
        plt.show()


if __name__ == '__main__':
    main()
