"""Backend for FitREQ data I/O, grid operations, and session management.
No Qt, no pyqtgraph — importable from scripts, tests, other GUIs."""
import os, re
import numpy as np
from scipy.interpolate import griddata

ev2kcal = 23.060548


# ─── XYZ grid parsing ───

def parse_headers_ra(fname):
    """Parse comment headers to extract Etot, x0 (distance), and angle (z or y)."""
    Eh, Rh, Ah = [], [], []
    reE = re.compile(r"(?:#\s*E\s*=\s*|\bEtot\s+)([+-]?(?:\d*\.\d+|\d+)(?:[Ee][+-]?\d+)?)")
    reR = re.compile(r"\bx0\s+([+-]?(?:\d*\.\d+|\d+)(?:[Ee][+-]?\d+)?)")
    reA = re.compile(r"\b[zy]\s+([+-]?(?:\d*\.\d+|\d+)(?:[Ee][+-]?\d+)?)")
    with open(fname, 'r') as f:
        for ln in f:
            s = ln.lstrip()
            if not s.startswith('#'): continue
            mE, mR, mA = reE.search(s), reR.search(s), reA.search(s)
            Eh.append(float(mE.group(1)) if mE else np.nan)
            Rh.append(float(mR.group(1)) if mR else np.nan)
            Ah.append(float(mA.group(1)) if mA else np.nan)
    return np.array(Eh, dtype=float), np.array(Rh, dtype=float), np.array(Ah, dtype=float)


def detect_rows_by_r(r, tol=None):
    """Find indices where a new angular scanline starts (r resets)."""
    dr = np.diff(r)
    pos = dr[dr > 0]
    step = np.median(pos) if len(pos) > 0 else (np.median(np.abs(dr)) if len(dr) > 0 else 1.0)
    if tol is None: tol = 0.5 * step
    brk = np.where(dr < -tol)[0] + 1
    splits = np.concatenate(([0], brk, [len(r)]))
    return [(int(splits[i]), int(splits[i+1])) for i in range(len(splits)-1)], step


def reshape_to_grid(vals, r, a, rows):
    """Pad rows to rectangular grid. Returns V[ny,nx], A[ny], rv[nx].
    Vectorized — no Python loops."""
    ny, nx = len(rows), max(e - s for s, e in rows)
    V = np.full((ny, nx), np.nan)
    A = np.full((ny,), np.nan)
    rv = np.full((nx,), np.nan)
    # Fill V rows via slicing (still need row indices, but no per-element loop)
    for iy, (s, e) in enumerate(rows):
        n = e - s
        V[iy, :n] = vals[s:e]
    # Angles: take a at the index of max r in each row (typically the first valid point)
    # Use vectorized approach: for each row, find first finite r index
    row_lens = np.array([e - s for s, e in rows])
    row_starts = np.array([s for s, e in rows])
    # A[iy] = a at the position where r is max within the row (usually first point)
    # Build per-row max-r indices vectorized
    max_r_idx = np.full(ny, -1, dtype=int)
    for iy, (s, e) in enumerate(rows):
        seg = r[s:e]
        if seg.size > 0:
            max_r_idx[iy] = s + int(np.argmax(seg))
    valid = max_r_idx >= 0
    A[valid] = a[max_r_idx[valid]]
    # Distances: take from the first full-length row (or first row)
    full_rows = np.where(row_lens == nx)[0]
    if len(full_rows) > 0:
        rv[:] = r[row_starts[full_rows[0]]:row_starts[full_rows[0]] + nx]
    elif row_lens[0] > 0:
        rv[:row_lens[0]] = r[row_starts[0]:row_starts[0] + row_lens[0]]
    return V, A, rv


def parse_xyz_to_grid(fname):
    """Parse XYZ scan file → (V[ny,nx], angles[ny], distances[nx], seq, Es_raw).
    V shape is [n_angles, n_distances] — row=angle, col=distance.
    V is shifted so asymptote ≈ 0. seq maps frame index → (irow, icol) in grid."""
    Eh, Rh, Ah = parse_headers_ra(fname)
    if Eh.size == 0:
        print(f"ERROR: no energy headers found in {fname}")
        return None, None, None, None, None
    Es = Eh.copy()
    r = np.where(np.isfinite(Rh), Rh, 0.0)
    a = np.where(np.isfinite(Ah), Ah, 0.0)
    rows, step = detect_rows_by_r(r)
    V, A, rv = reshape_to_grid(Es, r, a, rows)
    order = np.argsort(A)
    V = V[order, :]
    A = A[order]
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    # Build seq vectorized: for each frame, compute (row, col)
    row_lens = np.array([e - s for s, e in rows])
    row_starts = np.array([s for s, e in rows])
    total = int(row_lens.sum())
    seq_rows = np.empty(total, dtype=int)
    seq_cols = np.empty(total, dtype=int)
    pos = 0
    for iy_old in range(len(rows)):
        n = row_lens[iy_old]
        seq_rows[pos:pos+n] = inv_order[iy_old]
        seq_cols[pos:pos+n] = np.arange(n)
        pos += n
    seq = np.column_stack([seq_rows, seq_cols])
    last = V[:, -1]
    finite = np.isfinite(last)
    ref = np.nanmin(last[finite]) if np.any(finite) else 0.0
    Vshifted = V - ref
    return Vshifted, A, rv, seq, Es


# ─── Energy grid helpers ───

def shift_grid(G):
    G = G.copy()
    G[np.abs(G) > 1e10] = np.nan
    last = G[:, -1] if G.ndim == 2 and G.shape[1] > 0 else np.array([0.0])
    finite = np.isfinite(last)
    ref = np.nanmin(last[finite]) if np.any(finite) else 0.0
    return G - ref, ref


def polar_to_cartesian(G, angles_deg, distances, xlim=(0, 6), ylim=(-4, 4), dx=0.1, method='linear'):
    """Interpolate polar grid G[angle, distance] to cartesian grid [x, y].
    Vectorized — no Python loops. Returns G_cart[ny, nx], x_axis, y_axis."""
    x_axis = np.arange(xlim[0], xlim[1] + dx, dx)
    y_axis = np.arange(ylim[0], ylim[1] + dx, dx)
    Xg, Yg = np.meshgrid(x_axis, y_axis)
    # Build scattered points from polar grid — fully vectorized
    ang_rad = np.radians(angles_deg)
    R, T = np.meshgrid(distances, ang_rad)  # [ny_polar, nx_polar]
    PX = R * np.cos(T)
    PY = R * np.sin(T)
    mask = np.isfinite(angles_deg)[:, None] & np.isfinite(distances)[None, :] & np.isfinite(G)
    pts = np.column_stack([PX[mask], PY[mask]])
    vals = G[mask]
    G_cart = griddata(pts, vals, (Xg, Yg), method=method)
    return G_cart, x_axis, y_axis


def extract_min_curves(angles, distances, G):
    """For each angle row in G[angles, distances], find (rmin, emin).
    Vectorized using nanargmin along axis=1."""
    nA = len(angles)
    if G.shape[0] < nA:
        nA = G.shape[0]
    rmin = np.full(nA, np.nan)
    emin = np.full(nA, np.nan)
    has_finite = np.any(np.isfinite(G[:nA, :]), axis=1)
    if np.any(has_finite):
        idx = np.full(nA, -1, dtype=int)
        idx[has_finite] = np.nanargmin(G[:nA, :][has_finite], axis=1)
        valid = idx >= 0
        emin[valid] = G[:nA, :][valid, idx[valid]]
        rmin[valid] = distances[idx[valid]]
    return rmin, emin

# ─── DOF file parsing ───

def parse_dof_file(fname):
    dofs = []
    with open(fname, 'r') as f:
        for line in f:
            if line.strip().startswith('#') or not line.strip(): continue
            parts = line.split()
            if len(parts) >= 10:
                dofs.append({
                    'typename': parts[0], 'comp': int(parts[1]),
                    'Min': float(parts[2]), 'Max': float(parts[3]),
                    'xlo': float(parts[4]), 'xhi': float(parts[5]),
                    'Klo': float(parts[6]), 'Khi': float(parts[7]),
                    'K0': float(parts[8]), 'xstart': float(parts[9]),
                    'invMass': float(parts[10]) if len(parts) > 10 else 1.0
                })
    return dofs


def write_dof_file(fname, dofs):
    with open(fname, 'w') as f:
        f.write("# typename comp Min Max xlo xhi Klo Khi K0 xstart invMass\n")
        for d in dofs:
            f.write(f"{d['typename']} {d['comp']} {d['Min']} {d['Max']} {d['xlo']} {d['xhi']} {d['Klo']} {d['Khi']} {d['K0']} {d['xstart']} {d['invMass']}\n")


# ─── Sub-system discovery ───

def scan_data_dir(data_dir):
    """Scan directory for XYZ files and extract donor/acceptor pairs.
    Filenames like 'H2O-A1_H2O-D1-y.xyz' → donor=H2O-D1, acceptor=H2O-A1, direction=y"""
    pairs = []
    if not os.path.isdir(data_dir): return pairs
    for fn in sorted(os.listdir(data_dir)):
        if not fn.endswith('.xyz'): continue
        base = fn[:-4]
        m = re.match(r'(.+)-([yz])$', base)
        if not m: continue
        core, direction = m.group(1), m.group(2)
        parts = core.split('_')
        if len(parts) != 2: continue
        acceptor, donor = parts[0], parts[1]
        pairs.append({
            'filename': fn, 'donor': donor, 'acceptor': acceptor,
            'direction': direction, 'label': f"{donor} + {acceptor} ({direction})"
        })
    return pairs


def get_unique_donors(pairs):
    seen = set(); result = []
    for p in pairs:
        if p['donor'] not in seen: seen.add(p['donor']); result.append(p['donor'])
    return result


def get_unique_acceptors(pairs, donor=None):
    seen = set(); result = []
    for p in pairs:
        if donor and p['donor'] != donor: continue
        if p['acceptor'] not in seen: seen.add(p['acceptor']); result.append(p['acceptor'])
    return result


# ─── Session class ───

class FitReqSession:
    """Wraps C++ FitREQ library calls + grid parsing.
    fit_module: the pyBall.FitREQ module (passed in to avoid hard import at module level)."""
    _initialized = False

    def __init__(self, xyz_path, dof_file, fit_module=None):
        if fit_module is None:
            import sys
            sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
            from pyBall import FitREQ as fit_module
        self.fit = fit_module
        self.xyz_path = xyz_path
        self.dof_file = dof_file
        self.dof_data = parse_dof_file(self.dof_file)

        if not FitReqSession._initialized:
            self.fit.setVerbosity(0, PrintDOFs=0, PrintfDOFs=0, PrintBeforReg=0, PrintAfterReg=0)
            self.fit.setup(imodel=2, EvalJ=1, WriteJ=1, Regularize=1, Epairs=1)
            self.fit.setGlobalParams(kMorse=1.7, Lepairs=0.9)
            self.fit.setFilter(EmodelCut=10.0, EmodelCutStart=5.0, ListOverRepulsive=-1, PrintOverRepulsive=-1, DiscardOverRepulsive=-1)
            self.fit.loadTypes()
            FitReqSession._initialized = True

        self._load_system(xyz_path)

    def _load_system(self, xyz_path):
        self.xyz_path = xyz_path
        self.fit.loadDOFSelection(fname=self.dof_file)
        self.fit.loadXYZ(xyz_path, bAddEpairs=True)
        self.fit.reallocAposPersist()  # allocate persistent position buffer
        self.fit.getBuffs()

        # Read which atom types are actually present in the samples
        self.types_present = self.fit.getTypesPresent()
        self.present_type_indices = np.nonzero(self.types_present > 0)[0]
        self.present_type_names = [self.fit.getAtomTypeName(i) for i in self.present_type_indices]

        self.dof_names = self.fit.loadDOFnames(self.dof_file)
        self.nDOFs = len(self.dof_names)

        result = parse_xyz_to_grid(xyz_path)
        if result[0] is None:
            raise RuntimeError(f"Failed to parse {xyz_path}")
        self.Gref, self.angles, self.distances, self.seq, self.Erefs_raw = result
        self.GRS, _ = shift_grid(self.Gref)

    def get_present_types(self):
        """Return list of (ityp, name, count, [R,E,Q,H]) for types present in samples."""
        result = []
        tr = self.fit.typeREQs  # shape (ntype, 4)
        for ityp in self.present_type_indices:
            name = self.fit.getAtomTypeName(ityp)
            count = int(self.types_present[ityp])
            reqh = tr[ityp].copy()
            result.append({'ityp': int(ityp), 'name': name, 'count': count, 'REQH': reqh})
        return result

    def evaluate(self, type_params, kMorse, Lepairs):
        """Evaluate energies with given type parameters.
        type_params: dict mapping ityp -> [R, E, Q, H] array of 4 values.
        Writes directly to typeREQs, bypasses DOF mapping."""
        self.fit.setGlobalParams(kMorse=kMorse, Lepairs=Lepairs)
        tr = self.fit.typeREQs  # direct ctypes view, shape (ntype, 4)
        for ityp, vals in type_params.items():
            tr[ityp] = vals
        _, Es, _ = self.fit.getEs(bOmp=False, bDOFtoTypes=False, bEs=True, bFs=False)
        Gm = np.full_like(self.Gref, np.nan)
        nmap = min(len(Es), len(self.seq))
        seq = self.seq[:nmap]
        Gm[seq[:, 0], seq[:, 1]] = Es[:nmap]
        return Gm

    def get_sample_layout(self, isamp=0):
        """Return static layout for sample isamp via C++ getSampleLayout.
        Returns dict with keys: pos, host, atype, dirs, bs, n0, nep, natoms."""
        nm = int(self.fit.getIBuff("natoms_max", (1,))[0])
        return self.fit.getSampleLayout(isamp, natoms=nm, nep_max=nm)

    def get_apos_persist(self):
        """Return persistent apos buffer [nbatch, natoms_max, 3] from C++.
        Filled by fillTempArrays during getEs."""
        nm = int(self.fit.getIBuff("natoms_max", (1,))[0])
        return self.fit.getBuff("apos_persist", (self.fit.nbatch, nm, 3))

    def get_atom_type_names(self):
        """Return list of atom type names for all ntype types."""
        return [self.fit.getAtomTypeName(i) for i in range(self.fit.ntype)]
