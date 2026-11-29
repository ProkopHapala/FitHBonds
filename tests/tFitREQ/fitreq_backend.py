# === AUTO-DOC BEGIN ===
"""Backend for FitREQ data I/O, grid operations, and session management.
No Qt, no pyqtgraph — importable from scripts, tests, other GUIs.

This module bridges the C++ FitREQ library (pyBall.FitREQ) with Python-side
data handling. It handles three concerns that the C++ side does not:

**1. XYZ scan file parsing.** The C++ loadXYZ() reads atomic coordinates and
reference energies, but does not expose the scan geometry (which frame corresponds
to which angle/distance). The parser extracts (E, r, angle) from XYZ comment
headers using regex, detects angular scanlines by monitoring r resets (r decreases
when a new angular sweep starts), and reshapes the flat frame list into a 2D
grid V[angle, distance]. The grid is sorted by angle and shifted so the asymptote
(largest r, near-zero interaction) is at E≈0.

**2. Polar → Cartesian interpolation.** The scan grid is in polar coordinates
(r, θ) but the GUI displays a Cartesian energy map (x, y). The conversion uses
scipy.griddata for scattered interpolation: x = r·cos(θ), y = r·sin(θ).
This is the natural orientation for H-bond scans: x = approach axis, y = lateral.

**3. Session management.** FitReqSession wraps the C++ global singleton (which
cannot be re-initialized — see common_caveates.md §4). It handles one-time init
(guarded by _initialized flag), system switching (clearSamples + loadXYZ), and
provides a clean Python API for energy evaluation. The evaluate() method writes
typeREQs directly (bDOFtoTypes=False) for speed — this bypasses the DOF↔typeREQs
mapping, so DOFs and typeREQs can diverge if not explicitly synced.

**Caveat: imodel=5.** The session uses imodel=5 (MorseQ_SR) which includes epair
short-range corrections via getEpairSR(). If imodel is changed to 2 (MorseQH2),
epair SR corrections vanish from energy plots even though the C++ basis params
are set correctly — the epairs would only contribute Coulomb (Q/r) interactions.

**Caveat: grid normalization.** Both reference and model grids must be shifted
by the SAME amount (the reference's asymptotic energy). Independent shifting
introduces a vertical offset that corrupts the residual b = Eref - Emodel.
"""
# === AUTO-DOC END ===
import os, re
import numpy as np
from scipy.interpolate import griddata

ev2kcal = 23.060548


# ─── XYZ grid parsing ───

def parse_headers_ra(fname):
    """Extract (Etot, x0, angle) from XYZ comment headers using regex.
    x0 is the inter-fragment distance; angle is the scan variable (z or y)."""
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
    """Find angular scanlines by detecting where r resets (decreases sharply).
    Each scanline is one angular sweep at fixed angle, varying distance r.
    The tolerance is auto-set to half the median positive r-step."""
    dr = np.diff(r)
    pos = dr[dr > 0]
    step = np.median(pos) if len(pos) > 0 else (np.median(np.abs(dr)) if len(dr) > 0 else 1.0)
    if tol is None: tol = 0.5 * step
    brk = np.where(dr < -tol)[0] + 1
    splits = np.concatenate(([0], brk, [len(r)]))
    return [(int(splits[i]), int(splits[i+1])) for i in range(len(splits)-1)], step


def reshape_to_grid(vals, r, a, rows):
    """Pad ragged scan rows into rectangular V[ny, nx].
    Angles from max-r index per row; distances from first full-length row.
    NaN-padded where rows have different lengths (shared central point issue)."""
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
    """Full pipeline: XYZ scan file → (V[angle, distance], angles, distances, seq, Es_raw).
    V is shifted so asymptote ≈ 0. seq maps original frame index → (row, col) in sorted grid.
    This mapping is critical: getEs() returns energies in original frame order, so seq
    must place them into the correct grid cell after angle-sorting."""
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

def smoothstep_down(x, x_lo, x_hi):
    """C1 smooth ramp from 1 (x ≤ x_lo) to 0 (x ≥ x_hi). Vectorized."""
    t = np.clip((x_hi - x) / (x_hi - x_lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def compute_fit_weights(E_shifted, kT=1.0, E_clamp_start=3.0, E_clamp_max=6.0):
    """Compute per-sample weights from shifted reference energies.

    Weight = Boltzmann × soft-clamp:
    - **Boltzmann**: w_b = exp(-E / kT). Attractive (E<0) → w>1, repulsive (E>0) → w<1.
      This emphasizes the physically important well region over the repulsive wall.
    - **Soft-clamp**: w_c = smoothstep_down(E, E_clamp_start, E_clamp_max).
      Smoothly zeros out very repulsive samples (E > E_clamp_start) so they don't
      corrupt the fit with unreliable short-range reference data. C1 continuous —
      no abrupt cutoff that would create numerical artifacts.

    Args:
        E_shifted: per-sample reference energies, shifted so asymptote ≈ 0 (eV)
        kT: Boltzmann temperature in eV (controls attractive/repulsive weighting ratio)
        E_clamp_start: energy above which soft-clamp begins reducing weight (eV)
        E_clamp_max: energy above which weight is fully zeroed (eV)
    Returns:
        weights: per-sample weight array (same length as E_shifted)
    """
    E = np.where(np.isfinite(E_shifted), E_shifted, 0.0)
    w_boltz = np.exp(-E / kT)
    w_clamp = smoothstep_down(E, E_clamp_start, E_clamp_max)
    return w_boltz * w_clamp

def shift_grid(G):
    """Shift grid so the far-distance asymptote (last column) is ≈ 0.
    Uses nanmin of last column as reference — NOT last row (see common_caveates.md §6).
    Also masks non-physical values (|E| > 1e10) as NaN before computing the reference."""
    G = G.copy()
    G[np.abs(G) > 1e10] = np.nan
    last = G[:, -1] if G.ndim == 2 and G.shape[1] > 0 else np.array([0.0])
    finite = np.isfinite(last)
    ref = np.nanmin(last[finite]) if np.any(finite) else 0.0
    return G - ref, ref


def polar_to_cartesian(G, angles_deg, distances, xlim=(0, 6), ylim=(-4, 4), dx=0.1, method='linear'):
    """Interpolate polar scan grid to Cartesian energy map.
    x = r·cos(θ) = approach axis, y = r·sin(θ) = lateral direction.
    This is the natural orientation for H-bond scans (see common_caveates.md §2).
    Uses scipy.griddata for scattered interpolation — handles non-uniform polar grids."""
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
    """For each angle, find the distance at minimum energy — the H-bond equilibrium geometry.
    Returns (rmin, emin) arrays of length nA. Uses nanargmin to handle NaN-padded cells."""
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
    """Parse DOF selection file: which atom type components (R,E,Q,H) are free parameters.
    Each line: typename comp Min Max xlo xhi Klo Khi K0 xstart [invMass].
    The regularization walls (xlo/Klo, xhi/Khi) keep parameters physical during optimization."""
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


def parse_relax_selection(text, valid_types=None):
    """Parse relaxation DOF selector text. Permissive about whitespace and trailing commas;
    strict about type names, component letters, and duplicates.

    Syntax: TypeName{R,E,Q,H},TypeName{R,H}  — commas between groups optional at start/end.
    Returns list of (typename, comp_index) pairs where comp_index maps R→0, E→1, Q→2, H→3.
    """
    if not text or not text.strip():
        raise ValueError("Relaxation selection is empty. Use e.g. O_3{R,H},H_O{E,H}.")
    valid_types = set(valid_types or [])
    result = []
    seen = set()
    matches = list(re.finditer(r"([^,{}]+)\{([^{}]+)\}", text))
    if not matches:
        raise ValueError("Relaxation selection is empty. Use e.g. O_3{R,H},H_O{E,H}.")
    end = 0
    for match in matches:
        selector = match.group(0).strip()
        separator = text[end:match.start()].strip()
        if separator.strip(', \t\n'):
            raise ValueError(f"Invalid relaxation selector near '{separator}'. Expected Type{{R,E,Q,H}}.")
        typename = match.group(1).strip()
        if not typename:
            raise ValueError(f"Invalid relaxation selector '{selector}': missing type name.")
        if valid_types and typename not in valid_types:
            raise ValueError(f"Type '{typename}' is not present in the loaded samples.")
        components = [component.strip().upper() for component in match.group(2).split(',')]
        if not components or any(component not in "REQH" for component in components):
            raise ValueError(f"Invalid components in '{selector}'. Use only R, E, Q, H.")
        for component in components:
            key = (typename, "REQH".index(component))
            if key in seen:
                raise ValueError(f"Duplicate relaxation parameter {typename}.{component}.")
            seen.add(key)
            result.append(key)
        end = match.end()
    trailing = text[end:].strip().strip(', \t\n')
    if trailing:
        raise ValueError(f"Invalid relaxation selector near '{trailing}'. Expected Type{{R,E,Q,H}}.")
    return result


# ─── Sub-system discovery ───

def scan_data_dir(data_dir):
    """Discover XYZ scan files from naming convention: 'Acceptor_Donor-direction.xyz'.
    e.g. 'H2O-A1_H2O-D1-y.xyz' → donor=H2O-D1, acceptor=H2O-A1, direction=y.
    The direction (y or z) determines which axis the angular scan varies along."""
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
    """Wraps the C++ FitREQ global singleton for Python-side use.

    The C++ library uses a global state machine that cannot be re-initialized
    (loadTypes() twice crashes — see common_caveats.md §4). This class guards
    one-time init with a class-level _initialized flag, and handles system
    switching by calling clearSamples() + loadXYZ() with the new file.

    Key design: evaluate() writes typeREQs directly (bDOFtoTypes=False) instead
    of going through the DOF array. This is faster for interactive GUI sweeps
    but means the DOF array becomes stale — if the optimizer is later run, it
    must call DOFsToTypes() first to sync. The GUI never runs the optimizer,
    so this is safe in practice.
    """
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
            self.fit.setup(imodel=5, EvalJ=1, WriteJ=1, Regularize=1, Epairs=1)
            self.fit.setGlobalParams(kMorse=1.7, Lepairs=1.5)
            self.fit.setFilter(EmodelCut=5.0, EmodelCutStart=2.0, ListOverRepulsive=-1, PrintOverRepulsive=-1, DiscardOverRepulsive=-1)  # eV (GUI shows kcal/mol)
            self.fit.loadTypes()
            FitReqSession._initialized = True

        self._load_system(xyz_path)

    def _load_system(self, xyz_path):
        self.xyz_path = xyz_path
        self.fit.clearSamples()
        self.fit.loadDOFSelection(fname=self.dof_file)
        self.fit.loadXYZ(xyz_path, bAddEpairs=True)
        self.fit.reallocAposPersist()  # allocate persistent position buffer
        self.fit.getBuffs()

        # Zero out epair type params (R,E,Q,H = 0) so that E_model = E_base + phi^T x.
        # Without this, epair charges (Q=±0.5 from AtomTypes.dat) create Coulomb
        # interactions in the full model that are NOT in evalSampleBaseAtoms,
        # causing the linear fit to minimize the wrong objective.
        tr = self.fit.typeREQs
        ntype = tr.shape[0]
        for ityp in range(ntype):
            name = self.fit.getAtomTypeName(ityp)
            if name and name.startswith('E'):
                tr[ityp] = [0.0, 0.0, 0.0, 0.0]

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
        """Evaluate energies with given type parameters and return a grid Gm[angle, distance].

        Writes typeREQs directly (bDOFtoTypes=False) for speed — bypasses DOF mapping.
        The returned grid is in the same (sorted, shifted) coordinate system as Gref,
        using seq to map flat energy array → 2D grid cells.

        For epair types with linear basis, type_params[ityp] = [c0, c1, c2, c3] are
        polynomial coefficients. For nonlinear basis, [w, _, _, H] where w=width, H=amplitude.
        The caller must know which mode is active (epairBasisType sign convention)."""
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

    def get_shifted_energies(self):
        """Return per-sample shifted reference energies (asymptote ≈ 0, eV) in frame order.
        Uses Gref (already shifted by parse_xyz_to_grid) flattened via seq."""
        E = self.Gref[self.seq[:, 0], self.seq[:, 1]]
        return np.where(np.isfinite(E), E, 0.0)

    def get_weight_grid(self, weights):
        """Map per-sample weights (frame order) to 2D grid W[angle, distance] for visualization."""
        W = np.full_like(self.Gref, np.nan)
        nmap = min(len(weights), len(self.seq))
        seq = self.seq[:nmap]
        W[seq[:, 0], seq[:, 1]] = weights[:nmap]
        return W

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

    def evaluate_base_and_correction(self, type_params, kMorse, Lepairs):
        """Evaluate per-sample E_base (isotropic Morse+Coulomb) and E_model.
        Returns (Gm, Gbase, Gcorr) grids [angle, distance], all shifted by ref_shift.
        Gm = full model, Gbase = atom-only baseline, Gcorr = Gm - Gbase (epair correction)."""
        self.fit.setGlobalParams(kMorse=kMorse, Lepairs=Lepairs)
        tr = self.fit.typeREQs
        for ityp, vals in type_params.items():
            tr[ityp] = vals
        nbatch = self.fit.nbatch
        Es = np.zeros(nbatch); Ebase = np.zeros(nbatch)
        for isamp in range(nbatch):
            Ebase[isamp] = self.fit.evalSampleBaseAtoms(isamp)
        _, Es_all, _ = self.fit.getEs(bOmp=False, bDOFtoTypes=False, bEs=True, bFs=False)
        Es = np.array(Es_all[:nbatch])
        _, ref_shift = shift_grid(self.Gref)
        Gm = np.full_like(self.Gref, np.nan)
        Gbase = np.full_like(self.Gref, np.nan)
        nmap = min(len(Es), len(self.seq))
        seq = self.seq[:nmap]
        Gm[seq[:, 0], seq[:, 1]] = Es[:nmap] - ref_shift
        Gbase[seq[:, 0], seq[:, 1]] = Ebase[:nmap] - ref_shift
        Gcorr = Gm - Gbase
        return Gm, Gbase, Gcorr


# ─── Standardized scan plotting (established conventions from diagnose_fit.py / gui_fitreq_pg.py) ───
# Conventions: energies seismic with symmetric scale ±1.2·|Emin_ref|; differences seismic symmetric ±dmax;
# weights magma fixed [0,1]; |error| magma [0,emax]. Polar-native imshow (no Cartesian remapping —
# griddata produces checkerboard artifacts at the repulsive wall, see plot_epair_profiles.py note).

def scan_colorlims(Gref_kcal):
    """Canonical symmetric energy color limits from reference grid (kcal/mol): ±1.2·|Emin|."""
    Emin = float(np.nanmin(Gref_kcal))
    vmax = abs(Emin) * 1.2
    return -vmax, vmax

def imshow_scan(ax, G, angles, distances, title, vmin, vmax, cmap='seismic', xlim=(1.4, 8.0), interp='bicubic'):
    """Canonical polar-native scan panel: x=distance, y=angle, shared color scale."""
    import matplotlib.pyplot as plt
    ext = [distances[0], distances[-1], angles[0], angles[-1]]
    im = ax.imshow(G, extent=ext, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto', interpolation=interp)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('distance [A]', fontsize=8); ax.set_ylabel('angle [deg]', fontsize=8)
    if xlim is not None: ax.set_xlim(*xlim)
    plt.colorbar(im, ax=ax, shrink=0.8)
    return im

def plot_scan_cuts(ax, angles, distances, grids_labels, cut_angles=(-60, -30, 0, 30, 60), unit='kcal/mol'):
    """Canonical 1D cuts: energy vs distance at fixed angles. grids_labels = list of (G, label, color, ls).
    Each angle row plotted in its own panel-row color group; reference usually first."""
    import matplotlib.pyplot as plt
    cmap = plt.cm.tab10
    for ia, acut in enumerate(cut_angles):
        iang = int(np.argmin(np.abs(angles - acut)))
        if abs(angles[iang] - acut) > 6.0: continue
        col = cmap(ia % 10)
        for G, label, ls, alpha in grids_labels:
            row = G[iang, :]
            m = np.isfinite(row)
            ax.plot(distances[m], row[m], ls, color=col, alpha=alpha, lw=1.5,
                    label=f'{label} {angles[iang]:+.0f}°' if acut == cut_angles[0] or label == '' else f'{angles[iang]:+.0f}°')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('distance [A]'); ax.set_ylabel(f'E [{unit}]')
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2)

def plot_scan_comparison(planes_data, fname, suptitle=''):
    """Canonical scan comparison figure: rows = scenarios, cols = [reference, model, model-ref, |error|].
    planes_data: list of rows, each = dict(label, Gref, Gmodel, angles, distances) all in kcal/mol.
    Color scales shared across all rows: energies ±1.2·|Emin_ref| seismic, diffs ±0.5·that, |err| magma."""
    import matplotlib.pyplot as plt
    nrows = len(planes_data)
    vmin, vmax = scan_colorlims(planes_data[0]['Gref'])
    dmax = vmax * 0.5
    emax = max(max(float(np.nanmax(np.abs(rr['Gmodel'] - rr['Gref']))) for rr in planes_data), 1e-10)
    fig, axes = plt.subplots(nrows, 4, figsize=(19, 4.2*nrows))
    if nrows == 1: axes = axes[None, :]
    for j, r in enumerate(planes_data):
        D = r['Gmodel'] - r['Gref']
        a, d = r['angles'], r['distances']
        imshow_scan(axes[j, 0], r['Gref'],   a, d, f"{r['label']} — reference [kcal/mol]", vmin, vmax)
        imshow_scan(axes[j, 1], r['Gmodel'], a, d, f"{r['label']} — model [kcal/mol]", vmin, vmax)
        imshow_scan(axes[j, 2], D,           a, d, f"model - ref  Σ|err|={np.nansum(np.abs(D)):.1f}", -dmax, dmax)
        imshow_scan(axes[j, 3], np.abs(D),   a, d, f"|error|", 0.0, emax, cmap='magma')
    if suptitle: fig.suptitle(suptitle, fontsize=11)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  saved {fname}", flush=True)
    return fname


def plot_stacked_profiles(angles, distances, Gref, Gmodel, Gbase, fname, unit='kcal/mol', rmax=10.0, suptitle=''):
    """Canonical 1D stacked profiles — matplotlib port of gui_fitreq_pg.py::_update_stacked_1d (GUI tab 2).
    Left: E(angle) at reference rmin per angle. Right: E(distance) at reference Emin angle.
    Model decomposed: E_base filled green from zero, E_corr = E_model - E_base stacked orange on top,
    E_ref blue and E_model red solid lines. Uses REFERENCE rmin column index for all components so
    that eBase + eCorr == eModel exactly (same trick as GUI). All grids already shifted, in `unit`."""
    import matplotlib.pyplot as plt
    Gcorr = Gmodel - Gbase
    # reference rmin column per angle
    has_finite = np.any(np.isfinite(Gref), axis=1)
    ir_min = np.full(Gref.shape[0], -1, dtype=int)
    ir_min[has_finite] = np.nanargmin(np.where(np.isfinite(Gref), Gref, np.inf), axis=1)[has_finite]
    valid = ir_min >= 0
    eR = np.full(len(angles), np.nan); eB = eR.copy(); eC = eR.copy(); eM = eR.copy()
    eR[valid] = Gref[valid, ir_min[valid]]
    eB[valid] = Gbase[valid, ir_min[valid]]
    eC[valid] = Gcorr[valid, ir_min[valid]]
    eM[valid] = Gmodel[valid, ir_min[valid]]
    # angle of global reference minimum
    rR = np.full(len(angles), np.nan); rR[valid] = distances[ir_min[valid]]
    iang_emin = int(np.nanargmin(eR)) if np.any(np.isfinite(eR)) else 0
    # distance profiles at Emin angle
    dm = distances <= rmax
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ALPHA = 80.0 / 255.0   # exact GUI brush alpha (pg.mkBrush(..., 80))
    for ax, x, b, c, r_, m_, ttl, xl in [
            (axes[0], angles,   eB,                  eC,                  eR,           eM,           'E(angle) at rmin — stacked',          'Angle [deg]'),
            (axes[1], distances[dm], Gbase[iang_emin,:][dm], Gcorr[iang_emin,:][dm], Gref[iang_emin,:][dm], Gmodel[iang_emin,:][dm], 'E(distance) at Emin angle — stacked', 'Distance [Å]')]:
        bf = np.where(np.isfinite(b), b, 0.0); cf = np.where(np.isfinite(c), c, 0.0)
        # GUI: both fills use fillLevel=0 (fill to zero), orange drawn over green — NOT band-between
        ax.fill_between(x, 0, bf, color='#4CAF50', alpha=ALPHA, lw=0)
        ax.plot(x, bf, color='#4CAF50', lw=1.5, label='E_base (iso)')
        ax.fill_between(x, 0, bf+cf, color='#FF9800', alpha=ALPHA, lw=0)
        ax.plot(x, bf+cf, color='#FF9800', lw=1.5, label='E_corr (epair)')
        ax.plot(x, r_, color='#2196F3', lw=2, label='E_ref (DFT)')
        ax.plot(x, m_, color='#F44336', lw=2, label='E_model')
        ax.set_title(ttl); ax.set_xlabel(xl); ax.set_ylabel(f'E [{unit}]')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)   # GUI: showGrid(x=True,y=True,alpha=0.3), addLegend
    if suptitle: fig.suptitle(suptitle, fontsize=11)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  saved {fname}", flush=True)
    return fname

def plot_profile_comparison(angles, distances, Gref, scenarios, fname, unit='kcal/mol', rmax=10.0, suptitle=''):
    """Multi-scenario variant of the canonical 1D profiles (plot_stacked_profiles / GUI tab 2):
    SAME extraction logic (E(angle) at reference-rmin column, E(distance) at reference Emin angle,
    masked to rmax) but multiple scenario lines in one plot instead of stacked fills.
    scenarios = list of (Gmodel, label, color); reference always blue #2196F3 width 2.
    All grids already shifted, in `unit`. No manual axis ranges (autoscale like GUI)."""
    import matplotlib.pyplot as plt
    has_finite = np.any(np.isfinite(Gref), axis=1)
    ir_min = np.full(Gref.shape[0], -1, dtype=int)
    ir_min[has_finite] = np.nanargmin(np.where(np.isfinite(Gref), Gref, np.inf), axis=1)[has_finite]
    valid = ir_min >= 0
    eR = np.full(len(angles), np.nan)
    eR[valid] = Gref[valid, ir_min[valid]]
    iang_emin = int(np.nanargmin(eR)) if np.any(np.isfinite(eR)) else 0
    dm = distances <= rmax
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    lss = ['-', '--', '-.', ':']   # distinct linestyles per scenario so overlapping curves stay distinguishable
    for ax, ttl, xl in [(axes[0], 'E(angle) at rmin', 'Angle [deg]'), (axes[1], 'E(distance) at Emin angle', 'Distance [Å]')]:
        if ax is axes[0]:
            ax.plot(angles, eR, color='#2196F3', lw=2.5, label='E_ref (DFT)')
            for isc, (Gm, lbl, col) in enumerate(scenarios):
                eM = np.full(len(angles), np.nan)
                eM[valid] = Gm[valid, ir_min[valid]]
                ax.plot(angles, eM, color=col, lw=1.8, ls=lss[isc % len(lss)], label=lbl)
        else:
            ax.plot(distances[dm], Gref[iang_emin, :][dm], color='#2196F3', lw=2.5, label='E_ref (DFT)')
            for isc, (Gm, lbl, col) in enumerate(scenarios):
                ax.plot(distances[dm], Gm[iang_emin, :][dm], color=col, lw=1.8, ls=lss[isc % len(lss)], label=lbl)
        ax.set_title(ttl); ax.set_xlabel(xl); ax.set_ylabel(f'E [{unit}]')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    if suptitle: fig.suptitle(suptitle, fontsize=11)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  saved {fname}", flush=True)
    return fname

def plot_min_lines(angles, distances, grids_labels, fname, unit='kcal/mol', suptitle=''):
    """Canonical min-line plots — matplotlib port of gui_fitreq_pg.py tab-1 bottom plots.
    grids_labels = list of (G, label, color). Left: rmin(angle), right: emin(angle)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for G, label, col in grids_labels:
        rR, eR = extract_min_curves(angles, distances, G)
        axes[0].plot(angles, rR, color=col, lw=2, label=label)
        axes[1].plot(angles, eR, color=col, lw=2, label=label)
    axes[0].set_title('rmin(angle)'); axes[0].set_xlabel('Angle [deg]'); axes[0].set_ylabel('r [Å]')
    axes[1].set_title('emin(angle)'); axes[1].set_xlabel('Angle [deg]'); axes[1].set_ylabel(f'E [{unit}]')
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=0.3)
    if suptitle: fig.suptitle(suptitle, fontsize=11)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  saved {fname}", flush=True)
    return fname

# ─── Shared scan-structure + flexible-epair fit helpers (used by plot_epair_profiles.py, hooklaw_vs_newton.py) ───

def parse_scan_planes(fname):
    """Parse scan comments: per-sample plane ('y'/'z'), distance x0, angle. Returns dict per plane:
    {'angles': sorted unique, 'distances': sorted unique, 'idx': int array [nang, ndist] of sample indices (-1=missing)}.
    IMPORTANT: the packed xyz contains TWO independent scans (z-rotation, y-rotation) — never mix them into one grid."""
    hdr_re = re.compile(r"x0\s+([0-9.]+)\s+([yz])\s+(-?[0-9.]+)")
    planes = {'y': {'samp': []}, 'z': {'samp': []}}
    with open(fname) as f:
        isamp = -1
        for line in f:
            if not line.startswith('#'): continue
            m = hdr_re.search(line)
            if not m: continue
            isamp += 1
            x0, plane, ang = float(m.group(1)), m.group(2), float(m.group(3))
            planes[plane]['samp'].append((isamp, x0, ang))
    out = {}
    for plane, d in planes.items():
        if not d['samp']: continue
        arr = d['samp']
        angles = np.array(sorted(set(a for _, _, a in arr)))
        dists  = np.array(sorted(set(x for _, x, _ in arr)))
        idx = np.full((len(angles), len(dists)), -1, dtype=int)
        amap = {a: i for i, a in enumerate(angles)}
        dmap = {x: i for i, x in enumerate(dists)}
        for isamp, x0, ang in arr:
            idx[amap[ang], dmap[x0]] = isamp
        out[plane] = {'angles': angles, 'distances': dists, 'idx': idx}
    return out

def scan_plane_seqs(fname):
    """Per-plane sample sequences in FILE ORDER (plane blocks are contiguous): {plane: [(isamp, x0, ang), ...]}."""
    hdr_re = re.compile(r"x0\s+([0-9.]+)\s+([yz])\s+(-?[0-9.]+)")
    seqs = {}
    with open(fname) as f:
        isamp = -1
        for line in f:
            if not line.startswith('#'): continue
            m = hdr_re.search(line)
            if not m: continue
            isamp += 1
            seqs.setdefault(m.group(2), []).append((isamp, float(m.group(1)), float(m.group(3))))
    return seqs

def to_grid(Es, plane):
    """Map per-sample energies to the plane's [angle, distance] grid (NaN where no sample)."""
    G = np.full(plane['idx'].shape, np.nan)
    m = plane['idx'] >= 0
    G[m] = Es[plane['idx'][m]]
    return G

def solve_epair_coefs(fit, npow):
    """Solve streamed normal equations and apply epair SR coefficients to typeREQs.
    Returns {epair_type: coefs}. Averages coefficient blocks over all pairs sharing the epair type."""
    from linear_fit import linear_solve
    ATWA, ATWb, sumWB2 = fit.buildNormalEqs_Epair()
    x = linear_solve(ATWA, ATWb)['x']
    mapping = fit.getPairFitsMapping()
    epair_types = set()
    for te, ta, col in mapping:
        for t in (te, ta):
            nm = fit.getAtomTypeName(t)
            if nm.startswith('E'): epair_types.add(t)
    te_cols = {}
    for te, ta, col in mapping:
        et = te if te in epair_types else (ta if ta in epair_types else None)
        if et is None: continue
        te_cols.setdefault(et, []).append(col)
    tr = fit.typeREQs
    coefs_out = {}
    for te, cols in te_cols.items():
        coefs = np.zeros(npow)
        for c in cols: coefs += x[c:c+npow]
        coefs /= len(cols)
        v = list(tr[te]); v[:4] = coefs[:4]; tr[te] = v
        coefs_out[te] = coefs.copy()
    return coefs_out

def set_epair_coefs(fit, coefs):
    """Write epair SR coefficients back into typeREQs (inverse of solve_epair_coefs apply)."""
    tr = fit.typeREQs
    for te, c in coefs.items():
        v = list(tr[te]); v[:4] = c[:4]; tr[te] = v

def eval_all_Es(fit):
    """Per-sample full model energies with current coefficients/displacements (serial path, as GUI)."""
    _, Es, _ = fit.getEs(bOmp=False, bDOFtoTypes=False, bEs=True, bFs=False)
    return np.array(Es, dtype=float)

def plot_profile_shifts(angles, distances, Gref, shift_sets, fname, unit='kcal/mol', rmax=10.0, suptitle=''):
    """Shift-profile variant of the canonical 1D profiles: same extraction logic as plot_profile_comparison
    (reference-rmin column for angular, reference Emin-angle row for radial) but plots ENERGY DIFFERENCES
    (e.g. E_Hook - E_rigid, E_Newton - E_rigid, E_Hook - E_Newton) so small shifts stay visible.
    shift_sets = list of (Gdiff, label, color, linestyle) with Gdiff already in `unit`."""
    import matplotlib.pyplot as plt
    has_finite = np.any(np.isfinite(Gref), axis=1)
    ir_min = np.full(Gref.shape[0], -1, dtype=int)
    ir_min[has_finite] = np.nanargmin(np.where(np.isfinite(Gref), Gref, np.inf), axis=1)[has_finite]
    valid = ir_min >= 0
    eR = np.full(len(angles), np.nan)
    eR[valid] = Gref[valid, ir_min[valid]]
    iang_emin = int(np.nanargmin(eR)) if np.any(np.isfinite(eR)) else 0
    dm = distances <= rmax
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, ttl, xl in [(axes[0], 'shift(angle) at rmin', 'Angle [deg]'), (axes[1], 'shift(distance) at Emin angle', 'Distance [Å]')]:
        for Gd, lbl, col, ls in shift_sets:
            if ax is axes[0]:
                eD = np.full(len(angles), np.nan)
                eD[valid] = Gd[valid, ir_min[valid]]
                ax.plot(angles, eD, color=col, lw=1.8, ls=ls, label=lbl)
            else:
                ax.plot(distances[dm], Gd[iang_emin, :][dm], color=col, lw=1.8, ls=ls, label=lbl)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_title(ttl); ax.set_xlabel(xl); ax.set_ylabel(f'ΔE [{unit}]')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    if suptitle: fig.suptitle(suptitle, fontsize=11)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  saved {fname}", flush=True)
    return fname
