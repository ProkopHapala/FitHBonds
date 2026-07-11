#!/usr/bin/python3 -u
"""
Interactive H-bond fitting GUI using PyQt5 + pyqtgraph (fast GPU rendering).

Based on gui_fitreq.py from FireCore, but replaces matplotlib with pyqtgraph
for real-time slider-driven energy surface visualization.

Features:
  1) Sub-system selection — scan a directory for donor/acceptor pairs, pick from dropdowns
  2) 2D energy surface plots (Ref, Model, Diff) as pyqtgraph ImageItems with seismic colormap
  3) 1D profile plots (r_min vs angle, E_min vs angle) as pyqtgraph line plots
  4) DOF sliders + global params (kMorse, Lepairs) + relax button
  5) Supports both -y and -z scans (two perpendicular directions)

Usage:
  cd tests/tFitREQ
  python3 gui_fitreq_pg.py                          # default data dir
  python3 gui_fitreq_pg.py --data-dir /path/to/wb97m-split/
  python3 gui_fitreq_pg.py --show 0                 # headless (auto-close after 3s)
"""
import sys, os, argparse, time, re
import numpy as np
from scipy.interpolate import griddata

os.environ['PYQTGRAPH_QT_LIB'] = 'PyQt5'

import pyqtgraph as pg
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QFormLayout, QScrollArea, QDoubleSpinBox, QSpinBox, QCheckBox,
                             QPushButton, QLabel, QComboBox, QFileDialog, QMessageBox, QShortcut)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QKeySequence

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyBall import FitREQ as fit

ev2kcal = 23.060548

# ─── XYZ grid parsing (adapted from split_scan_imshow_new.py) ───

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
    """Pad rows to rectangular grid. Returns V[ny,nx], A[ny], rv[nx]."""
    ny, nx = len(rows), max(e - s for s, e in rows)
    V = np.full((ny, nx), np.nan)
    A = np.full((ny,), np.nan)
    rv = np.full((nx,), np.nan)
    for iy, (s, e) in enumerate(rows):
        n = e - s
        V[iy, :n] = vals[s:e]
        try:
            if n > 0: A[iy] = a[s + int(np.nanargmax(r[s:e]))]
        except Exception: pass
        if iy == 0: rv[:n] = r[s:e]
        # If first row was shorter than nx, fill rv from the first full-length row
        if n == nx and not np.all(np.isfinite(rv)):
            rv[:n] = r[s:e]
    return V, A, rv

def parse_xyz_to_grid(fname):
    """Parse XYZ scan file → (V[ny,nx], angles[ny], distances[nx], seq, Es_raw).
    V shape is [n_angles, n_distances] — row=angle, col=distance.
    This maps directly to pyqtgraph ImageItem (row=y-axis, col=x-axis),
    so NO transpose is needed when calling setImage().
    Axis labels: bottom=x=distance, left=y=angle.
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
    # Sort rows by angle — two perpendicular angular scans may share a central point,
    # causing unsorted order. Sort to ensure monotonic angle progression.
    order = np.argsort(A)
    V = V[order, :]
    A = A[order]
    # Build seq in original frame order, mapping each frame to its sorted row position.
    # Frames in XYZ are ordered by original row; Es from getEs() follows same order.
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    seq = []
    for iy_old, (s, e) in enumerate(rows):
        iy_new = inv_order[iy_old]
        for ix in range(e - s):
            seq.append((iy_new, ix))
    # Shift: subtract min energy at largest distance
    last = V[:, -1]
    finite = np.isfinite(last)
    ref = np.nanmin(last[finite]) if np.any(finite) else 0.0
    Vshifted = V - ref
    return Vshifted, A, rv, seq, Es

# ─── Energy grid helpers ───

def shift_grid(G):
    G = G.copy()
    G[np.abs(G) > 1e10] = np.nan
    # G[angle, distance] — use last column (largest distance, ~0 interaction) as reference
    last = G[:, -1] if G.ndim == 2 and G.shape[1] > 0 else np.array([0.0])
    finite = np.isfinite(last)
    ref = np.nanmin(last[finite]) if np.any(finite) else 0.0
    return G - ref, ref

def polar_to_cartesian(G, angles_deg, distances, xlim=(0, 6), ylim=(-4, 4), dx=0.1, method='linear'):
    """Interpolate polar grid G[angle, distance] to cartesian grid [x, y].
    dx = step size in Å for both axes. method: 'linear' or 'nearest'.
    Returns G_cart[ny, nx], x_axis, y_axis."""
    x_axis = np.arange(xlim[0], xlim[1] + dx, dx)
    y_axis = np.arange(ylim[0], ylim[1] + dx, dx)
    nx = len(x_axis); ny = len(y_axis)
    Xg, Yg = np.meshgrid(x_axis, y_axis)
    # Build scattered points from polar grid
    pts = []
    vals = []
    for ia, ang in enumerate(angles_deg):
        if not np.isfinite(ang): continue
        theta = np.radians(ang)
        for ir, r in enumerate(distances):
            if not np.isfinite(r): continue
            v = G[ia, ir]
            if not np.isfinite(v): continue
            pts.append([r * np.cos(theta), r * np.sin(theta)])
            vals.append(v)
    pts = np.array(pts)
    vals = np.array(vals)
    G_cart = griddata(pts, vals, (Xg, Yg), method=method)
    return G_cart, x_axis, y_axis

def parse_first_fragment(xyz_path, tmp_path='/tmp/_fitreq_sample0.xyz'):
    """Export sample 0 from C++ and parse first-fragment atoms + epairs.
    Returns list of (name, x, y, z, is_epair) for atoms in fragment 0 (indices < n0)."""
    import tempfile
    fit.exportSampleToXYZ(0, tmp_path)
    atoms = []
    with open(tmp_path) as f:
        lines = f.readlines()
    i = 0
    natoms = int(lines[i].strip()); i += 1
    header = lines[i].strip(); i += 1
    m = re.search(r'n0\s+(\d+)', header)
    n0 = int(m.group(1)) if m else natoms
    for j in range(natoms):
        parts = lines[i + j].split()
        name = parts[0]
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        is_epair = len(parts) > 5  # host index appended for epairs
        if j < n0:
            atoms.append((name, x, y, z, is_epair))
    return atoms

def extract_min_curves(angles, distances, G):
    """For each angle row in G[angles, distances], find (rmin, emin)."""
    nA = len(angles)
    rmin = np.full(nA, np.nan)
    emin = np.full(nA, np.nan)
    for j in range(nA):
        row = G[j, :] if G.shape[0] > j else np.array([])
        if row.size > 0 and np.any(np.isfinite(row)):
            idx = int(np.nanargmin(row))
            emin[j] = row[idx]
            rmin[j] = distances[idx] if idx < len(distances) else np.nan
    return rmin, emin

# ─── DOF file parsing (from gui_fitreq.py) ───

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
        base = fn[:-4]  # remove .xyz
        # Split on last '-' to get direction (y or z)
        m = re.match(r'(.+)-([yz])$', base)
        if not m: continue
        core, direction = m.group(1), m.group(2)
        # Split into acceptor and donor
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

# ─── Session class (adapted from gui_fitreq.py) ───

class FitReqSession:
    _initialized = False  # class-level flag: setup/loadTypes done once per process

    def __init__(self, xyz_path, dof_file):
        self.xyz_path = xyz_path
        self.dof_file = dof_file
        self.dof_data = parse_dof_file(self.dof_file)

        # One-time C++ library initialization (cannot reload types in same process —
        # calling loadTypes() twice causes "ElementType is duplicated" crash)
        if not FitReqSession._initialized:
            fit.setVerbosity(0, PrintDOFs=0, PrintfDOFs=0, PrintBeforReg=0, PrintAfterReg=0)
            fit.setup(imodel=2, EvalJ=1, WriteJ=1, Regularize=1, Epairs=1)
            fit.setGlobalParams(kMorse=1.7, Lepairs=0.9)
            fit.loadTypes()
            FitReqSession._initialized = True

        # Per-system loading (safe to repeat)
        self._load_system(xyz_path)

    def _load_system(self, xyz_path):
        """Load XYZ + DOF selection into C++ and parse grid. Safe to call multiple times."""
        self.xyz_path = xyz_path
        fit.loadDOFSelection(fname=self.dof_file)
        fit.loadXYZ(xyz_path, bAddEpairs=True)
        fit.getBuffs()

        self.dof_names = fit.loadDOFnames(self.dof_file)
        self.nDOFs = len(self.dof_names)

        # Parse reference grid
        result = parse_xyz_to_grid(xyz_path)
        if result[0] is None:
            raise RuntimeError(f"Failed to parse {xyz_path}")
        self.Gref, self.angles, self.distances, self.seq, self.Erefs_raw = result
        self.GRS, _ = shift_grid(self.Gref)

    def _load_grid(self):
        """Re-parse grid from current xyz_path (after clearSamples + loadXYZ)."""
        result = parse_xyz_to_grid(self.xyz_path)
        if result[0] is None:
            raise RuntimeError(f"Failed to parse {self.xyz_path}")
        self.Gref, self.angles, self.distances, self.seq, self.Erefs_raw = result
        self.GRS, _ = shift_grid(self.Gref)

    def evaluate(self, dof_values, kMorse, Lepairs):
        """Set DOFs, evaluate model energies, map to 2D grid."""
        fit.setGlobalParams(kMorse=kMorse, Lepairs=Lepairs)
        for i in range(self.nDOFs):
            fit.DOFs[i] = dof_values[i]
        _, Es, _ = fit.getEs(bOmp=False, bDOFtoTypes=True, bEs=True, bFs=False)
        Gm = np.full_like(self.Gref, np.nan)
        nmap = min(len(Es), len(self.seq))
        for i in range(nmap):
            irow, icol = self.seq[i]
            Gm[irow, icol] = Es[i]
        return Gm

# ─── Main GUI ───

class FitReqGUI(QMainWindow):
    def __init__(self, data_dir, dof_file, session=None):
        super().__init__()
        self.data_dir = data_dir
        self.dof_file = dof_file
        self.pairs = scan_data_dir(data_dir)
        self.session = session
        self.setWindowTitle("FitHBonds Interactive Fitting (pyqtgraph)")
        self.resize(1800, 850)

        self.ref_e_min, self.ref_e_max = None, None
        self.ref_r_min, self.ref_r_max = None, None
        # Build seismic colormap from matplotlib (blue-white-red, darker extremes)
        import matplotlib.pyplot as _plt
        _cmap_mpl = _plt.get_cmap('seismic')
        _pos = np.linspace(0, 1, 256)
        _colors = _cmap_mpl(_pos)
        self.cmap = pg.ColorMap(pos=_pos, color=(_colors[:, :3] * 255).astype(np.uint8))

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # Left: controls
        main_layout.addWidget(self._create_controls(), stretch=0)

        # Right: plots
        main_layout.addWidget(self._create_plots(), stretch=1)

        # Debounce timer
        self.update_timer = QTimer()
        self.update_timer.setSingleShot(True)
        self.update_timer.timeout.connect(self.do_evaluate_and_plot)

        # Relax hotkey
        self.shortcut_relax = QShortcut(QKeySequence("R"), self)
        self.shortcut_relax.activated.connect(self.run_relax)

        if self.session is not None:
            self._init_dof_spins()
            self.do_evaluate_and_plot()
        elif self.pairs:
            # Auto-load default system (H2O-D1 + H2O-A1 + y) on startup
            # Use 0ms timer to ensure combos are populated before loading
            QTimer.singleShot(0, self.load_selected_system)

    def _create_controls(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(320)
        content = QWidget()
        layout = QFormLayout(content)

        # ── Sub-system selection
        layout.addRow(QLabel("<b>Sub-system Selection</b>"))

        self.combo_donor = QComboBox()
        self.combo_acceptor = QComboBox()
        self.combo_direction = QComboBox()
        self.combo_direction.addItems(["y", "z"])
        self.btn_load = QPushButton("Load System")
        self.btn_load.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold;")
        self.btn_load.clicked.connect(self.load_selected_system)

        donors = get_unique_donors(self.pairs)
        self.combo_donor.addItems(donors)
        self.combo_donor.currentTextChanged.connect(self._update_acceptors)
        # Default to H2O-D1 / H2O-A1 if available
        default_donor = "H2O-D1" if "H2O-D1" in donors else (donors[0] if donors else "")
        self.combo_donor.setCurrentText(default_donor)
        default_acceptor = "H2O-A1" if "H2O-A1" in [self.combo_acceptor.itemText(i) for i in range(self.combo_acceptor.count())] else ""
        if default_acceptor:
            self.combo_acceptor.setCurrentText(default_acceptor)

        layout.addRow("Donor:", self.combo_donor)
        layout.addRow("Acceptor:", self.combo_acceptor)
        layout.addRow("Direction:", self.combo_direction)
        layout.addRow(self.btn_load)

        # ── File operations
        btn_row = QHBoxLayout()
        btn_save = QPushButton("Save DOFs")
        btn_save.clicked.connect(self.save_dofs)
        btn_load = QPushButton("Load DOFs")
        btn_load.clicked.connect(self.load_dofs)
        btn_row.addWidget(btn_save); btn_row.addWidget(btn_load)
        layout.addRow(btn_row)

        # ── Global params
        layout.addRow(QLabel("<b>Globals</b>"))
        self.spin_kMorse = QDoubleSpinBox(); self.spin_kMorse.setRange(0, 10); self.spin_kMorse.setSingleStep(0.05); self.spin_kMorse.setValue(1.7)
        self.spin_Lepairs = QDoubleSpinBox(); self.spin_Lepairs.setRange(0, 5); self.spin_Lepairs.setSingleStep(0.05); self.spin_Lepairs.setValue(0.9)
        layout.addRow("kMorse:", self.spin_kMorse)
        layout.addRow("Lepairs:", self.spin_Lepairs)

        # ── View mode
        self.combo_view = QComboBox()
        self.combo_view.addItems(["Polar [angle,distance]", "Cartesian [x,y]"])
        self.combo_view.currentIndexChanged.connect(self.trigger_update)
        layout.addRow("View:", self.combo_view)

        # ── Show atoms overlay
        self.chk_show_atoms = QCheckBox("Show atoms")
        self.chk_show_atoms.setChecked(True)
        self.chk_show_atoms.stateChanged.connect(self.trigger_update)
        layout.addRow(self.chk_show_atoms)

        # ── Smooth image interpolation
        self.chk_smooth = QCheckBox("Smooth image")
        self.chk_smooth.setChecked(True)
        self.chk_smooth.stateChanged.connect(self._toggle_smooth)
        layout.addRow(self.chk_smooth)

        # ── Relaxation params
        layout.addRow(QLabel("<b>Relaxation</b>"))
        self.chk_soft_clamp = QCheckBox("Soft Clamp"); self.chk_soft_clamp.setChecked(True)
        self.spin_sc_start = QDoubleSpinBox(); self.spin_sc_start.setRange(0, 10); self.spin_sc_start.setValue(4.0)
        self.spin_sc_max = QDoubleSpinBox(); self.spin_sc_max.setRange(0, 10); self.spin_sc_max.setValue(6.0)
        self.chk_user_weights = QCheckBox("User Weights"); self.chk_user_weights.setChecked(True)
        self.spin_w_a = QDoubleSpinBox(); self.spin_w_a.setRange(0, 10); self.spin_w_a.setValue(1.0)
        self.spin_w_alpha = QDoubleSpinBox(); self.spin_w_alpha.setRange(0, 10); self.spin_w_alpha.setValue(4.0)
        self.spin_n_before = QSpinBox(); self.spin_n_before.setRange(1, 1000); self.spin_n_before.setValue(100)
        self.spin_emin_min = QDoubleSpinBox(); self.spin_emin_min.setRange(-1, 1); self.spin_emin_min.setSingleStep(0.01); self.spin_emin_min.setValue(-0.02)
        self.spin_nstep = QSpinBox(); self.spin_nstep.setRange(1, 10000); self.spin_nstep.setValue(100)
        layout.addRow(self.chk_soft_clamp)
        layout.addRow("SC Start:", self.spin_sc_start)
        layout.addRow("SC Max:", self.spin_sc_max)
        layout.addRow(self.chk_user_weights)
        layout.addRow("W a:", self.spin_w_a)
        layout.addRow("W alpha:", self.spin_w_alpha)
        layout.addRow("n_before:", self.spin_n_before)
        layout.addRow("Emin min:", self.spin_emin_min)
        layout.addRow("n_steps:", self.spin_nstep)

        btn_relax = QPushButton("Relax (Hotkey: R)")
        btn_relax.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        btn_relax.clicked.connect(self.run_relax)
        layout.addRow(btn_relax)

        # ── DOF params (populated after session loads)
        layout.addRow(QLabel("<b>DOF Parameters</b>"))
        self.dof_container = QWidget()
        self.dof_layout = QFormLayout(self.dof_container)
        layout.addRow(self.dof_container)
        self.dof_spins = []
        self.k_spins = []

        # Connections
        self.spin_kMorse.valueChanged.connect(self.trigger_update)
        self.spin_Lepairs.valueChanged.connect(self.trigger_update)

        scroll.setWidget(content)
        return scroll

    def _update_acceptors(self, donor):
        self.combo_acceptor.clear()
        acceptors = get_unique_acceptors(self.pairs, donor=donor)
        self.combo_acceptor.addItems(acceptors)

    def load_selected_system(self):
        donor = self.combo_donor.currentText()
        acceptor = self.combo_acceptor.currentText()
        direction = self.combo_direction.currentText()
        # Find matching file
        match = None
        for p in self.pairs:
            if p['donor'] == donor and p['acceptor'] == acceptor and p['direction'] == direction:
                match = p; break
        if match is None:
            QMessageBox.warning(self, "Not Found", f"No file found for {donor}+{acceptor} ({direction})")
            return
        xyz_path = os.path.join(self.data_dir, match['filename'])
        print(f"Loading: {xyz_path}")
        if self.session is not None:
            # Reload XYZ in same process — clear old samples first
            fit.clearSamples()
            self.session._load_system(xyz_path)
            self.ref_e_min = self.ref_e_max = None
            self.ref_r_min = self.ref_r_max = None
            self.do_evaluate_and_plot()
            self.setWindowTitle(f"FitHBonds — {match['label']}")
            return
        try:
            self.session = FitReqSession(xyz_path, self.dof_file)
            self._init_dof_spins()
            self.ref_e_min = self.ref_e_max = None
            self.ref_r_min = self.ref_r_max = None
            self.do_evaluate_and_plot()
            self.setWindowTitle(f"FitHBonds — {match['label']}")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))

    def _init_dof_spins(self):
        # Clear old spins
        for s in self.dof_spins + self.k_spins:
            s.deleteLater()
        self.dof_spins = []; self.k_spins = []
        # Remove old rows
        while self.dof_layout.rowCount() > 0:
            self.dof_layout.removeRow(0)
        # Create new
        for i, d in enumerate(self.session.dof_data):
            row = QHBoxLayout()
            val_spin = QDoubleSpinBox()
            val_spin.setRange(-10.0, 10.0); val_spin.setDecimals(5); val_spin.setSingleStep(0.01)
            val_spin.setValue(d['xstart'])
            val_spin.valueChanged.connect(self.trigger_update)
            k_spin = QDoubleSpinBox()
            k_spin.setRange(0.0, 1000.0); k_spin.setDecimals(3); k_spin.setSingleStep(0.1)
            k_spin.setValue(d['K0'])
            row.addWidget(val_spin); row.addWidget(QLabel(" K:")); row.addWidget(k_spin)
            self.dof_spins.append(val_spin); self.k_spins.append(k_spin)
            name = self.session.dof_names[i] if i < len(self.session.dof_names) else f"DOF{i}"
            self.dof_layout.addRow(f"{name}:", row)

    def _create_plots(self):
        container = QWidget()
        layout = QVBoxLayout(container)

        # Top row: 3 imshow panels side-by-side (Ref, Model, Diff) with colorbars
        self.gfx = pg.GraphicsLayoutWidget()
        layout.addWidget(self.gfx, stretch=3)

        self.img_ref = None; self.img_model = None; self.img_diff = None
        self.plot_ref = None; self.plot_model = None; self.plot_diff = None
        self.cbar_ref = None; self.cbar_model = None; self.cbar_diff = None

        # Reference panel
        self.plot_ref = self.gfx.addPlot(title="Reference")
        self.img_ref = pg.ImageItem()
        self.img_ref.setColorMap(self.cmap)
        self.plot_ref.addItem(self.img_ref)
        self._set_plot_labels_polar(self.plot_ref)
        self.cbar_ref = pg.ColorBarItem(values=(-1, 1), colorMap=self.cmap, width=10)
        self.cbar_ref.setImageItem(self.img_ref, insert_in=self.plot_ref)

        # Model panel (same row)
        self.plot_model = self.gfx.addPlot(title="Model")
        self.img_model = pg.ImageItem()
        self.img_model.setColorMap(self.cmap)
        self.plot_model.addItem(self.img_model)
        self._set_plot_labels_polar(self.plot_model)
        self.cbar_model = pg.ColorBarItem(values=(-1, 1), colorMap=self.cmap, width=10)
        self.cbar_model.setImageItem(self.img_model, insert_in=self.plot_model)

        # Difference panel (same row)
        self.plot_diff = self.gfx.addPlot(title="Difference")
        self.img_diff = pg.ImageItem()
        self.img_diff.setColorMap(self.cmap)
        self.plot_diff.addItem(self.img_diff)
        self._set_plot_labels_polar(self.plot_diff)
        self.cbar_diff = pg.ColorBarItem(values=(-1, 1), colorMap=self.cmap, width=10)
        self.cbar_diff.setImageItem(self.img_diff, insert_in=self.plot_diff)

        # Bilinear interpolation (toggled by checkbox)
        from PyQt5.QtGui import QPainter
        self._painter_smooth = QPainter.SmoothPixmapTransform
        self.gfx.setRenderHint(self._painter_smooth, self.chk_smooth.isChecked())

        # Atom overlay items (for cartesian mode)
        self.atom_scatters = {}
        self.atom_labels = {}
        for key, plot in [('ref', self.plot_ref), ('model', self.plot_model), ('diff', self.plot_diff)]:
            sc = pg.ScatterPlotItem(size=10, pen=pg.mkPen('w', width=1.5), brush=pg.mkBrush(255, 255, 255, 200))
            plot.addItem(sc)
            self.atom_scatters[key] = sc
            self.atom_labels[key] = []

        # Bottom row: 2 line plots (r_min vs angle, E_min vs angle)
        line_row = QHBoxLayout()
        self.plot_rmin = pg.PlotWidget(title="r_min(angle)")
        self.plot_rmin.setLabel('bottom', 'Angle [deg]'); self.plot_rmin.setLabel('left', 'Distance [Å]')
        self.plot_rmin.showGrid(x=True, y=True, alpha=0.3)
        line_row.addWidget(self.plot_rmin)

        self.plot_emin = pg.PlotWidget(title="E_min(angle)")
        self.plot_emin.setLabel('bottom', 'Angle [deg]'); self.plot_emin.setLabel('left', 'Energy')
        self.plot_emin.showGrid(x=True, y=True, alpha=0.3)
        line_row.addWidget(self.plot_emin)

        line_container = QWidget()
        line_container.setLayout(line_row)
        layout.addWidget(line_container, stretch=1)

        return container

    def _set_plot_labels_polar(self, plot):
        plot.setLabel('bottom', 'Angle [deg]'); plot.setLabel('left', 'Distance [Å]')

    def _set_plot_labels_cart(self, plot, direction='y'):
        plot.setLabel('bottom', 'x [Å]'); plot.setLabel('left', f'{direction} [Å]')
        # x: [0,6] (approach axis), y/z: [-4,4] (perpendicular)

    def _toggle_smooth(self):
        self.gfx.setRenderHint(self._painter_smooth, self.chk_smooth.isChecked())

    def _update_atom_overlay(self, bCart):
        """Show/hide atom dots and labels on cartesian plots."""
        direction = self.combo_direction.currentText()  # "y" or "z"
        for key in self.atom_scatters:
            sc = self.atom_scatters[key]
            plot = {'ref': self.plot_ref, 'model': self.plot_model, 'diff': self.plot_diff}[key]
            # Remove old text labels
            for lbl in self.atom_labels[key]:
                plot.removeItem(lbl)
            self.atom_labels[key] = []
            if not bCart:
                sc.setData([], [])
                continue
            try:
                atoms = parse_first_fragment(self.session.xyz_path)
            except Exception as e:
                print(f"_update_atom_overlay: {e}")
                sc.setData([], [])
                continue
            # NOTE: direction label in filename is swapped w.r.t. molecular axes:
            # filename "-y" means scan in x-z plane, "-z" means scan in x-y plane.
            # This is likely a historical naming convention in the scan generation.
            if direction == 'y':
                xs = [a[1] for a in atoms]  # x
                ys = [a[3] for a in atoms]  # z
            else:  # 'z'
                xs = [a[1] for a in atoms]  # x
                ys = [a[2] for a in atoms]  # y
            # Different symbol for epairs vs core atoms
            brushes = []
            for a in atoms:
                if a[4]:  # epair
                    brushes.append(pg.mkBrush(100, 200, 255, 200))  # light blue
                else:
                    brushes.append(pg.mkBrush(255, 255, 100, 220))  # yellow
            sc.setData(x=xs, y=ys, brush=brushes, size=5, pen=None, symbol='o')
            # Add text labels: name + index (e.g. N1, E5)
            core_idx = 0; epair_idx = 0
            for ia, a in enumerate(atoms):
                name = a[0]
                is_epair = a[4]
                if is_epair:
                    label = f"E{epair_idx}"; epair_idx += 1
                else:
                    label = f"{name}{core_idx}"; core_idx += 1
                txt = pg.TextItem(label, color='w', anchor=(0.5, 0.5))
                txt.setPos(xs[ia], ys[ia])
                plot.addItem(txt)
                self.atom_labels[key].append(txt)

    def trigger_update(self):
        self.update_timer.start(150)  # 150ms debounce

    def do_evaluate_and_plot(self):
        if self.session is None: return
        dof_values = [s.value() for s in self.dof_spins]
        kM = self.spin_kMorse.value(); Lep = self.spin_Lepairs.value()
        Gm = self.session.evaluate(dof_values, kM, Lep)

        # Shift both ref and model by the same amount (ref's last-column min at r=20Å)
        GRS_shifted, ref_shift = shift_grid(self.session.Gref)
        Gm_clean = Gm.copy()
        Gm_clean[np.abs(Gm_clean) > 1e10] = np.nan
        GMS = (Gm_clean - ref_shift) if Gm is not None else None

        fac = ev2kcal  # always kcal/mol
        unit = "kcal/mol"

        GRS_plot = GRS_shifted * fac
        GMS_plot = GMS * fac if GMS is not None else None

        # Color limits: use reference Emin for ALL plots (same scale everywhere)
        Emin_ref = float(np.nanmin(GRS_plot)) if np.any(np.isfinite(GRS_plot)) else -1.0
        vmin = min(Emin_ref * 1.2, 0.0)  # ensure vmin <= 0
        vmax = -vmin

        # View mode: polar [angle,distance] or cartesian [x,y]
        bCart = self.combo_view.currentIndex() == 1

        if bCart:
            # G_cart[row=y, col=x]; keep NumPy ordering unchanged.
            GRS_cart, x_ax, y_ax = polar_to_cartesian(GRS_plot, self.session.angles, self.session.distances)
            self.img_ref.setImage(GRS_cart, levels=[vmin, vmax], axisOrder='row-major')
            self.cbar_ref.setLevels(values=(vmin, vmax))
            self.plot_ref.setTitle(f"Reference ({unit})")
            if GMS_plot is not None:
                GMS_cart, _, _ = polar_to_cartesian(GMS_plot, self.session.angles, self.session.distances)
                self.img_model.setImage(GMS_cart, levels=[vmin, vmax], axisOrder='row-major')
                self.cbar_model.setLevels(values=(vmin, vmax))
                self.plot_model.setTitle(f"Model ({unit})")
                D_cart = GMS_cart - GRS_cart
                self.img_diff.setImage(D_cart, levels=[vmin, vmax], axisOrder='row-major')
                self.cbar_diff.setLevels(values=(vmin, vmax))
                self.plot_diff.setTitle(f"Difference ({unit})")
            for p, img in [(self.plot_ref, self.img_ref), (self.plot_model, self.img_model), (self.plot_diff, self.img_diff)]:
                self._set_plot_labels_cart(p, direction=self.combo_direction.currentText())
                img.setRect(x_ax[0], y_ax[0], x_ax[-1] - x_ax[0], y_ax[-1] - y_ax[0])
                p.setAspectLocked(True, ratio=1.0)
            self._update_atom_overlay(bCart=self.chk_show_atoms.isChecked())
        else:
            # Polar grid: V[angle, distance] passed directly to setImage()
            self.img_ref.setImage(GRS_plot, levels=[vmin, vmax])
            self.cbar_ref.setLevels(values=(vmin, vmax))
            self.plot_ref.setTitle(f"Reference ({unit})")
            if GMS_plot is not None:
                self.img_model.setImage(GMS_plot, levels=[vmin, vmax])
                self.cbar_model.setLevels(values=(vmin, vmax))
                self.plot_model.setTitle(f"Model ({unit})")
                D = GMS_plot - GRS_plot
                self.img_diff.setImage(D, levels=[vmin, vmax])
                self.cbar_diff.setLevels(values=(vmin, vmax))
                self.plot_diff.setTitle(f"Difference ({unit})")
            dist_finite = self.session.distances[np.isfinite(self.session.distances)]
            ang_finite = self.session.angles[np.isfinite(self.session.angles)]
            for p, img in [(self.plot_ref, self.img_ref), (self.plot_model, self.img_model), (self.plot_diff, self.img_diff)]:
                self._set_plot_labels_polar(p)
                img.setRect(0, 0, img.width(), img.height())
                p.setAspectLocked(False)
                p.getAxis('bottom').setRange(ang_finite[0], ang_finite[-1])
                p.getAxis('left').setRange(dist_finite[0], dist_finite[-1])
            self._update_atom_overlay(bCart=False)

        # 1D min-line profiles
        rR, eR = extract_min_curves(self.session.angles, self.session.distances, GRS_shifted)
        rM = eM = None
        if GMS is not None:
            rM, eM = extract_min_curves(self.session.angles, self.session.distances, GMS)

        eR_plot = eR * fac
        eM_plot = eM * fac if eM is not None else None

        # Fixed limits from reference (first call only)
        if self.ref_e_min is None and np.any(np.isfinite(eR_plot)):
            span = np.nanmax(eR_plot) - np.nanmin(eR_plot)
            self.ref_e_min = float(np.nanmin(eR_plot) - 0.2 * span)
            self.ref_e_max = float(np.nanmax(eR_plot) + 0.2 * span)
        if self.ref_r_min is None and np.any(np.isfinite(rR)):
            span = np.nanmax(rR) - np.nanmin(rR)
            self.ref_r_min = float(np.nanmin(rR) - 0.2 * span)
            self.ref_r_max = float(np.nanmax(rR) + 0.2 * span)

        # Update line plots
        self.plot_rmin.clear()
        self.plot_rmin.plot(self.session.angles, rR, pen='k', symbol='o', symbolSize=4, name='Ref')
        if rM is not None:
            self.plot_rmin.plot(self.session.angles, rM, pen='r', symbol='o', symbolSize=4, name='Model')
        if self.ref_r_min is not None:
            self.plot_rmin.setYRange(self.ref_r_min, self.ref_r_max)

        self.plot_emin.clear()
        self.plot_emin.plot(self.session.angles, eR_plot, pen='k', symbol='o', symbolSize=4, name='Ref')
        if eM_plot is not None:
            self.plot_emin.plot(self.session.angles, eM_plot, pen='r', symbol='o', symbolSize=4, name='Model')
        if self.ref_e_min is not None:
            self.plot_emin.setYRange(self.ref_e_min, self.ref_e_max)
        self.plot_emin.setLabel('left', f'E [{unit}]')

    def save_dofs(self):
        if self.session is None: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save DOF Selection", "dofSelection_saved.dat", "Data Files (*.dat)")
        if fname:
            for i, d in enumerate(self.session.dof_data):
                d['xstart'] = self.dof_spins[i].value()
                d['K0'] = self.k_spins[i].value()
            write_dof_file(fname, self.session.dof_data)
            QMessageBox.information(self, "Saved", f"Saved to {fname}")

    def load_dofs(self):
        if self.session is None: return
        fname, _ = QFileDialog.getOpenFileName(self, "Load DOF Selection", "", "Data Files (*.dat)")
        if fname:
            new_data = parse_dof_file(fname)
            if len(new_data) == self.session.nDOFs:
                self.session.dof_data = new_data
                for i, d in enumerate(self.session.dof_data):
                    self.dof_spins[i].blockSignals(True)
                    self.k_spins[i].blockSignals(True)
                    self.dof_spins[i].setValue(d['xstart'])
                    self.k_spins[i].setValue(d['K0'])
                    self.dof_spins[i].blockSignals(False)
                    self.k_spins[i].blockSignals(False)
                self.trigger_update()
            else:
                QMessageBox.warning(self, "Error", "Mismatch in number of DOFs.")

    def run_relax(self):
        if self.session is None: return
        print("Starting relaxation..."); sys.stdout.flush()
        for i, d in enumerate(self.session.dof_data):
            d['xstart'] = self.dof_spins[i].value()
            d['K0'] = self.k_spins[i].value()
        tmp_dof = "_tmp_dofs.dat"
        write_dof_file(tmp_dof, self.session.dof_data)
        fit.loadDOFSelection(tmp_dof)
        fit.getBuffs()

        kM = self.spin_kMorse.value(); Lep = self.spin_Lepairs.value()
        fit.setGlobalParams(kMorse=kM, Lepairs=Lep)

        if self.chk_user_weights.isChecked():
            Erefs, x0s = fit.read_xyz_data(self.session.xyz_path)
            weight_func = lambda E: fit.exp_weight_func(E, a=self.spin_w_a.value(), alpha=self.spin_w_alpha.value())
            weights0, _ = fit.split_and_weight_curves(Erefs, x0s,
                n_before_min=self.spin_n_before.value(),
                weight_func=weight_func, EminMin=self.spin_emin_min.value())
            fit.setWeights(weights0)

        nstep = self.spin_nstep.value()
        fit.run(iparallel=0, ialg=1, nstep=nstep, Fmax=1e-8, dt=0.05, damping=0.0, max_step=0.1, bClamp=True)
        fit.getBuffs()

        vals = np.array(fit.DOFs)
        for i in range(self.session.nDOFs):
            self.dof_spins[i].blockSignals(True)
            self.dof_spins[i].setValue(float(vals[i]))
            self.dof_spins[i].blockSignals(False)

        print("Relaxation complete."); sys.stdout.flush()
        self.do_evaluate_and_plot()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Interactive H-bond fitting with pyqtgraph')
    parser.add_argument('--data-dir', type=str, default='/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/confs/wb97m-split/', help='Directory with XYZ scan files')
    parser.add_argument('--dof-file', type=str, default='dofSelection_H2O_Morse.dat', help='DOF selection file')
    parser.add_argument('--xyz', type=str, default=None, help='Direct XYZ path (skip sub-system selection)')
    parser.add_argument('--show', type=int, default=1, help='1=show window (default), 0=headless auto-close after 3s')
    args = parser.parse_args()

    app = QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)

    session = None
    if args.xyz:
        session = FitReqSession(args.xyz, args.dof_file)

    gui = FitReqGUI(args.data_dir, args.dof_file, session=session)
    gui.show()

    if args.show == 0:
        from PyQt5.QtCore import QTimer as _QTimer
        _QTimer.singleShot(3000, app.quit)

    sys.exit(app.exec_())
