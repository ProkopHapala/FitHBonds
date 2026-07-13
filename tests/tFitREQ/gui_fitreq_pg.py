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
import sys, os, argparse
import numpy as np

os.environ['PYQTGRAPH_QT_LIB'] = 'PyQt5'

import pyqtgraph as pg
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QFormLayout, QScrollArea, QDoubleSpinBox, QSpinBox, QCheckBox,
                             QPushButton, QLabel, QComboBox, QFileDialog, QMessageBox, QShortcut)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QKeySequence

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyBall import FitREQ as fit

from fitreq_backend import (
    parse_xyz_to_grid, shift_grid, polar_to_cartesian, extract_min_curves,
    parse_dof_file, write_dof_file,
    scan_data_dir, get_unique_donors, get_unique_acceptors,
    FitReqSession, ev2kcal,
)
from basis_functions import (smoothstep_down, R4blob_pow, lorentzian,
    epair_poly_exp, epair_poly_gauss, epair_smoothstep_pow, epair_fc_lorentz, R4blob)
from linear_fit import linear_solve, rss_from_normal_eqs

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
        self._layout_cache = None  # cache for get_sample_layout result
        self._apos_persist = None  # cache for get_apos_persist buffer view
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
            self._sync_epair_basis()
            self.update_epair_plots()
            self.do_evaluate_and_plot()
        elif self.pairs:
            # Auto-load default system (H2O-D1 + H2O-A1 + y) on startup
            # Use 0ms timer to ensure combos are populated before loading
            QTimer.singleShot(0, self.load_selected_system)

    def _create_controls(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(420)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # Compact style: small font, zero margins, tight spacing
        scroll.setStyleSheet("""
            QScrollArea { border: none; }
            QWidget { font-size: 9px; }
            QDoubleSpinBox, QSpinBox { max-height: 18px; min-height: 18px; padding: 0px 1px; font-size: 9px; }
            QComboBox { max-height: 18px; min-height: 18px; padding: 0px 1px; font-size: 9px; }
            QPushButton { max-height: 20px; min-height: 20px; padding: 0px 4px; font-size: 9px; }
            QCheckBox { font-size: 9px; spacing: 2px; }
            QLabel { font-size: 9px; }
        """)
        content = QWidget()
        content.setStyleSheet("margin: 0px; padding: 0px;")
        layout = QFormLayout(content)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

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
        self.combo_view.setCurrentIndex(1)  # default to Cartesian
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

        # ── Ignore Hb (zero H-bond params from AtomTypes.dat)
        self.chk_ignore_hb = QCheckBox("Ignore Hb")
        self.chk_ignore_hb.setChecked(True)
        self.chk_ignore_hb.stateChanged.connect(self.trigger_update)
        layout.addRow(self.chk_ignore_hb)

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

        # ── Linear Epair Fitting
        layout.addRow(QLabel("<b>Linear Epair Fitting</b>"))
        self.combo_epair_basis = QComboBox()
        self.combo_epair_basis.addItems(["polyExp (linear)", "polyGauss (linear)", "smoothstep (linear)", "gauss (nonlinear)", "exp (nonlinear)", "fcLorentz (nonlinear)"])
        self.combo_epair_basis.setCurrentIndex(0)  # polyExp default
        layout.addRow("Basis:", self.combo_epair_basis)

        self.spin_epair_rc = QDoubleSpinBox(); self.spin_epair_rc.setRange(0.5, 20.0); self.spin_epair_rc.setSingleStep(0.1); self.spin_epair_rc.setValue(3.0)
        layout.addRow("Rc [Å]:", self.spin_epair_rc)

        self.spin_epair_npow = QSpinBox(); self.spin_epair_npow.setRange(1, 4); self.spin_epair_npow.setValue(2)
        layout.addRow("n_pow:", self.spin_epair_npow)

        self.spin_epair_prior = QDoubleSpinBox(); self.spin_epair_prior.setRange(0, 100); self.spin_epair_prior.setSingleStep(0.001); self.spin_epair_prior.setDecimals(4); self.spin_epair_prior.setValue(0.01)
        layout.addRow("Prior:", self.spin_epair_prior)

        btn_fit_epairs = QPushButton("Fit Epairs (Linear)")
        btn_fit_epairs.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold;")
        btn_fit_epairs.clicked.connect(self.run_fit_epairs)
        layout.addRow(btn_fit_epairs)

        self.combo_epair_basis.currentIndexChanged.connect(self.update_epair_plots)
        self.spin_epair_rc.valueChanged.connect(self.update_epair_plots)
        self.spin_epair_npow.valueChanged.connect(self.update_epair_plots)
        self.combo_epair_basis.currentIndexChanged.connect(self._on_epair_basis_changed)
        self.spin_epair_rc.valueChanged.connect(self._on_epair_basis_changed)
        self.spin_epair_npow.valueChanged.connect(self._on_epair_basis_changed)

        # ── Type params (populated after session loads)
        layout.addRow(QLabel("<b>Type Parameters</b>"))
        self.dof_container = QWidget()
        self.dof_layout = QFormLayout(self.dof_container)
        self.dof_layout.setContentsMargins(0, 0, 0, 0)
        self.dof_layout.setSpacing(1)
        layout.addRow(self.dof_container)
        self.type_param_spins = {}  # ityp -> [4 QDoubleSpinBox]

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
            self._init_dof_spins()
            self._sync_epair_basis()
            self.update_epair_plots()
            self._layout_cache = None  # invalidate cache on new system
            self._apos_persist = None
            self.ref_e_min = self.ref_e_max = None
            self.ref_r_min = self.ref_r_max = None
            self.do_evaluate_and_plot()
            self.setWindowTitle(f"FitHBonds — {match['label']}")
            return
        try:
            self.session = FitReqSession(xyz_path, self.dof_file)
            self._init_dof_spins()
            self._sync_epair_basis()
            self.update_epair_plots()
            self._layout_cache = None  # invalidate cache on new system
            self._apos_persist = None
            self.ref_e_min = self.ref_e_max = None
            self.ref_r_min = self.ref_r_max = None
            self.do_evaluate_and_plot()
            self.setWindowTitle(f"FitHBonds — {match['label']}")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))

    def _init_dof_spins(self):
        # Clear old spins
        for spins in self.type_param_spins.values():
            for s in spins: s.deleteLater()
        self.type_param_spins = {}
        # Remove old rows
        while self.dof_layout.rowCount() > 0:
            self.dof_layout.removeRow(0)
        # Create spin boxes for each present type's R,E,Q,H
        comp_names = ['R', 'E', 'Q', 'H']
        for tinfo in self.session.get_present_types():
            ityp = tinfo['ityp']; name = tinfo['name']; reqh = tinfo['REQH']
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(1)
            spins = []
            for c in range(4):
                lbl = QLabel(comp_names[c])
                lbl.setFixedWidth(10)
                row.addWidget(lbl)
                s = QDoubleSpinBox()
                s.setRange(-10.0, 10.0); s.setDecimals(4); s.setSingleStep(0.01)
                s.setValue(reqh[c])
                s.valueChanged.connect(self.trigger_update)
                s.valueChanged.connect(self.update_epair_plots)
                row.addWidget(s, 1)  # stretch=1 so spin boxes share space evenly
                spins.append(s)
            self.type_param_spins[ityp] = spins
            label = f"{name} (n={tinfo['count']}):"
            self.dof_layout.addRow(label, row)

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

        # Epair basis + linear combination plots
        epair_row = QHBoxLayout()
        self.plot_epair_basis = pg.PlotWidget(title="Epair Basis Functions")
        self.plot_epair_basis.setLabel('bottom', 'r [Å]'); self.plot_epair_basis.setLabel('left', 'φ(r)')
        self.plot_epair_basis.showGrid(x=True, y=True, alpha=0.3)
        self.plot_epair_basis.addLegend(offset=(-10, 10))
        epair_row.addWidget(self.plot_epair_basis)

        self.plot_epair_combo = pg.PlotWidget(title="Epair Linear Combination (per type)")
        self.plot_epair_combo.setLabel('bottom', 'r [Å]'); self.plot_epair_combo.setLabel('left', 'V(r)')
        self.plot_epair_combo.showGrid(x=True, y=True, alpha=0.3)
        self.plot_epair_combo.addLegend(offset=(-10, 10))
        epair_row.addWidget(self.plot_epair_combo)

        epair_container = QWidget()
        epair_container.setLayout(epair_row)
        layout.addWidget(epair_container, stretch=1)

        return container

    def _set_plot_labels_polar(self, plot):
        plot.setLabel('bottom', 'Angle [deg]'); plot.setLabel('left', 'Distance [Å]')

    def _set_plot_labels_cart(self, plot, direction='y'):
        plot.setLabel('bottom', 'x [Å]'); plot.setLabel('left', f'{direction} [Å]')
        # x: [0,6] (approach axis), y/z: [-4,4] (perpendicular)

    def _toggle_smooth(self):
        self.gfx.setRenderHint(self._painter_smooth, self.chk_smooth.isChecked())

    def _update_atom_overlay(self, bCart):
        """Show/hide atom dots and labels on cartesian plots.
        Uses C++ getSampleLayout for static layout and apos_persist buffer for
        positions after energy evaluation. No disk I/O."""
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
                if self._layout_cache is None:
                    self._layout_cache = self.session.get_sample_layout(0)
                    self._layout_cache['type_names'] = self.session.get_atom_type_names()
                layout = self._layout_cache
                # Positions from C++ persistent buffer (filled by getEs during evaluate)
                if self._apos_persist is None:
                    self._apos_persist = self.session.get_apos_persist()
                pos = self._apos_persist[0, :layout['natoms'], :]  # [natoms, 3]
                host = layout['host']
                atype = layout['atype']
                n0 = layout['n0']
                # First fragment: core atoms 0..n0-1 plus epairs with host<n0
                idx = np.arange(layout['natoms'])
                mask = (idx < n0) | ((host >= 0) & (host < n0))
                pos = pos[mask]
                host = host[mask]
                atype = atype[mask]
                type_names = layout['type_names']
                is_epair = host >= 0
                # Map to 2D based on scan direction.
                # filename "-y" means scan in x-z plane, "-z" means scan in x-y plane.
                if direction == 'y':
                    xs = pos[:, 0]
                    ys = pos[:, 2]
                else:  # 'z'
                    xs = pos[:, 0]
                    ys = pos[:, 1]
                # Brushes: light blue for epairs, yellow for core atoms
                brushes = [pg.mkBrush(100, 200, 255, 200) if e else pg.mkBrush(255, 255, 100, 220) for e in is_epair]
                sc.setData(x=xs, y=ys, brush=brushes, size=5, pen=None, symbol='o')
                # Text labels: first letter of type name + core index, or E + epair index
                core_idx = 0; epair_idx = 0
                for ia, (a, e) in enumerate(zip(atype, is_epair)):
                    if e:
                        label = f"E{epair_idx}"; epair_idx += 1
                    else:
                        name = type_names[a] if 0 <= a < len(type_names) else "A"
                        label = f"{name[0]}{core_idx}"; core_idx += 1
                    txt = pg.TextItem(label, color='w', anchor=(0.5, 0.5))
                    txt.setPos(xs[ia], ys[ia])
                    plot.addItem(txt)
                    self.atom_labels[key].append(txt)
            except Exception as e:
                print(f"_update_atom_overlay: {e}")
                sc.setData([], [])
                continue

    def trigger_update(self):
        self.update_timer.start(150)  # 150ms debounce

    def do_evaluate_and_plot(self):
        if self.session is None: return
        type_params = {}
        for ityp, spins in self.type_param_spins.items():
            type_params[ityp] = [s.value() for s in spins]
        kM = self.spin_kMorse.value(); Lep = self.spin_Lepairs.value()
        Gm = self.session.evaluate(type_params, kM, Lep)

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

    def _eval_epair_basis(self, r, idx, rc, npow, w=0.3):
        """Evaluate basis functions at r for the given dropdown index.
        Returns array (len(r), npow) for linear, (len(r), 1) for nonlinear.
        Powers start from 2 for C1 continuity at Rc."""
        r = np.atleast_1d(r).astype(float)
        # Map dropdown index to epairBasisType: 0-2 → 1-3 (linear), 3-5 → -1 to -3 (nonlinear)
        ibasis = idx + 1 if idx < 3 else idx - 4
        if ibasis > 0:
            # Linear polynomial basis
            phi = np.zeros((len(r), npow))
            for p in range(npow):
                pw = p + 2  # power 2..npow+1
                if ibasis == 1:   phi[:, p] = epair_poly_exp(r, rc, pw)
                elif ibasis == 2: phi[:, p] = epair_poly_gauss(r, rc, pw)
                elif ibasis == 3: phi[:, p] = epair_smoothstep_pow(r, rc, pw)
            return phi
        else:
            # Nonlinear basis: single function, width w
            phi = np.zeros((len(r), 1))
            if ibasis == -1:   phi[:, 0] = np.exp(-(r/w)**2)       # gaussian
            elif ibasis == -2: phi[:, 0] = np.exp(-r/w)            # exponential
            elif ibasis == -3:                                     # fcLorentz
                u = np.clip(r/rc, 0, 1)
                fc = np.where(u < 1.0, (1.0 - u*u)**2, 0.0)
                phi[:, 0] = fc / (w*w + r**2)
            return phi

    def update_epair_plots(self):
        """Update basis function and linear combination plots from current GUI state."""
        if self.session is None: return
        idx = self.combo_epair_basis.currentIndex()
        rc = self.spin_epair_rc.value()
        npow = self.spin_epair_npow.value()
        r = np.linspace(0.01, rc * 1.2, 200)
        ibasis = idx + 1 if idx < 3 else idx - 4  # epairBasisType
        is_linear = ibasis > 0

        # ── Basis functions plot
        self.plot_epair_basis.clear()
        colors = ['b', 'r', 'g', 'm']
        w_default = 0.5  # default width for nonlinear basis plot
        phi = self._eval_epair_basis(r, idx, rc, npow, w=w_default)
        n_func = phi.shape[1]
        for p in range(n_func):
            label = f'p={p+2}' if is_linear else f'φ(r), w={w_default}'
            self.plot_epair_basis.plot(r, phi[:, p], pen=pg.mkPen(colors[p % 4], width=1.5),
                name=label)
        self.plot_epair_basis.setLabel('bottom', 'r [Å]')
        self.plot_epair_basis.setLabel('left', 'φ(r)')

        # ── Linear combination plot (per epair type, using DOF spin values as coefs)
        self.plot_epair_combo.clear()
        if not self.type_param_spins: return
        tr = self.session.fit.typeREQs
        for ityp, spins in self.type_param_spins.items():
            name = self.session.fit.getAtomTypeName(ityp)
            tinfo = None
            for t in self.session.get_present_types():
                if t['ityp'] == ityp: tinfo = t; break
            if tinfo is None: continue
            if 'E' not in name and 'epair' not in name.lower(): continue
            if is_linear:
                coefs = np.array([s.value() for s in spins[:npow]])  # REQH = linear coefficients
                phi = self._eval_epair_basis(r, idx, rc, npow)
                combo = phi @ coefs
            else:
                w = float(tr[ityp][0])    # R = width
                H = float(tr[ityp][3])    # H = amplitude
                phi = self._eval_epair_basis(r, idx, rc, npow, w=w)
                combo = H * phi[:, 0]
            self.plot_epair_combo.plot(r, combo, pen=pg.mkPen(colors[ityp % 4], width=1.5),
                name=f'{name}')

    def _sync_epair_basis(self):
        """Push current GUI epair basis settings to C++ so energy evaluation uses them."""
        if self.session is None: return
        idx = self.combo_epair_basis.currentIndex()
        # Map dropdown index to epairBasisType: 0-2 → 1-3 (linear), 3-5 → -1 to -3 (nonlinear)
        epairBasisType = idx + 1 if idx < 3 else idx - 4  # 0→1, 1→2, 2→3, 3→-1, 4→-2, 5→-3
        rc = self.spin_epair_rc.value()
        npow = self.spin_epair_npow.value()
        fit.setEpairBasis(epairBasisType, npow)
        fit.setLinearEpairCutoff(rc)

    def _on_epair_basis_changed(self):
        """Called when basis type/Rc/npow widgets change: sync to C++ and re-evaluate energy."""
        self._sync_epair_basis()
        self.trigger_update()

    def run_fit_epairs(self):
        """Run linear epair fit: set basis params, build normal equations, solve, update DOFs and plots."""
        if self.session is None:
            QMessageBox.warning(self, "No System", "Load a system first.")
            return
        idx = self.combo_epair_basis.currentIndex()
        ibasis = idx + 1 if idx < 3 else idx - 4  # epairBasisType
        if ibasis <= 0:
            QMessageBox.warning(self, "Nonlinear Basis", "Linear fitting only works with polynomial basis (polyExp, polyGauss, smoothstep). Select a linear basis.")
            return
        rc = self.spin_epair_rc.value()
        npow = self.spin_epair_npow.value()
        prior = self.spin_epair_prior.value()

        # Apply basis settings to C++
        self._sync_epair_basis()

        # Build normal equations
        ATWA, ATWb, sumWB2 = fit.buildNormalEqs_Epair()
        npar = ATWb.size
        if npar == 0:
            QMessageBox.warning(self, "No Pairs", "No epair-atom pairs found in samples.")
            return
        print(f"Linear epair fit: basis={ibasis} npow={npow} rc={rc} npar={npar} sumWB2={sumWB2:.6e}")

        # Solve with diagonal prior
        sol = linear_solve(ATWA, ATWb, prior=prior)
        x = sol['x']
        rss_info = rss_from_normal_eqs(x, ATWA, ATWb, sumWB2, npar)
        print(f"  solved: RSS={rss_info['rss']:.6e} R²={1.0 - rss_info['rss']/sumWB2:.6f}")

        # Map solution back to DOF spin boxes
        # buildPairFits creates columns per (epairType, atomType) pair, each with npow slots
        # We extract per-epair-type coefficients by averaging across atom types
        self._apply_epair_solution(x, npow)

        # Update plots
        self.update_epair_plots()
        self.trigger_update()  # re-evaluate energy surfaces

        print(f"  epair coefficients applied to DOF spin boxes")

    def _apply_epair_solution(self, x, npow):
        """Map linear fit solution vector back to DOF spin boxes (R,E,Q,H = coefs for powers 1..npow).
        Uses getPairFitsMapping to know which columns belong to which (epairType, atomType) pair.
        Coefficients are averaged across atom types for each epair type."""
        if self.session is None: return
        mapping = fit.getPairFitsMapping()
        if not mapping: return
        # Group column ranges by epair type
        te_cols = {}
        for te, ta, col in mapping:
            if te not in te_cols: te_cols[te] = []
            te_cols[te].append((col, col + npow))
        # Average coefficients per epair type and apply to DOF spin boxes
        for te, col_ranges in te_cols.items():
            coefs = np.zeros(npow)
            for (s, e) in col_ranges:
                coefs += x[s:e]
            coefs /= len(col_ranges)
            if te in self.type_param_spins:
                spins = self.type_param_spins[te]
                for p in range(min(npow, 4)):
                    spins[p].blockSignals(True)
                    spins[p].setValue(float(coefs[p]))
                    spins[p].blockSignals(False)
                name = self.session.fit.getAtomTypeName(te)
                print(f"  {name} (type {te}): coefs={coefs}")

    def save_dofs(self):
        if self.session is None: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Type Params", "typeParams_saved.dat", "Data Files (*.dat)")
        if fname:
            with open(fname, 'w') as f:
                f.write("# ityp name R E Q H\n")
                for ityp, spins in self.type_param_spins.items():
                    name = self.session.fit.getAtomTypeName(ityp)
                    vals = [s.value() for s in spins]
                    f.write(f"{ityp} {name} {vals[0]} {vals[1]} {vals[2]} {vals[3]}\n")
            QMessageBox.information(self, "Saved", f"Saved to {fname}")

    def load_dofs(self):
        if self.session is None: return
        fname, _ = QFileDialog.getOpenFileName(self, "Load Type Params", "", "Data Files (*.dat)")
        if fname:
            with open(fname) as f:
                for line in f:
                    if line.startswith('#') or not line.strip(): continue
                    parts = line.split()
                    ityp = int(parts[0])
                    if ityp in self.type_param_spins:
                        for c in range(4):
                            self.type_param_spins[ityp][c].blockSignals(True)
                            self.type_param_spins[ityp][c].setValue(float(parts[2+c]))
                            self.type_param_spins[ityp][c].blockSignals(False)
            self.trigger_update()

    def run_relax(self):
        if self.session is None: return
        print("Starting relaxation..."); sys.stdout.flush()
        # TODO: Relaxation currently uses DOF-based optimization; needs adaptation for type-based params
        QMessageBox.information(self, "TODO", "Relaxation not yet adapted for type-based parameters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Interactive H-bond fitting with pyqtgraph')
    parser.add_argument('--data-dir', type=str, default='/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/confs/wb97m-split/', help='Directory with XYZ scan files')
    parser.add_argument('--dof-file', type=str, default='dofSelection_H2O_MorseSR.dat', help='DOF selection file')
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
