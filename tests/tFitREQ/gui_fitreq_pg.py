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
import sys, os, argparse, tempfile
import numpy as np

os.environ['PYQTGRAPH_QT_LIB'] = 'PyQt5'

import pyqtgraph as pg
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QFormLayout, QScrollArea, QDoubleSpinBox, QSpinBox, QCheckBox,
                             QPushButton, QLabel, QComboBox, QFileDialog, QMessageBox, QShortcut,
                             QLineEdit, QTabWidget)
from PyQt5.QtCore import Qt, QTimer, QUrl
from PyQt5.QtGui import QKeySequence, QDesktopServices

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyBall import FitREQ as fit

from fitreq_backend import (
    parse_xyz_to_grid, shift_grid, polar_to_cartesian, extract_min_curves,
    parse_dof_file, write_dof_file,
    scan_data_dir, get_unique_donors, get_unique_acceptors,
    FitReqSession, ev2kcal, compute_fit_weights, parse_relax_selection,
)
from basis_functions import (smoothstep_down, R4blob_pow, lorentzian,
    epair_poly_exp, epair_poly_gauss, epair_smoothstep_pow, epair_fc_lorentz, R4blob)
from linear_fit import linear_solve, rss_from_normal_eqs

# ─── Main GUI ───

class FitReqGUI(QMainWindow):
    def __init__(self, data_dir, dof_file, relax_dof_file=None, session=None):
        super().__init__()
        self.data_dir = data_dir
        self.dof_file = dof_file
        default_relax_dof_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dofSelection_H2O_MorseSR_relax.dat')
        self.relax_dof_file = os.path.abspath(relax_dof_file or default_relax_dof_file)
        self.pairs = scan_data_dir(data_dir)
        self.session = session
        self.setWindowTitle("FitHBonds Interactive Fitting (pyqtgraph)")
        self.resize(1800, 850)

        self.ref_e_min, self.ref_e_max = None, None
        self.ref_r_min, self.ref_r_max = None, None
        self._layout_cache = None  # cache for get_sample_layout result
        self._apos_persist = None  # cache for get_apos_persist buffer view
        # Build colormaps from matplotlib
        import matplotlib.pyplot as _plt
        _pos = np.linspace(0, 1, 256)
        # Diverging (signed data: Difference, Ref, Model)
        _cmap_mpl = _plt.get_cmap('seismic')
        _colors = _cmap_mpl(_pos)
        self.cmap = pg.ColorMap(pos=_pos, color=(_colors[:, :3] * 255).astype(np.uint8))
        # Sequential (positive-only data: Weights, |Error|, |w·Error|)
        _cmap_seq = _plt.get_cmap('magma')
        _colors_seq = _cmap_seq(_pos)
        self.cmap_seq = pg.ColorMap(pos=_pos, color=(_colors_seq[:, :3] * 255).astype(np.uint8))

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
        self.spin_Lepairs = QDoubleSpinBox(); self.spin_Lepairs.setRange(0, 5); self.spin_Lepairs.setSingleStep(0.05); self.spin_Lepairs.setValue(1.5)
        layout.addRow("kMorse:", self.spin_kMorse)
        layout.addRow("Lepairs:", self.spin_Lepairs)

        # ── View mode
        self.combo_view = QComboBox()
        self.combo_view.addItems(["Polar [angle,distance]", "Cartesian [x,y]"])
        self.combo_view.setCurrentIndex(1)  # default to Cartesian
        self.combo_view.currentIndexChanged.connect(self.trigger_update)
        layout.addRow("View:", self.combo_view)

        # ── Diff panel content selector
        self.combo_diff_view = QComboBox()
        self.combo_diff_view.addItems(["Difference", "Weights", "Weighted Error", "Unweighted Error"])
        self.combo_diff_view.setCurrentIndex(0)
        self.combo_diff_view.currentIndexChanged.connect(self.trigger_update)
        layout.addRow("3rd panel:", self.combo_diff_view)
        self.lbl_weighted_error = QLabel("Σ weighted |error|: —")
        layout.addRow(self.lbl_weighted_error)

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

        # ── Relaxation params (weights are shared with linear fit via kT/Clamp controls above)
        layout.addRow(QLabel("<b>Relaxation</b>"))
        self.edit_relax_dofs = QLineEdit("E_h{R,E},E{R,E},O_3{H},H_O{H}")
        self.edit_relax_dofs.setToolTip("Relax only these parameters. Syntax: Type{R,E,Q,H},Type{R,H}.")
        layout.addRow("Relax DOFs:", self.edit_relax_dofs)
        btn_edit_relax_dofs = QPushButton("Edit relaxation DOF file")
        btn_edit_relax_dofs.clicked.connect(self.edit_relax_dof_file)
        layout.addRow(btn_edit_relax_dofs)
        self.spin_nstep = QSpinBox(); self.spin_nstep.setRange(1, 10000); self.spin_nstep.setValue(100)
        layout.addRow("n_steps:", self.spin_nstep)

        btn_relax = QPushButton("Relax (Hotkey: R)")
        btn_relax.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        btn_relax.clicked.connect(self.run_relax)
        layout.addRow(btn_relax)

        # ── Linear Epair Fitting
        layout.addRow(QLabel("<b>Linear Epair Fitting</b>"))

        # ── Weight parameters
        layout.addRow(QLabel("<i>Sample Weights</i>"))
        self.spin_w_kT = QDoubleSpinBox(); self.spin_w_kT.setRange(0.01, 250.0); self.spin_w_kT.setSingleStep(0.5); self.spin_w_kT.setValue(5.0)
        layout.addRow("kT [kcal/mol]:", self.spin_w_kT)
        self.spin_w_clamp_start = QDoubleSpinBox(); self.spin_w_clamp_start.setRange(0.0, 500.0); self.spin_w_clamp_start.setSingleStep(0.5); self.spin_w_clamp_start.setValue(3.0)
        layout.addRow("Clamp start [kcal/mol]:", self.spin_w_clamp_start)
        self.spin_w_clamp_max = QDoubleSpinBox(); self.spin_w_clamp_max.setRange(0.0, 500.0); self.spin_w_clamp_max.setSingleStep(0.5); self.spin_w_clamp_max.setValue(5.0)
        layout.addRow("Clamp max [kcal/mol]:", self.spin_w_clamp_max)
        self.spin_w_kT.valueChanged.connect(self.trigger_update)
        self.spin_w_clamp_start.valueChanged.connect(self.trigger_update)
        self.spin_w_clamp_max.valueChanged.connect(self.trigger_update)
        self.chk_use_weights = QCheckBox("Use Boltzmann weights"); self.chk_use_weights.setChecked(True)
        self.chk_use_weights.stateChanged.connect(self.trigger_update)
        layout.addRow(self.chk_use_weights)
        # C++ model-energy filter (clamps over-repulsive samples in the backend)
        self.spin_emodel_cut = QDoubleSpinBox(); self.spin_emodel_cut.setRange(0.1, 1200.0); self.spin_emodel_cut.setSingleStep(5.0); self.spin_emodel_cut.setValue(115.0)
        layout.addRow("EmodelCut [kcal/mol]:", self.spin_emodel_cut)
        self.spin_emodel_cut_start = QDoubleSpinBox(); self.spin_emodel_cut_start.setRange(0.0, 1200.0); self.spin_emodel_cut_start.setSingleStep(5.0); self.spin_emodel_cut_start.setValue(46.0)
        layout.addRow("EmodelCutStart [kcal/mol]:", self.spin_emodel_cut_start)
        self.combo_epair_basis = QComboBox()
        self.combo_epair_basis.addItems(["polyExp (linear)", "polyGauss (linear)", "smoothstep (linear)", "gauss (nonlinear)", "exp (nonlinear)", "fcLorentz (nonlinear)"])
        self.combo_epair_basis.setCurrentIndex(1)  # polyGauss default
        layout.addRow("Basis:", self.combo_epair_basis)

        self.spin_epair_rc = QDoubleSpinBox(); self.spin_epair_rc.setRange(0.5, 20.0); self.spin_epair_rc.setSingleStep(0.1); self.spin_epair_rc.setValue(4.0)
        layout.addRow("Rc [Å]:", self.spin_epair_rc)

        self.spin_epair_npow = QSpinBox(); self.spin_epair_npow.setRange(1, 4); self.spin_epair_npow.setValue(2)
        layout.addRow("n_pow:", self.spin_epair_npow)

        self.chk_epair_pow_doubling = QCheckBox("Doubling powers (2,4,8,16...)")
        self.chk_epair_pow_doubling.setChecked(True)
        layout.addRow(self.chk_epair_pow_doubling)

        self.spin_epair_prior = QDoubleSpinBox(); self.spin_epair_prior.setRange(0, 100); self.spin_epair_prior.setSingleStep(0.001); self.spin_epair_prior.setDecimals(4); self.spin_epair_prior.setValue(0.01)
        layout.addRow("L2 prior:", self.spin_epair_prior)

        self.spin_epair_maxcoef = QDoubleSpinBox(); self.spin_epair_maxcoef.setRange(0, 100); self.spin_epair_maxcoef.setSingleStep(0.1); self.spin_epair_maxcoef.setDecimals(3); self.spin_epair_maxcoef.setValue(10.0)
        layout.addRow("Max |coef|:", self.spin_epair_maxcoef)

        # ── Type selection for fitting
        layout.addRow(QLabel("<i>Fit type selection</i>"))
        self.combo_fit_preset = QComboBox()
        self.combo_fit_preset.addItems(["All epairs", "E only", "E_h only", "Atoms H", "All (epairs+H)", "Custom"])
        self.combo_fit_preset.setCurrentIndex(1)  # E only default
        self.combo_fit_preset.currentIndexChanged.connect(self._on_fit_preset_changed)
        layout.addRow("Preset:", self.combo_fit_preset)
        self.edit_fit_types = QLineEdit()
        self.edit_fit_types.setText("E")
        self.edit_fit_types.setToolTip("Comma-separated type names to fit.\nEpair types (E, E_h) → epair correction coefficients.\nAtom types (O_3, H_O) → atom H (softness) parameter.\n'all' = fit all epair types (use 'All (epairs+H)' preset for both).")
        layout.addRow("Fit types:", self.edit_fit_types)

        btn_fit_epairs = QPushButton("Fit Epairs (Linear)")
        btn_fit_epairs.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold;")
        btn_fit_epairs.clicked.connect(self.run_fit_epairs)
        layout.addRow(btn_fit_epairs)

        self.combo_epair_basis.currentIndexChanged.connect(self.update_epair_plots)
        self.spin_epair_rc.valueChanged.connect(self.update_epair_plots)
        self.spin_epair_npow.valueChanged.connect(self.update_epair_plots)
        self.chk_epair_pow_doubling.stateChanged.connect(self.update_epair_plots)
        self.combo_epair_basis.currentIndexChanged.connect(self._on_epair_basis_changed)
        self.spin_epair_rc.valueChanged.connect(self._on_epair_basis_changed)
        self.spin_epair_npow.valueChanged.connect(self._on_epair_basis_changed)
        self.chk_epair_pow_doubling.stateChanged.connect(self._on_epair_basis_changed)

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
        active_components = {}
        for dof in self.session.dof_data:
            active_components.setdefault(dof['typename'], set()).add(comp_names[dof['comp']])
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
                status = "active relaxation DOF" if comp_names[c] in active_components.get(name, set()) else "fixed during relaxation; active in energy evaluation"
                s.setToolTip(f"{name}.{comp_names[c]}: {status}")
                s.valueChanged.connect(self.trigger_update)
                s.valueChanged.connect(self.update_epair_plots)
                row.addWidget(s, 1)  # stretch=1 so spin boxes share space evenly
                spins.append(s)
            self.type_param_spins[ityp] = spins
            active = ",".join(comp for comp in comp_names if comp in active_components.get(name, set()))
            label = f"{name} (n={tinfo['count']}; DOF: {active or 'none'}):"
            self.dof_layout.addRow(label, row)

    def _create_plots(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        # ── Tab 1: Energy Surfaces (2D imshow + simple 1D min-line plots)
        tab1 = QWidget()
        tab1_layout = QVBoxLayout(tab1)

        # Top: 3 imshow panels side-by-side (Ref, Model, Diff) with colorbars
        self.gfx = pg.GraphicsLayoutWidget()
        tab1_layout.addWidget(self.gfx, stretch=3)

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
        # Scan line indicators (dotted lines for r(Emin), ang(Emin), global min marker)
        self.scan_lines = {}  # key -> list of items
        for key in ('ref', 'model', 'diff'):
            self.scan_lines[key] = []

        # Bottom: 2 line plots (r_min vs angle, E_min vs angle)
        line_row = QHBoxLayout()
        self.plot_rmin = pg.PlotWidget(title="r_min(angle)")
        self.plot_rmin.setLabel('bottom', 'Angle [deg]'); self.plot_rmin.setLabel('left', 'Distance [Å]')
        self.plot_rmin.showGrid(x=True, y=True, alpha=0.3)
        self.plot_rmin.addLegend(offset=(-10, 10))
        line_row.addWidget(self.plot_rmin)

        self.plot_emin = pg.PlotWidget(title="E_min(angle)")
        self.plot_emin.setLabel('bottom', 'Angle [deg]'); self.plot_emin.setLabel('left', 'Energy')
        self.plot_emin.showGrid(x=True, y=True, alpha=0.3)
        self.plot_emin.addLegend(offset=(-10, 10))
        line_row.addWidget(self.plot_emin)

        line_container = QWidget()
        line_container.setLayout(line_row)
        tab1_layout.addWidget(line_container, stretch=1)

        self.tabs.addTab(tab1, "Energy Surfaces")

        # ── Tab 2: Profiles & Basis (stacked 1D + epair basis plots)
        tab2 = QWidget()
        tab2_layout = QVBoxLayout(tab2)

        # Stacked 1D profiles (full width each)
        stacked_row = QHBoxLayout()
        self.plot_rmin_stacked = pg.PlotWidget(title="E(angle) at rmin — stacked")
        self.plot_rmin_stacked.setLabel('bottom', 'Angle [deg]'); self.plot_rmin_stacked.setLabel('left', 'E (stacked)')
        self.plot_rmin_stacked.showGrid(x=True, y=True, alpha=0.3)
        self.plot_rmin_stacked.addLegend(offset=(-10, 10))
        stacked_row.addWidget(self.plot_rmin_stacked)

        self.plot_emin_stacked = pg.PlotWidget(title="E(distance) at Emin angle — stacked")
        self.plot_emin_stacked.setLabel('bottom', 'Distance [Å]'); self.plot_emin_stacked.setLabel('left', 'E (stacked)')
        self.plot_emin_stacked.showGrid(x=True, y=True, alpha=0.3)
        self.plot_emin_stacked.addLegend(offset=(-10, 10))
        stacked_row.addWidget(self.plot_emin_stacked)

        stacked_container = QWidget()
        stacked_container.setLayout(stacked_row)
        tab2_layout.addWidget(stacked_container, stretch=2)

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
        tab2_layout.addWidget(epair_container, stretch=1)

        self.tabs.addTab(tab2, "Profiles & Basis")

        return container

    def _set_plot_labels_polar(self, plot):
        # G[angle, distance] with axisOrder='row-major': axis 0 (angle) → y, axis 1 (distance) → x
        # x = distance pixel index [0,nr], y = angle in degrees — not commensurate, no equal aspect
        plot.setLabel('bottom', 'Distance [pix]'); plot.setLabel('left', 'Angle [deg]')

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

    def _update_scan_lines(self, bCart, GRS_shifted, x_ax=None, y_ax=None):
        """Draw scan indicators on 2D plots.
        Polar: x=angle, y=distance. Horizontal line = r(Emin(ang)), vertical line = ang(Emin), × = global min.
        Cartesian: radial line at ang(Emin), parametric curve r(Emin(ang)), × = global min."""
        angles = self.session.angles; distances = self.session.distances
        rR, eR = extract_min_curves(angles, distances, GRS_shifted)
        if not np.any(np.isfinite(eR)): return
        iang_emin = int(np.nanargmin(eR))
        ang_emin = angles[iang_emin]
        # Global min in the full 2D grid
        G_finite = np.where(np.isfinite(GRS_shifted), GRS_shifted, np.inf)
        ia_global, ir_global = np.unravel_index(np.argmin(G_finite), G_finite.shape)
        ang_global = angles[ia_global]; r_global = distances[ir_global]

        for key in ('ref', 'model', 'diff'):
            plot = {'ref': self.plot_ref, 'model': self.plot_model, 'diff': self.plot_diff}[key]
            for item in self.scan_lines[key]:
                plot.removeItem(item)
            self.scan_lines[key] = []

            if bCart and x_ax is not None and y_ax is not None:
                # Cartesian: ang_emin is a radial line from origin
                ang_rad = np.deg2rad(ang_emin)
                r_max = distances[np.isfinite(distances)].max()
                x_end = r_max * np.cos(ang_rad); y_end = r_max * np.sin(ang_rad)
                radial = pg.PlotCurveItem(x=[0, x_end], y=[0, y_end], pen=pg.mkPen('w', width=1, style=Qt.DotLine))
                plot.addItem(radial); self.scan_lines[key].append(radial)
                # r(Emin(ang)) is a parametric curve: for each angle, (rR[i]*cos(a), rR[i]*sin(a))
                a_rad = np.deg2rad(angles)
                xs = rR * np.cos(a_rad); ys = rR * np.sin(a_rad)
                valid = np.isfinite(rR)
                curve = pg.PlotCurveItem(x=xs[valid], y=ys[valid], pen=pg.mkPen('w', width=1, style=Qt.DotLine))
                plot.addItem(curve); self.scan_lines[key].append(curve)
                # Global min marker
                ag_rad = np.deg2rad(ang_global)
                sc = pg.ScatterPlotItem(size=12, pen=pg.mkPen('w', width=2), brush=pg.mkBrush(None), symbol='x')
                sc.setData(x=[r_global * np.cos(ag_rad)], y=[r_global * np.sin(ag_rad)])
                plot.addItem(sc); self.scan_lines[key].append(sc)
            else:
                # Polar: x=distance pixel idx, y=angle in degrees
                # ang(Emin) = horizontal line at y=ang_emin
                hl = pg.InfiniteLine(pos=ang_emin, angle=0, pen=pg.mkPen('w', width=1, style=Qt.DotLine))
                plot.addItem(hl); self.scan_lines[key].append(hl)
                # r(Emin(ang)) = curve: x=column index of min energy, y=angle
                has_finite = np.any(np.isfinite(GRS_shifted), axis=1)
                ir_min = np.full(GRS_shifted.shape[0], -1, dtype=int)
                ir_min[has_finite] = np.nanargmin(np.where(np.isfinite(GRS_shifted), GRS_shifted, np.inf), axis=1)[has_finite]
                valid = ir_min >= 0
                curve = pg.PlotCurveItem(x=ir_min[valid].astype(float), y=angles[valid],
                    pen=pg.mkPen('w', width=1, style=Qt.DotLine))
                plot.addItem(curve); self.scan_lines[key].append(curve)
                # Global min marker
                sc = pg.ScatterPlotItem(size=12, pen=pg.mkPen('w', width=2), brush=pg.mkBrush(None), symbol='x')
                sc.setData(x=[ir_global], y=[ang_global])
                plot.addItem(sc); self.scan_lines[key].append(sc)

    def trigger_update(self):
        self.update_timer.start(150)  # 150ms debounce

    def _weighted_error_grid(self, D_raw):
        if self.chk_use_weights.isChecked():
            kcal2eV = 1.0 / ev2kcal
            kT = self.spin_w_kT.value() * kcal2eV
            E_clamp_start = self.spin_w_clamp_start.value() * kcal2eV
            E_clamp_max = self.spin_w_clamp_max.value() * kcal2eV
        else:
            kT = 1.0; E_clamp_start = 1e6; E_clamp_max = 1e7
        E_shifted = self.session.get_shifted_energies()
        w = compute_fit_weights(E_shifted, kT=kT, E_clamp_start=E_clamp_start, E_clamp_max=E_clamp_max)
        w = w / w.max()
        W_grid = self.session.get_weight_grid(w)
        weighted = np.abs(D_raw) * W_grid
        return weighted, float(np.nansum(weighted)), W_grid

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

        # ── Compute 3rd panel content based on combo_diff_view selection
        diff_mode = self.combo_diff_view.currentText()
        D_plot = None
        diff_vmin, diff_vmax = vmin, vmax
        diff_title = f"Difference ({unit})"
        b_diff_sequential = False  # use magma for positive-only, seismic for signed
        if GMS_plot is not None:
            D_raw = GMS_plot - GRS_plot  # unweighted error (kcal/mol)
            weighted_error_grid, total_w_err, W_grid_error = self._weighted_error_grid(D_raw)
            self.lbl_weighted_error.setText(f"Σ weighted |error|: {total_w_err:.4f} {unit}")
            if diff_mode == "Difference":
                D_plot = D_raw
                diff_title = f"Difference ({unit})"
            elif diff_mode == "Unweighted Error":
                D_plot = np.abs(D_raw)
                total_err = float(np.nansum(np.abs(D_raw)))
                diff_title = f"|Error| ({unit})  Σ={total_err:.2f}"
                print(f"  [plot] Unweighted Error: Σ|error|={total_err:.4f} {unit}")
                diff_vmin = 0; diff_vmax = float(np.nanmax(np.abs(D_raw))) if np.any(np.isfinite(D_raw)) else 1.0
                b_diff_sequential = True
            elif diff_mode == "Weights":
                D_plot = W_grid_error
                diff_title = "Weights"
                diff_vmin = 0.0; diff_vmax = 1.0
                b_diff_sequential = True
            elif diff_mode == "Weighted Error":
                D_plot = weighted_error_grid
                diff_title = f"|w·Error| ({unit})  Σ={total_w_err:.2f}"
                print(f"  [plot] Weighted Error: Σ|w·error|={total_w_err:.4f} {unit}  (kT={self.spin_w_kT.value():.1f} clamp=[{self.spin_w_clamp_start.value():.1f},{self.spin_w_clamp_max.value():.1f}])")
                diff_vmin = 0; diff_vmax = float(np.nanmax(weighted_error_grid)) if np.any(np.isfinite(weighted_error_grid)) else 1.0
                b_diff_sequential = True
            if diff_mode != "Weighted Error":
                diff_title = f"{diff_title}  Σw|error|={total_w_err:.2f}"
        # Swap colormap: magma for positive-only, seismic for signed
        _cmap_use = self.cmap_seq if b_diff_sequential else self.cmap
        self.img_diff.setColorMap(_cmap_use)
        self.cbar_diff.setColorMap(_cmap_use)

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
                if D_plot is not None:
                    D_cart, _, _ = polar_to_cartesian(D_plot, self.session.angles, self.session.distances)
                    self.img_diff.setImage(D_cart, levels=[diff_vmin, diff_vmax], axisOrder='row-major')
                    self.cbar_diff.setLevels(values=(diff_vmin, diff_vmax))
                    self.plot_diff.setTitle(diff_title)
            for p, img in [(self.plot_ref, self.img_ref), (self.plot_model, self.img_model), (self.plot_diff, self.img_diff)]:
                self._set_plot_labels_cart(p, direction=self.combo_direction.currentText())
                img.setRect(x_ax[0], y_ax[0], x_ax[-1] - x_ax[0], y_ax[-1] - y_ax[0])
                p.setAspectLocked(True, ratio=1.0)
            self._update_atom_overlay(bCart=self.chk_show_atoms.isChecked())
            self._update_scan_lines(bCart=True, GRS_shifted=GRS_shifted, x_ax=x_ax, y_ax=y_ax)
            # Reset view to fit image rect (scan lines may extend beyond)
            for p in [self.plot_ref, self.plot_model, self.plot_diff]:
                p.setXRange(x_ax[0], x_ax[-1])
                p.setYRange(y_ax[0], y_ax[-1])
        else:
            # Polar grid: G[angle, distance] — row-major: axis 0 (angle) → y, axis 1 (distance) → x
            ang_all = self.session.angles; dist_all = self.session.distances
            self.img_ref.setImage(GRS_plot, levels=[vmin, vmax], axisOrder='row-major')
            self.cbar_ref.setLevels(values=(vmin, vmax))
            self.plot_ref.setTitle(f"Reference ({unit})")
            if GMS_plot is not None:
                self.img_model.setImage(GMS_plot, levels=[vmin, vmax], axisOrder='row-major')
                self.cbar_model.setLevels(values=(vmin, vmax))
                self.plot_model.setTitle(f"Model ({unit})")
                if D_plot is not None:
                    self.img_diff.setImage(D_plot, levels=[diff_vmin, diff_vmax], axisOrder='row-major')
                    self.cbar_diff.setLevels(values=(diff_vmin, diff_vmax))
                    self.plot_diff.setTitle(diff_title)
            n_dist = GRS_plot.shape[1]
            ang_lo = ang_all[0]; ang_hi = ang_all[-1]
            for p, img in [(self.plot_ref, self.img_ref), (self.plot_model, self.img_model), (self.plot_diff, self.img_diff)]:
                self._set_plot_labels_polar(p)
                # setRect(x, y, w, h): x=[0,nr] pixels, y=[ang[0],ang[-1]] degrees — not commensurate
                img.setRect(0, ang_lo, n_dist, ang_hi - ang_lo)
                p.setAspectLocked(False)
                p.disableAutoRange()
            self._update_atom_overlay(bCart=False)
            self._update_scan_lines(bCart=False, GRS_shifted=GRS_shifted)
            # Force view to image bounds after scan lines added
            for p in [self.plot_ref, self.plot_model, self.plot_diff]:
                p.setXRange(0, n_dist, padding=0)
                p.setYRange(ang_lo, ang_hi, padding=0)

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

        # Standard 1D plots (tab 1)
        self.plot_rmin.clear()
        self.plot_rmin.plot(self.session.angles, rR, pen=pg.mkPen('b', width=2), name='Reference')
        if rM is not None:
            self.plot_rmin.plot(self.session.angles, rM, pen=pg.mkPen('r', width=2), name='Fit')
        if self.ref_r_min is not None:
            self.plot_rmin.setYRange(self.ref_r_min, self.ref_r_max)

        self.plot_emin.clear()
        self.plot_emin.plot(self.session.angles, eR_plot, pen=pg.mkPen('b', width=2), name='Reference')
        if eM_plot is not None:
            self.plot_emin.plot(self.session.angles, eM_plot, pen=pg.mkPen('r', width=2), name='Fit')
        if self.ref_e_min is not None:
            self.plot_emin.setYRange(self.ref_e_min, self.ref_e_max)
        self.plot_emin.setLabel('left', f'E [{unit}]')

        # Always update stacked profiles tab (tab 2)
        if GMS is not None:
            self._update_stacked_1d(GRS_shifted, GMS, fac, unit)

    def _update_stacked_1d(self, GRS_shifted, GMS, fac, unit):
        """1D profiles: E_ref vs E_model (aligned), E_model decomposed into E_base + E_corr.
        Left plot: vs angle (at rmin of reference).
        Right plot: vs distance (at Emin angle of reference, max 10 Å)."""
        type_params = {}
        for ityp, spins in self.type_param_spins.items():
            type_params[ityp] = [s.value() for s in spins]
        kM = self.spin_kMorse.value(); Lep = self.spin_Lepairs.value()
        Gm, Gbase, Gcorr = self.session.evaluate_base_and_correction(type_params, kM, Lep)

        # Weights
        if self.chk_use_weights.isChecked():
            kcal2eV = 1.0 / ev2kcal
            kT = self.spin_w_kT.value() * kcal2eV
            E_clamp_start = self.spin_w_clamp_start.value() * kcal2eV
            E_clamp_max = self.spin_w_clamp_max.value() * kcal2eV
        else:
            kT = 1.0; E_clamp_start = 1e6; E_clamp_max = 1e7
        E_shifted = self.session.get_shifted_energies()
        w = compute_fit_weights(E_shifted, kT=kT, E_clamp_start=E_clamp_start, E_clamp_max=E_clamp_max)
        w = w / w.max()
        W_grid = self.session.get_weight_grid(w)

        angles = self.session.angles
        distances = self.session.distances

        # Extract min curves: use reference rmin column index for ALL components
        # (extract_min_curves independently finds min per grid → different columns → eBase+eCorr ≠ eModel)
        rR, eR = extract_min_curves(angles, distances, GRS_shifted)
        # Find column index of min energy per angle from reference
        has_finite = np.any(np.isfinite(GRS_shifted), axis=1)
        ir_min = np.full(GRS_shifted.shape[0], -1, dtype=int)
        ir_min[has_finite] = np.nanargmin(np.where(np.isfinite(GRS_shifted), GRS_shifted, np.inf), axis=1)[has_finite]
        valid = ir_min >= 0
        # Sample all grids at the same column index per angle
        eBase = np.full(len(angles), np.nan)
        eCorr = np.full(len(angles), np.nan)
        eModel = np.full(len(angles), np.nan)
        eBase[valid] = Gbase[valid, ir_min[valid]]
        eCorr[valid] = Gcorr[valid, ir_min[valid]]
        eModel[valid] = GMS[valid, ir_min[valid]]
        _, eW = extract_min_curves(angles, distances, W_grid)

        # Find angle index of global Emin for distance profile
        iang_emin = int(np.nanargmin(eR)) if np.any(np.isfinite(eR)) else 0

        # Distance profiles at Emin angle (mask distances > 10 Å)
        d_mask = distances <= 10.0
        d_ref = GRS_shifted[iang_emin, :] * fac
        d_base = Gbase[iang_emin, :] * fac
        d_corr = Gcorr[iang_emin, :] * fac
        d_model = GMS[iang_emin, :] * fac
        d_w = W_grid[iang_emin, :]

        # ── Left plot: vs angle (at rmin)
        self.plot_rmin_stacked.clear()
        self.plot_rmin_stacked.setTitle("E(angle) at rmin")
        self.plot_rmin_stacked.setLabel('bottom', 'Angle [deg]')
        self.plot_rmin_stacked.setLabel('left', f'E [{unit}]')
        # E_base filled from zero, E_corr stacked on top → together = E_model
        eBase_f = eBase * fac; eCorr_f = eCorr * fac
        eBase_f[~np.isfinite(eBase_f)] = 0; eCorr_f[~np.isfinite(eCorr_f)] = 0
        self.plot_rmin_stacked.plot(angles, eBase_f, pen=pg.mkPen('#4CAF50', width=1.5), name='E_base (iso)',
            fillLevel=0, brush=pg.mkBrush(76, 175, 80, 80))
        self.plot_rmin_stacked.plot(angles, eBase_f + eCorr_f, pen=pg.mkPen('#FF9800', width=1.5), name='E_corr (epair)',
            fillLevel=0, brush=pg.mkBrush(255, 152, 0, 80))
        # E_ref and E_model as solid lines on top
        self.plot_rmin_stacked.plot(angles, eR * fac, pen=pg.mkPen('#2196F3', width=2), name='E_ref (DFT)')
        self.plot_rmin_stacked.plot(angles, eModel * fac, pen=pg.mkPen('#F44336', width=2), name='E_model')

        # ── Right plot: vs distance (at Emin angle, max 10 Å)
        self.plot_emin_stacked.clear()
        self.plot_emin_stacked.setTitle("E(distance) at Emin angle")
        self.plot_emin_stacked.setLabel('bottom', 'Distance [Å]')
        self.plot_emin_stacked.setLabel('left', f'E [{unit}]')
        d_plot = distances[d_mask]
        d_base_f = d_base[d_mask].copy(); d_corr_f = d_corr[d_mask].copy()
        d_base_f[~np.isfinite(d_base_f)] = 0; d_corr_f[~np.isfinite(d_corr_f)] = 0
        self.plot_emin_stacked.plot(d_plot, d_base_f, pen=pg.mkPen('#4CAF50', width=1.5), name='E_base (iso)',
            fillLevel=0, brush=pg.mkBrush(76, 175, 80, 80))
        self.plot_emin_stacked.plot(d_plot, d_base_f + d_corr_f, pen=pg.mkPen('#FF9800', width=1.5), name='E_corr (epair)',
            fillLevel=0, brush=pg.mkBrush(255, 152, 0, 80))
        self.plot_emin_stacked.plot(d_plot, d_ref[d_mask], pen=pg.mkPen('#2196F3', width=2), name='E_ref (DFT)')
        self.plot_emin_stacked.plot(d_plot, d_model[d_mask], pen=pg.mkPen('#F44336', width=2), name='E_model')

    def _eval_epair_basis(self, r, idx, rc, npow, w=0.3, pow_doubling=False):
        """Evaluate basis functions at r for the given dropdown index.
        Returns array (len(r), npow) for linear, (len(r), 1) for nonlinear.
        Powers start from 2 for C1 continuity at Rc.
        If pow_doubling: powers are 2,4,8,16... instead of 2,3,4,5..."""
        r = np.atleast_1d(r).astype(float)
        # Map dropdown index to epairBasisType: 0-2 → 1-3 (linear), 3-5 → -1 to -3 (nonlinear)
        ibasis = idx + 1 if idx < 3 else idx - 4
        if ibasis > 0:
            # Linear polynomial basis
            phi = np.zeros((len(r), npow))
            for p in range(npow):
                pw = (2 << p) if pow_doubling else (p + 2)  # doubling: 2,4,8,16... | sequential: 2,3,4,5...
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
        pow_doubling = self.chk_epair_pow_doubling.isChecked()

        # ── Basis functions plot
        self.plot_epair_basis.clear()
        colors = ['b', 'r', 'g', 'm']
        w_default = 0.5  # default width for nonlinear basis plot
        phi = self._eval_epair_basis(r, idx, rc, npow, w=w_default, pow_doubling=pow_doubling)
        n_func = phi.shape[1]
        for p in range(n_func):
            if is_linear:
                pw = (2 << p) if pow_doubling else (p + 2)
                label = f'p={pw}'
            else:
                label = f'φ(r), w={w_default}'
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
        fit.setEpairPowScheme(1 if self.chk_epair_pow_doubling.isChecked() else 0)
        fit.setLinearEpairCutoff(rc)

    def _on_epair_basis_changed(self):
        """Called when basis type/Rc/npow widgets change: sync to C++ and re-evaluate energy."""
        self._sync_epair_basis()
        self.trigger_update()

    def _on_fit_preset_changed(self):
        """When preset combo changes, update the fit types text box accordingly.
        Presets select which types to fit — epair types get epair corrections, atom types get H parameters."""
        if self.session is None: return
        preset = self.combo_fit_preset.currentText()
        if preset == "All epairs":
            self.edit_fit_types.setText("all")
        elif preset == "E only":
            self.edit_fit_types.setText("E")
        elif preset == "E_h only":
            self.edit_fit_types.setText("E_h")
        elif preset == "Atoms H":
            names = [t['name'] for t in self.session.get_present_types() if 'E' not in t['name'] and 'epair' not in t['name'].lower()]
            self.edit_fit_types.setText(",".join(names) if names else "all")
        elif preset == "All (epairs+H)":
            self.edit_fit_types.setText("all")
        # "Custom" — don't change the text, let user edit

    def _parse_fit_types(self):
        """Parse the fit types text box. Returns a set of type indices to fit, or None for 'all'.
        Resolves type names to indices via getAtomTypeName. Also accepts numeric indices."""
        text = self.edit_fit_types.text().strip()
        if not text or text.lower() == "all":
            return None
        tokens = [t.strip() for t in text.split(",") if t.strip()]
        if not tokens:
            return None
        selected = set()
        # Build name→index map from present types
        name_to_idx = {}
        for tinfo in self.session.get_present_types():
            name_to_idx[tinfo['name']] = tinfo['ityp']
        for tok in tokens:
            if tok.isdigit():
                selected.add(int(tok))
            elif tok in name_to_idx:
                selected.add(name_to_idx[tok])
            else:
                print(f"  WARNING: type '{tok}' not found in present types, skipping")
        return selected if selected else None

    def _get_epair_types(self):
        """Return set of type indices that are epairs (by name heuristic)."""
        present = self.session.get_present_types()
        return {t['ityp'] for t in present if 'E' in t['name'] or 'epair' in t['name'].lower()}

    def _build_column_mask(self, mapping, npow, selected_types, epair_types):
        """Build a boolean mask of length npar indicating which columns to fit.
        A column is included if the epair type in the (te,ta) pair is in selected_types.
        The epair type is whichever of te/ta is in epair_types."""
        if selected_types is None:
            return None  # all columns
        npar = max(col + npow for _, _, col in mapping)
        mask = np.zeros(npar, dtype=bool)
        for te, ta, col in mapping:
            # Identify which of (te, ta) is the epair type
            epair_te = te if te in epair_types else (ta if ta in epair_types else None)
            if epair_te is not None and epair_te in selected_types:
                mask[col:col+npow] = True
        return mask

    def _build_atom_H_design(self, atom_types_sel, kMorse):
        """Build per-sample design matrix columns for atom H parameters.
        Since H = Hi*Hj is bilinear, we fit H_pair = Hi*Hj per atom-type pair.
        The derivative dE/dH_pair = E0 * e^2 is always non-zero (unlike dE/dHi = Hj*E0*e^2 which vanishes at H=0).
        Returns (A_atom, pair_list, Eref_per_sample, Ebase_per_sample).
        pair_list = [(ti, tj), ...] mapping pairs to columns."""
        nbatch = fit.nbatch
        natoms_max = fit.natoms_max[0] if hasattr(fit, 'natoms_max') else 20
        typeREQs = fit.typeREQs  # shape (ntype, 4): [R, E, Q, H]
        atom_type_set = set(atom_types_sel)
        # First pass: discover unique atom-type pairs and assign columns
        pair_set = set()
        for isamp in range(nbatch):
            layout = fit.getSampleLayout(isamp, natoms_max)
            atype = layout['atype']
            host = layout['host']
            n0 = layout['n0']
            nat = len(atype)
            for ii in range(n0, nat):
                i = ii
                if host[i] >= 0: continue
                ti = atype[i]
                if ti not in atom_type_set: continue
                for jj in range(n0):
                    j = jj
                    if host[j] >= 0: continue
                    tj = atype[j]
                    if tj not in atom_type_set: continue
                    if ti == tj: continue  # same-type: Hi²≥0 always clamped to 0, skip
                    pair_key = tuple(sorted((ti, tj)))
                    pair_set.add(pair_key)
        pair_list = sorted(pair_set)
        pair_to_col = {p: i for i, p in enumerate(pair_list)}
        npar_atom = len(pair_list)
        A_atom = np.zeros((nbatch, npar_atom))
        Eref = np.zeros(nbatch)
        Ebase = np.zeros(nbatch)
        for isamp in range(nbatch):
            layout = fit.getSampleLayout(isamp, natoms_max)
            pos = layout['pos']
            atype = layout['atype']
            host = layout['host']
            n0 = layout['n0']
            nat = len(atype)
            Eref[isamp] = self.session.Erefs_raw[isamp] if hasattr(self.session, 'Erefs_raw') else 0.0
            Ebase[isamp] = fit.evalSampleBaseAtoms(isamp)
            for ii in range(n0, nat):
                i = ii
                if host[i] >= 0: continue
                ti = atype[i]
                if ti not in atom_type_set: continue
                Ri = typeREQs[ti][0]; Ei = typeREQs[ti][1]
                for jj in range(n0):
                    j = jj
                    if host[j] >= 0: continue
                    tj = atype[j]
                    if tj not in atom_type_set: continue
                    if ti == tj: continue  # same-type: Hi²≥0 always clamped to 0, skip
                    Rj = typeREQs[tj][0]; Ej = typeREQs[tj][1]
                    r = np.sqrt(np.sum((pos[i] - pos[j])**2))
                    R0 = Ri + Rj
                    E0 = Ei * Ej
                    e = np.exp(-kMorse * (r - R0))
                    e2 = e * e
                    pair_key = tuple(sorted((ti, tj)))
                    col = pair_to_col[pair_key]
                    # dE/dH_pair = E0 * e^2 (always non-zero)
                    A_atom[isamp, col] += E0 * e2
        return A_atom, pair_list, Eref, Ebase

    def run_fit_epairs(self):
        """Run linear fit: compute weights, select types, build normal equations, solve, update DOFs and plots.
        Supports fitting epair correction coefficients AND atom H parameters simultaneously."""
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
        max_coef = self.spin_epair_maxcoef.value()
        kMorse = self.spin_kMorse.value() if hasattr(self, 'spin_kMorse') else 1.7
        Lepairs = self.spin_Lepairs.value() if hasattr(self, 'spin_Lepairs') else 1.5

        # Apply basis settings and global params to C++
        self._sync_epair_basis()
        fit.setGlobalParams(kMorse=kMorse, Lepairs=Lepairs)
        # Sync C++ model-energy filter from GUI (convert kcal/mol → eV)
        kcal2eV = 1.0 / ev2kcal
        emodel_cut = (self.spin_emodel_cut.value() if hasattr(self, 'spin_emodel_cut') else 115.0) * kcal2eV
        emodel_cut_start = (self.spin_emodel_cut_start.value() if hasattr(self, 'spin_emodel_cut_start') else 46.0) * kcal2eV
        fit.setFilter(EmodelCut=emodel_cut, EmodelCutStart=emodel_cut_start,
                      ListOverRepulsive=-1, PrintOverRepulsive=-1, DiscardOverRepulsive=-1)

        # Compute and set sample weights (GUI values in kcal/mol, convert to eV for compute_fit_weights)
        if self.chk_use_weights.isChecked():
            kT = self.spin_w_kT.value() * kcal2eV
            E_clamp_start = self.spin_w_clamp_start.value() * kcal2eV
            E_clamp_max = self.spin_w_clamp_max.value() * kcal2eV
            E_shifted = self.session.get_shifted_energies()
            weights = compute_fit_weights(E_shifted, kT=kT, E_clamp_start=E_clamp_start, E_clamp_max=E_clamp_max)
            fit.setWeights(weights)
            print(f"  weights: kT={kT:.4f}eV clamp=[{E_clamp_start:.4f},{E_clamp_max:.4f}]eV min={weights.min():.4e} max={weights.max():.4e} mean={weights.mean():.4e}")
        else:
            nbatch = fit.nbatch
            weights = np.ones(nbatch)
            fit.setWeights(weights)
            print(f"  weights: uniform (n={nbatch})")

        # Determine selected types and split into epair vs atom
        selected_types = self._parse_fit_types()
        epair_types = self._get_epair_types()
        present = self.session.get_present_types()
        all_types = {t['ityp'] for t in present}
        atom_types = all_types - epair_types
        preset = self.combo_fit_preset.currentText()

        # Decide which atom types to fit H for, based on preset
        if preset == "Atoms H":
            selected_epair_types = set()
            selected_atom_types = atom_types
        elif preset == "All (epairs+H)":
            selected_epair_types = epair_types
            selected_atom_types = atom_types
        elif selected_types is None:
            # "All epairs" or "all" text — only epair, no atom H
            selected_epair_types = epair_types
            selected_atom_types = set()
        else:
            selected_epair_types = selected_types & epair_types
            selected_atom_types = selected_types & atom_types

        print(f"  selected epair types: {[fit.getAtomTypeName(t) for t in selected_epair_types]}")
        print(f"  selected atom types (H): {[fit.getAtomTypeName(t) for t in selected_atom_types]}")

        # Build epair normal equations in C++
        ATWA_epair, ATWb_epair, sumWB2_epair = fit.buildNormalEqs_Epair()
        npar_epair = ATWb_epair.size
        mapping = fit.getPairFitsMapping()

        # Build epair column mask (pass None only if truly fitting all epair types)
        if selected_types is None or preset == "All (epairs+H)":
            col_mask_epair = None  # all epair columns
        elif selected_epair_types:
            col_mask_epair = self._build_column_mask(mapping, npow, selected_epair_types, epair_types)
        else:
            # No epair types selected — create a mask of all False
            npar_tmp = max(col + npow for _, _, col in mapping) if mapping else 0
            col_mask_epair = np.zeros(npar_tmp, dtype=bool)

        # If no atom H fitting needed, use the simple path
        if not selected_atom_types:
            if col_mask_epair is not None:
                nfit = int(col_mask_epair.sum())
                if nfit == 0:
                    print(f"  No columns selected — parameters unchanged.")
                    QMessageBox.information(self, "No Columns", "Type selection matches no fitting columns.\nParameters unchanged.")
                    return
                ATWA = ATWA_epair[np.ix_(col_mask_epair, col_mask_epair)]
                ATWb = ATWb_epair[col_mask_epair]
            else:
                ATWA = ATWA_epair
                ATWb = ATWb_epair
                nfit = npar_epair
            sumWB2 = sumWB2_epair
            print(f"Linear epair fit: basis={ibasis} npow={npow} rc={rc} npar={npar_epair} nfit={nfit} sumWB2={sumWB2:.6e}")
            sol = linear_solve(ATWA, ATWb, prior=prior)
            x_sub = sol['x']
            n_clipped = int(np.sum(np.abs(x_sub) > max_coef))
            if n_clipped > 0:
                x_sub = np.clip(x_sub, -max_coef, max_coef)
                print(f"  clipped {n_clipped} coefficients to ±{max_coef}")
            rss_info = rss_from_normal_eqs(x_sub, ATWA, ATWb, sumWB2, nfit)
            print(f"  solved: RSS={rss_info['rss']:.6e} R²={1.0 - rss_info['rss']/sumWB2:.6f}")
            if col_mask_epair is not None:
                x = np.zeros(npar_epair)
                x[col_mask_epair] = x_sub
            else:
                x = x_sub
            self._apply_epair_solution(x, npow, selected_epair_types if selected_epair_types else None, epair_types)
            self.update_epair_plots()
            self.trigger_update()
            # Compute and print total weighted error after fit (in kcal/mol)
            type_params = {}
            for ityp, spins in self.type_param_spins.items():
                type_params[ityp] = [s.value() for s in spins]
            Gm_after = self.session.evaluate(type_params, kMorse, Lepairs)
            GRS_shifted, ref_shift = shift_grid(self.session.Gref)
            Gm_clean = Gm_after.copy(); Gm_clean[np.abs(Gm_clean) > 1e10] = np.nan
            GMS_after = (Gm_clean - ref_shift)
            D_after = (GMS_after - GRS_shifted) * ev2kcal  # kcal/mol
            kcal2eV = 1.0 / ev2kcal
            kT_eV = self.spin_w_kT.value() * kcal2eV
            cs_eV = self.spin_w_clamp_start.value() * kcal2eV
            cm_eV = self.spin_w_clamp_max.value() * kcal2eV
            E_shifted = self.session.get_shifted_energies()
            w_after = compute_fit_weights(E_shifted, kT=kT_eV, E_clamp_start=cs_eV, E_clamp_max=cm_eV)
            w_after = w_after / w_after.max()
            W_grid_after = self.session.get_weight_grid(w_after)
            total_w_err_after = float(np.nansum(np.abs(D_after) * W_grid_after))
            total_err_after = float(np.nansum(np.abs(D_after)))
            print(f"  Σ|w·error|={total_w_err_after:.4f} kcal/mol  Σ|error|={total_err_after:.4f} kcal/mol  (after fit)")
            print(f"  epair coefficients applied to DOF spin boxes")
            return

        # --- Two-step fit: H_pair first, then epair corrections ---
        # Simultaneous fit produces unphysical positive H_pair (clamped to 0 by C++).
        # Two-step: (1) fit H_pair only, (2) apply H, re-evaluate Ebase, (3) fit epair on residual.
        print(f"  Building atom H design matrix in Python...")
        A_atom, pair_list, Eref_raw, Ebase = self._build_atom_H_design(selected_atom_types, kMorse)
        npar_atom = len(pair_list)
        nbatch = fit.nbatch
        W = weights[:nbatch]

        if npar_atom == 0:
            print(f"  No mixed atom-type pairs found for H fitting — parameters unchanged.")
            QMessageBox.information(self, "No Pairs", "No mixed atom-type pairs found for H fitting.\nParameters unchanged.")
            return

        # Step 1: Fit H_pair only
        b = Eref_raw - Ebase
        AW_H = A_atom * W[:, None]
        ATWA_H = A_atom.T @ AW_H
        ATWb_H = AW_H.T @ b
        sumWB2_H = np.sum(W * b * b)
        sol_H = linear_solve(ATWA_H, ATWb_H, prior=prior)
        x_H_pairs = sol_H['x']
        # Clamp to ≤0 (C++ clamps H=Hi*Hj to ≤0)
        x_H_pairs = np.minimum(x_H_pairs, 0.0)
        rss_H = rss_from_normal_eqs(x_H_pairs, ATWA_H, ATWb_H, sumWB2_H, npar_atom)
        print(f"  Step 1 — H_pair fit: npar={npar_atom} RSS={rss_H['rss']:.6e} R²={1.0 - rss_H['rss']/sumWB2_H:.6f}")
        for i, (ti, tj) in enumerate(pair_list):
            print(f"    H_pair({fit.getAtomTypeName(ti)},{fit.getAtomTypeName(tj)}) = {x_H_pairs[i]:.6f}")

        # Decompose H_pair to individual atom H values
        all_atom_types = sorted(set(t for pair in pair_list for t in pair))
        type_to_idx = {t: i for i, t in enumerate(all_atom_types)}
        n_atoms = len(all_atom_types)
        if n_atoms == 2 and len(pair_list) == 1:
            ti, tj = pair_list[0]
            Hp = float(x_H_pairs[0])
            abs_H = np.sqrt(abs(Hp))
            atom_H_new = {ti: -abs_H, tj: abs_H}
        else:
            H_vals = np.full(n_atoms, -0.1)
            for iteration in range(100):
                for ia, ta in enumerate(all_atom_types):
                    numer = 0.0; denom = 0.0
                    for k, (ti, tj) in enumerate(pair_list):
                        if ti == ta:
                            partner_idx = type_to_idx[tj]
                            numer += x_H_pairs[k] * H_vals[partner_idx]
                            denom += H_vals[partner_idx] ** 2
                        elif tj == ta:
                            partner_idx = type_to_idx[ti]
                            numer += x_H_pairs[k] * H_vals[partner_idx]
                            denom += H_vals[partner_idx] ** 2
                    if denom > 1e-12:
                        H_vals[ia] = numer / denom
            atom_H_new = {all_atom_types[i]: float(H_vals[i]) for i in range(n_atoms)}

        # Apply atom H values to spin boxes
        for ta, new_H in atom_H_new.items():
            if ta in self.type_param_spins:
                spins = self.type_param_spins[ta]
                cur_H = spins[3].value()
                spins[3].blockSignals(True)
                spins[3].setValue(float(new_H))
                spins[3].blockSignals(False)
                name = fit.getAtomTypeName(ta)
                print(f"    {name} (type {ta}): H = {cur_H:.6f} → {new_H:.6f}")

        # Step 2: Fit epair corrections on residual (with new H applied)
        # Re-evaluate Ebase with updated H values, then use C++ normal equations
        if col_mask_epair is not None and col_mask_epair.sum() == 0:
            print(f"  Step 2 — skipped (no epair types selected)")
        else:
            ATWA_epair2, ATWb_epair2, sumWB2_epair2 = fit.buildNormalEqs_Epair()
            npar_epair2 = ATWb_epair2.size
            if col_mask_epair is not None:
                nfit2 = int(col_mask_epair.sum())
                ATWA2 = ATWA_epair2[np.ix_(col_mask_epair, col_mask_epair)]
                ATWb2 = ATWb_epair2[col_mask_epair]
            else:
                ATWA2 = ATWA_epair2; ATWb2 = ATWb_epair2; nfit2 = npar_epair2
            sol2 = linear_solve(ATWA2, ATWb2, prior=prior)
            x_sub2 = sol2['x']
            n_clipped2 = int(np.sum(np.abs(x_sub2) > max_coef))
            if n_clipped2 > 0:
                x_sub2 = np.clip(x_sub2, -max_coef, max_coef)
                print(f"  Step 2 — clipped {n_clipped2} coefficients to ±{max_coef}")
            rss2 = rss_from_normal_eqs(x_sub2, ATWA2, ATWb2, sumWB2_epair2, nfit2)
            print(f"  Step 2 — epair fit: npar={nfit2} RSS={rss2['rss']:.6e} R²={1.0 - rss2['rss']/sumWB2_epair2:.6f}")
            if col_mask_epair is not None:
                x_epair = np.zeros(npar_epair2)
                x_epair[col_mask_epair] = x_sub2
            else:
                x_epair = x_sub2
            self._apply_epair_solution(x_epair, npow, selected_epair_types if selected_types is not None or preset == "All (epairs+H)" else None, epair_types)

        # Update plots
        self.update_epair_plots()
        self.trigger_update()  # re-evaluate energy surfaces

        print(f"  coefficients applied to DOF spin boxes")

    def _apply_epair_solution(self, x, npow, selected_types=None, epair_types=None):
        """Map linear fit solution vector back to DOF spin boxes (R,E,Q,H = coefs for powers 1..npow).
        Uses getPairFitsMapping to know which columns belong to which (epairType, atomType) pair.
        Coefficients are averaged across atom types for each epair type.
        Only epair types that were selected for fitting get updated — others stay unchanged."""
        if self.session is None: return
        mapping = fit.getPairFitsMapping()
        if not mapping: return
        if epair_types is None:
            epair_types = self._get_epair_types()
        # Group column ranges by epair type (only epair types, and only if selected)
        te_cols = {}
        for te, ta, col in mapping:
            # Identify the epair type in this pair
            epair_te = te if te in epair_types else (ta if ta in epair_types else None)
            if epair_te is None: continue
            # Only apply if this epair type was selected (or all selected)
            if selected_types is not None and epair_te not in selected_types: continue
            if epair_te not in te_cols: te_cols[epair_te] = []
            te_cols[epair_te].append((col, col + npow))
        if not te_cols:
            print(f"  No epair types selected — spin boxes unchanged.")
            return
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

    def edit_relax_dof_file(self):
        path = os.path.abspath(self.relax_dof_file)
        if not os.path.isfile(path):
            QMessageBox.warning(self, "Missing DOF file", f"Relaxation DOF file does not exist:\n{path}")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
            QMessageBox.warning(self, "Open failed", f"Could not open relaxation DOF file:\n{path}")

    def _current_type_values(self):
        return {ityp: np.array([spin.value() for spin in spins], dtype=float)
                for ityp, spins in self.type_param_spins.items()}

    def _apply_type_values_to_dofs(self, type_values):
        for ityp, vals in type_values.items():
            fit.typeREQs[ityp] = vals
            fit.setTypeToDOFs(ityp, vals)

    def _make_relax_dof_file(self):
        valid_types = [item['name'] for item in self.session.get_present_types()]
        selected = parse_relax_selection(self.edit_relax_dofs.text(), valid_types=valid_types)
        template = parse_dof_file(self.relax_dof_file)
        by_key = {(d['typename'], d['comp']): d for d in template}
        missing = [f"{typename}.{'REQH'[comp]}" for typename, comp in selected if (typename, comp) not in by_key]
        if missing:
            raise ValueError(f"Relaxation DOF template is missing: {', '.join(missing)}")
        selected_dofs = [by_key[key] for key in selected]
        handle = tempfile.NamedTemporaryFile(mode='w', suffix='.dat', prefix='fitreq_relax_', delete=False)
        handle.close()
        write_dof_file(handle.name, selected_dofs)
        return handle.name

    def run_relax(self):
        if self.session is None: return
        try:
            relax_file = self._make_relax_dof_file()
        except (OSError, ValueError) as err:
            QMessageBox.warning(self, "Invalid relaxation DOFs", str(err))
            return

        print("Starting relaxation..."); sys.stdout.flush()
        type_values = self._current_type_values()
        post_values = {ityp: vals.copy() for ityp, vals in type_values.items()}
        try:
            fit.loadDOFSelection(relax_file)
            self._apply_type_values_to_dofs(type_values)

            kM = self.spin_kMorse.value(); Lep = self.spin_Lepairs.value()
            fit.setGlobalParams(kMorse=kM, Lepairs=Lep)
            self._sync_epair_basis()

            kcal2eV = 1.0 / ev2kcal
            if self.chk_use_weights.isChecked():
                kT = self.spin_w_kT.value() * kcal2eV
                E_clamp_start = self.spin_w_clamp_start.value() * kcal2eV
                E_clamp_max = self.spin_w_clamp_max.value() * kcal2eV
                E_shifted = self.session.get_shifted_energies()
                weights = compute_fit_weights(E_shifted, kT=kT, E_clamp_start=E_clamp_start, E_clamp_max=E_clamp_max)
                fit.setWeights(weights)
                print(f"  weights: kT={kT:.4f}eV min={weights.min():.4e} max={weights.max():.4e}")
            else:
                nbatch = fit.nbatch
                fit.setWeights(np.ones(nbatch))
                print(f"  weights: uniform (n={nbatch})")

            emodel_cut = (self.spin_emodel_cut.value() if hasattr(self, 'spin_emodel_cut') else 115.0) * kcal2eV
            emodel_cut_start = (self.spin_emodel_cut_start.value() if hasattr(self, 'spin_emodel_cut_start') else 46.0) * kcal2eV
            fit.setFilter(EmodelCut=emodel_cut, EmodelCutStart=emodel_cut_start,
                          ListOverRepulsive=-1, PrintOverRepulsive=-1, DiscardOverRepulsive=-1)

            nstep = self.spin_nstep.value()
            ialg = 2
            Fmax = 1e-6
            dt = 0.01
            max_step = 0.05
            damping = 0.0
            bClamp = True
            print(f"  relaxation DOFs: {self.edit_relax_dofs.text()}")
            print(f"  run(ialg={ialg}, nstep={nstep}, Fmax={Fmax}, dt={dt}, max_step={max_step})")
            Err = fit.run(ialg, 0, nstep, Fmax, dt, max_step, damping, bClamp)
            print(f"  relaxation finished: Err={Err:.6e}")
            for ityp in post_values:
                post_values[ityp] = fit.getTypeFromDOFs(ityp).copy()
        finally:
            fit.loadDOFSelection(self.dof_file)
            self._apply_type_values_to_dofs(post_values)
            try:
                os.unlink(relax_file)
            except FileNotFoundError:
                pass

        for ityp, spins in self.type_param_spins.items():
            vals = post_values[ityp]
            for c in range(4):
                spins[c].blockSignals(True)
                spins[c].setValue(float(vals[c]))
                spins[c].blockSignals(False)
            name = fit.getAtomTypeName(ityp)
            print(f"  {name} (type {ityp}): R={vals[0]:.6f} E={vals[1]:.6f} Q={vals[2]:.6f} H={vals[3]:.6f}")

        self.update_epair_plots()
        self.trigger_update()
        print("  relaxation complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Interactive H-bond fitting with pyqtgraph')
    parser.add_argument('--data-dir', type=str, default='/home/prokop/Desktop/CARBSIS/PEOPLE/Paolo/HbondFit_small_mols_2025_08_15/confs/wb97m-split/', help='Directory with XYZ scan files')
    parser.add_argument('--dof-file', type=str, default='dofSelection_H2O_MorseSR_linear.dat', help='Linear-fit DOF selection file')
    parser.add_argument('--relax-dof-file', type=str, default=None, help='Relaxation DOF template file')
    parser.add_argument('--xyz', type=str, default=None, help='Direct XYZ path (skip sub-system selection)')
    parser.add_argument('--show', type=int, default=1, help='1=show window (default), 0=headless auto-close after 3s')
    args = parser.parse_args()

    app = QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)

    session = None
    if args.xyz:
        session = FitReqSession(args.xyz, args.dof_file)

    gui = FitReqGUI(args.data_dir, args.dof_file, relax_dof_file=args.relax_dof_file, session=session)
    gui.show()

    if args.show == 0:
        from PyQt5.QtCore import QTimer as _QTimer
        _QTimer.singleShot(3000, app.quit)

    sys.exit(app.exec_())
