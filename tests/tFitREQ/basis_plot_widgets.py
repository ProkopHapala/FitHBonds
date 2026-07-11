"""Reusable PyQtGraph widget for previewing basis functions.
Imports from basis_functions.py — no app-specific logic."""
import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                             QDoubleSpinBox, QCheckBox, QLineEdit, QTabWidget)
from PyQt5.QtCore import Qt as QQt
import pyqtgraph as pg

from basis_functions import (
    smoothstep_down, morse_repulsive, morse_attractive, morse_full,
    damp_coulomb, epair_gauss, epair_r4blob_lorentz, normalize,
    smoothstep_down_pow, R4blob_pow
)


class BasisPlotWidget(QWidget):
    """Self-contained widget with two plot tabs (Atoms, Epairs) + parameter controls.
    Can be embedded in any QMainWindow, QDialog, or tab."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)

        # ── Left: controls ──
        controls = QWidget(); controls.setFixedWidth(260)
        cl = QVBoxLayout(controls)
        layout.addWidget(controls)

        # ── Right: tabs with plots ──
        tabs = QTabWidget()
        layout.addWidget(tabs)

        # ── Atom tab ──
        atom_tab = QWidget(); atom_layout = QVBoxLayout(atom_tab)
        self.atom_plot = pg.PlotWidget(title="Atom-atom basis functions")
        self.atom_plot.addLegend(offset=(10, 10))
        self.atom_plot.setLabel('bottom', 'r [Å]')
        self.atom_plot.setLabel('left', 'basis value')
        atom_layout.addWidget(self.atom_plot)
        tabs.addTab(atom_tab, "Atoms (Morse)")

        # ── Epair tab ──
        epair_tab = QWidget(); epair_layout = QVBoxLayout(epair_tab)
        self.epair_plot = pg.PlotWidget(title="Epair short-range basis functions")
        self.epair_plot.addLegend(offset=(10, 10))
        self.epair_plot.setLabel('bottom', 'r [Å]')
        self.epair_plot.setLabel('left', 'basis value')
        epair_layout.addWidget(self.epair_plot)
        tabs.addTab(epair_tab, "Epairs (SR)")

        # ── Controls ──
        cl.addWidget(QLabel("<b>Common</b>"))
        self.spin_rmax = QDoubleSpinBox(); self.spin_rmax.setRange(1, 50); self.spin_rmax.setValue(8.0); self.spin_rmax.setSuffix(" Å")
        cl.addWidget(QLabel("r range max:")); cl.addWidget(self.spin_rmax)

        cl.addWidget(QLabel("<b>Atom params</b>"))
        self.spin_alpha = QDoubleSpinBox(); self.spin_alpha.setRange(0.1, 10); self.spin_alpha.setValue(1.8); self.spin_alpha.setSingleStep(0.1); self.spin_alpha.setSuffix(" 1/Å")
        self.spin_R0 = QDoubleSpinBox(); self.spin_R0.setRange(0.5, 10); self.spin_R0.setValue(1.75); self.spin_R0.setSingleStep(0.05); self.spin_R0.setSuffix(" Å")
        self.spin_E0 = QDoubleSpinBox(); self.spin_E0.setRange(-10, 10); self.spin_E0.setValue(0.05); self.spin_E0.setSingleStep(0.005); self.spin_E0.setSuffix(" eV")
        self.spin_H = QDoubleSpinBox(); self.spin_H.setRange(-5, 5); self.spin_H.setValue(0.0); self.spin_H.setSingleStep(0.1)
        self.spin_rc_coul = QDoubleSpinBox(); self.spin_rc_coul.setRange(1, 30); self.spin_rc_coul.setValue(10.0); self.spin_rc_coul.setSingleStep(0.5); self.spin_rc_coul.setSuffix(" Å")
        self.spin_y1 = QDoubleSpinBox(); self.spin_y1.setRange(0.01, 100); self.spin_y1.setValue(1.0); self.spin_y1.setSingleStep(0.1); self.spin_y1.setSuffix(" 1/Å")
        self.spin_y2 = QDoubleSpinBox(); self.spin_y2.setRange(0.01, 1000); self.spin_y2.setValue(2.0); self.spin_y2.setSingleStep(0.1); self.spin_y2.setSuffix(" 1/Å")
        cl.addWidget(QLabel("alpha (kMorse):")); cl.addWidget(self.spin_alpha)
        cl.addWidget(QLabel("R0:")); cl.addWidget(self.spin_R0)
        cl.addWidget(QLabel("E0 (for ref Morse):")); cl.addWidget(self.spin_E0)
        cl.addWidget(QLabel("H (for ref Morse):")); cl.addWidget(self.spin_H)
        cl.addWidget(QLabel("Coulomb y1 (clamp start):")); cl.addWidget(self.spin_y1)
        cl.addWidget(QLabel("Coulomb y2 (asymptote):")); cl.addWidget(self.spin_y2)
        cl.addWidget(QLabel("Coulomb cutoff rc:")); cl.addWidget(self.spin_rc_coul)

        # Atom function checkboxes
        cl.addWidget(QLabel("<b>Show atom functions</b>"))
        self.chk_atom = {}
        for key, label in [('repulsive', "exp(-2αr) — repulsive"),
                           ('attractive', "exp(-αr) — attractive"),
                           ('coulomb', "C/r clamped"),
                           ('morse_ref', "Morse (ref, non-linear)")]:
            chk = QCheckBox(label); chk.setChecked(True)
            chk.stateChanged.connect(self.update_plots)
            cl.addWidget(chk); self.chk_atom[key] = chk

        cl.addWidget(QLabel("<b>Epair params</b>"))
        self.spin_w = QDoubleSpinBox(); self.spin_w.setRange(0.1, 10); self.spin_w.setValue(1.75); self.spin_w.setSingleStep(0.05); self.spin_w.setSuffix(" Å")
        self.spin_rc_ep = QDoubleSpinBox(); self.spin_rc_ep.setRange(0.5, 30); self.spin_rc_ep.setValue(4.0); self.spin_rc_ep.setSingleStep(0.25); self.spin_rc_ep.setSuffix(" Å")
        cl.addWidget(QLabel("w (epair width):")); cl.addWidget(self.spin_w)
        cl.addWidget(QLabel("rc (epair cutoff):")); cl.addWidget(self.spin_rc_ep)

        # Epair function controls
        cl.addWidget(QLabel("<b>Epair basis series</b>"))
        self.chk_gauss = QCheckBox("exp(-(r/w)²) — current"); self.chk_gauss.setChecked(True); self.chk_gauss.stateChanged.connect(self.update_plots)
        cl.addWidget(self.chk_gauss)
        cl.addWidget(QLabel("smoothstep powers (comma-sep):"))
        self.edit_ss_powers = QLineEdit("1,2"); self.edit_ss_powers.textChanged.connect(self.update_plots)
        cl.addWidget(self.edit_ss_powers)
        cl.addWidget(QLabel("R4blob powers (comma-sep):"))
        self.edit_r4_powers = QLineEdit("2,4"); self.edit_r4_powers.textChanged.connect(self.update_plots)
        cl.addWidget(self.edit_r4_powers)
        self.chk_r4_lorentz = QCheckBox("R4blob×Lorentz"); self.chk_r4_lorentz.setChecked(True); self.chk_r4_lorentz.stateChanged.connect(self.update_plots)
        cl.addWidget(self.chk_r4_lorentz)

        cl.addStretch()

        # Connect all spinboxes
        for sb in [self.spin_rmax, self.spin_alpha, self.spin_R0, self.spin_E0,
                   self.spin_H, self.spin_rc_coul, self.spin_y1, self.spin_y2,
                   self.spin_w, self.spin_rc_ep]:
            sb.valueChanged.connect(self.update_plots)

        self.update_plots()

    def get_params(self):
        """Return current parameters as a dict — for external use."""
        return {
            'rmax': self.spin_rmax.value(), 'alpha': self.spin_alpha.value(),
            'R0': self.spin_R0.value(), 'E0': self.spin_E0.value(),
            'H': self.spin_H.value(), 'rc_coul': self.spin_rc_coul.value(),
            'y1': self.spin_y1.value(), 'y2': self.spin_y2.value(),
            'w': self.spin_w.value(), 'rc_ep': self.spin_rc_ep.value(),
            'ss_powers': self.edit_ss_powers.text(),
            'r4_powers': self.edit_r4_powers.text(),
        }

    def update_plots(self):
        r = np.linspace(0.01, self.spin_rmax.value(), 500)
        alpha = self.spin_alpha.value()
        R0 = self.spin_R0.value(); E0 = self.spin_E0.value(); H = self.spin_H.value()
        rc_coul = self.spin_rc_coul.value()
        y1 = self.spin_y1.value(); y2 = self.spin_y2.value()
        w = self.spin_w.value(); rc_ep = self.spin_rc_ep.value()

        # ── Atom plot ──
        self.atom_plot.clear()
        colors = {'repulsive': 'r', 'attractive': 'b', 'coulomb': 'g', 'morse_ref': 'y'}
        if self.chk_atom['repulsive'].isChecked():
            y = normalize(morse_repulsive(r, alpha))
            self.atom_plot.plot(r, y, pen=pg.mkPen(colors['repulsive'], width=2), name="exp(-2αr)")
        if self.chk_atom['attractive'].isChecked():
            y = normalize(-morse_attractive(r, alpha))
            self.atom_plot.plot(r, y, pen=pg.mkPen(colors['attractive'], width=2), name="-exp(-αr)")
        if self.chk_atom['coulomb'].isChecked():
            y = damp_coulomb(r, y1, y2, rc_coul)
            self.atom_plot.plot(r, y, pen=pg.mkPen(colors['coulomb'], width=2), name="C/r clamped")
            self.atom_plot.addItem(pg.InfiniteLine(pos=y1, angle=0, pen=pg.mkPen('g', width=1, style=QQt.DashLine), label=f"y1={y1:.2f}"))
            self.atom_plot.addItem(pg.InfiniteLine(pos=y2, angle=0, pen=pg.mkPen('g', width=1, style=QQt.DotLine), label=f"y2={y2:.2f}"))
        if self.chk_atom['morse_ref'].isChecked():
            y = normalize(morse_full(r, alpha, R0, E0, H))
            self.atom_plot.plot(r, y, pen=pg.mkPen(colors['morse_ref'], width=2, style=QQt.DashLine), name="Morse(ref)")

        # ── Epair plot ──
        self.epair_plot.clear()
        ep_cc = ['c', 'r', 'b', 'g', 'm', 'y', 'w', 'orange']
        ci = 0
        if self.chk_gauss.isChecked():
            y = normalize(epair_gauss(r, w))
            self.epair_plot.plot(r, y, pen=pg.mkPen(ep_cc[ci % len(ep_cc)], width=2), name="exp(-(r/w)²)"); ci += 1
        try:
            ss_powers = [int(p.strip()) for p in self.edit_ss_powers.text().split(',') if p.strip()]
        except ValueError:
            ss_powers = []
        for p in ss_powers:
            y = normalize(smoothstep_down_pow(r, 0, rc_ep, p))
            self.epair_plot.plot(r, y, pen=pg.mkPen(ep_cc[ci % len(ep_cc)], width=2), name=f"ss^{p}"); ci += 1
        try:
            r4_powers = [int(p.strip()) for p in self.edit_r4_powers.text().split(',') if p.strip()]
        except ValueError:
            r4_powers = []
        for p in r4_powers:
            y = normalize(R4blob_pow(r, rc_ep, p))
            self.epair_plot.plot(r, y, pen=pg.mkPen(ep_cc[ci % len(ep_cc)], width=2), name=f"R4^{p}"); ci += 1
        if self.chk_r4_lorentz.isChecked():
            y = normalize(epair_r4blob_lorentz(r, rc_ep, w))
            self.epair_plot.plot(r, y, pen=pg.mkPen(ep_cc[ci % len(ep_cc)], width=2), name="R4×Lorentz"); ci += 1
