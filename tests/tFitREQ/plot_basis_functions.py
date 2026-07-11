#!/usr/bin/env python3
"""Thin launcher for basis function preview.
All math in basis_functions.py, all Qt in basis_plot_widgets.py."""
import sys
from PyQt5.QtWidgets import QApplication
from basis_plot_widgets import BasisPlotWidget

if __name__ == '__main__':
    app = QApplication(sys.argv)
    win = BasisPlotWidget()
    win.setWindowTitle("Basis Functions Preview")
    win.resize(900, 600)
    win.show()
    sys.exit(app.exec_())
