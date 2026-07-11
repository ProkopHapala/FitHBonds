#!/usr/bin/env python3
"""Test pyqtgraph: interactive slider-driven energy plot (simulating H-bond fitting)."""
import sys, os, time, argparse
import numpy as np

parser = argparse.ArgumentParser(description='Test pyqtgraph interactive H-bond plot')
parser.add_argument('--show', type=int, default=1, help='1=show window (default), 0=headless auto-close after 3s')
args = parser.parse_args()

os.environ['PYQTGRAPH_QT_LIB'] = 'PyQt5'
try:
    import pyqtgraph as pg
    from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                                  QSlider, QLabel)
    from PyQt5.QtCore import Qt, QTimer
    print(f"pyqtgraph version: {pg.__version__}")
    print(f"Qt backend: PyQt5")
except Exception as e:
    print(f"FAIL with PyQt5: {e}")
    sys.exit(1)

app = QApplication(sys.argv)
win = QMainWindow()
central = QWidget()
win.setCentralWidget(central)
layout = QVBoxLayout(central)

plot_widget = pg.PlotWidget(title="H-bond Energy Profile (pyqtgraph)")
plot_widget.setLabel('left', 'E [kcal/mol]')
plot_widget.setLabel('bottom', 'r [Å]')
layout.addWidget(plot_widget)

rv = np.linspace(1.5, 5.0, 200)
curve = plot_widget.plot(rv, np.zeros_like(rv), pen=pg.mkPen('r', width=2))

slider_de = QSlider(Qt.Horizontal); slider_de.setRange(1, 100); slider_de.setValue(30)
slider_re = QSlider(Qt.Horizontal); slider_re.setRange(10, 50); slider_re.setValue(25)
slider_alpha = QSlider(Qt.Horizontal); slider_alpha.setRange(1, 50); slider_alpha.setValue(10)

layout.addWidget(QLabel("De (well depth)")); layout.addWidget(slider_de)
layout.addWidget(QLabel("Re (equilibrium distance)")); layout.addWidget(slider_re)
layout.addWidget(QLabel("alpha (width)")); layout.addWidget(slider_alpha)

fps_label = QLabel("FPS: --")
layout.addWidget(fps_label)
frame_count = [0]
last_time = [time.time()]

def update():
    De = slider_de.value() * 0.1
    Re = slider_re.value() * 0.1
    alpha = slider_alpha.value() * 0.3
    E = -De * (1 - np.exp(-alpha * (rv - Re)))**2
    curve.setData(rv, E)
    frame_count[0] += 1
    now = time.time()
    if now - last_time[0] > 1.0:
        fps_label.setText(f"FPS: {frame_count[0] / (now - last_time[0]):.1f}")
        frame_count[0] = 0
        last_time[0] = now

timer = QTimer()
timer.timeout.connect(update)
timer.start(16)

win.setWindowTitle("pyqtgraph H-bond Test")
win.resize(600, 500)
win.show()

if args.show == 0:
    QTimer.singleShot(3000, app.quit)
app.exec()
print("PASS: pyqtgraph ran successfully")
