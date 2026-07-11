#!/usr/bin/env python3
"""Test pyqtgraph imshow + slider (simulating H-bond energy surface like NonBondFitting.plot_energy_panels)."""
import sys, os, time, argparse
import numpy as np

parser = argparse.ArgumentParser(description='Test pyqtgraph imshow H-bond energy surface')
parser.add_argument('--show', type=int, default=1, help='1=show window (default), 0=headless auto-close after 3s')
args = parser.parse_args()

os.environ['PYQTGRAPH_QT_LIB'] = 'PyQt5'
import pyqtgraph as pg
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QSlider, QLabel, QHBoxLayout
from PyQt5.QtCore import Qt, QTimer

app = QApplication(sys.argv)
win = QMainWindow()
central = QWidget()
win.setCentralWidget(central)
layout = QVBoxLayout(central)

# Create 3 ImageItems side by side (like plot_energy_panels: Ref, Model, Diff)
gfx = pg.GraphicsLayoutWidget()
layout.addWidget(gfx)

rv = np.linspace(1.5, 5.0, 100)
av = np.linspace(0, 180, 90)
RR, AA = np.meshgrid(rv, av, indexing='ij')

def morse_surf(De, Re, alpha, ang_scale=1.0):
    radial = -De * (1 - np.exp(-alpha * (RR - Re)))**2
    angular = 1.0 + ang_scale * np.cos(np.radians(AA))
    return radial * angular

Vref = morse_surf(5.0, 2.5, 3.0, 0.3)

# Diverging colormap (bwr-like) shared by all 3 panels
cmap = pg.colormap.get('bwr', source='matplotlib')
vlim = max(abs(Vref.min()), abs(Vref.max()))

# Three plots stacked vertically (like plot_energy_panels: Ref, Model, Diff)
p1 = gfx.addPlot(title="Reference")
img1 = pg.ImageItem(image=np.fliplr(Vref.T), colormap=cmap)
p1.addItem(img1)
img1.setLevels([-vlim, vlim])
p1.setLabel('bottom', 'r [Å]'); p1.setLabel('left', 'θ [°]')
# Set axis scale to show real r and angle values
p1.getAxis('bottom').setRange(rv[0], rv[-1])
p1.getAxis('left').setRange(av[0], av[-1])

gfx.nextRow()
p2 = gfx.addPlot(title="Model")
img2 = pg.ImageItem(colormap=cmap)
p2.addItem(img2)
img2.setLevels([-vlim, vlim])
p2.setLabel('bottom', 'r [Å]'); p2.setLabel('left', 'θ [°]')
p2.getAxis('bottom').setRange(rv[0], rv[-1])
p2.getAxis('left').setRange(av[0], av[-1])

gfx.nextRow()
p3 = gfx.addPlot(title="Difference")
img3 = pg.ImageItem(colormap=cmap)
p3.addItem(img3)
img3.setLevels([-vlim, vlim])
p3.setLabel('bottom', 'r [Å]'); p3.setLabel('left', 'θ [°]')
p3.getAxis('bottom').setRange(rv[0], rv[-1])
p3.getAxis('left').setRange(av[0], av[-1])

# Sliders
ctrl = QHBoxLayout()
slider_de = QSlider(Qt.Horizontal); slider_de.setRange(1, 100); slider_de.setValue(50)
slider_re = QSlider(Qt.Horizontal); slider_re.setRange(10, 50); slider_re.setValue(25)
slider_alpha = QSlider(Qt.Horizontal); slider_alpha.setRange(1, 50); slider_alpha.setValue(10)
ctrl.addWidget(QLabel("De")); ctrl.addWidget(slider_de)
ctrl.addWidget(QLabel("Re")); ctrl.addWidget(slider_re)
ctrl.addWidget(QLabel("alpha")); ctrl.addWidget(slider_alpha)
layout.addLayout(ctrl)

fps_label = QLabel("FPS: --")
layout.addWidget(fps_label)
frame_count = [0]
last_time = [time.time()]

def update():
    De = slider_de.value() * 0.1
    Re = slider_re.value() * 0.1
    alpha = slider_alpha.value() * 0.3
    Vmod = morse_surf(De, Re, alpha, 0.3)
    Vdif = Vref - Vmod
    img2.setImage(np.fliplr(Vmod.T))
    img3.setImage(np.fliplr(Vdif.T))
    frame_count[0] += 1
    now = time.time()
    if now - last_time[0] > 1.0:
        fps_label.setText(f"FPS: {frame_count[0] / (now - last_time[0]):.1f}")
        frame_count[0] = 0
        last_time[0] = now

timer = QTimer()
timer.timeout.connect(update)
timer.start(16)

win.setWindowTitle("pyqtgraph Imshow Test (H-bond energy surface)")
win.resize(800, 700)
win.show()

if args.show == 0:
    QTimer.singleShot(3000, app.quit)
app.exec()
print("PASS: pyqtgraph imshow + 3-panel + sliders ran successfully")
