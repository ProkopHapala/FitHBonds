#!/usr/bin/env python3
"""Benchmark matplotlib interactive update speed for comparison."""
import sys, time, argparse
import numpy as np

parser = argparse.ArgumentParser(description='Benchmark matplotlib interactive update speed')
parser.add_argument('--show', type=int, default=1, help='1=show window (default), 0=headless auto-close after 3s')
args = parser.parse_args()
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import QApplication, QSlider, QVBoxLayout, QWidget
from PyQt5.QtCore import Qt, QTimer

app = QApplication(sys.argv)

rv = np.linspace(1.5, 5.0, 200)
fig, ax = plt.subplots(figsize=(6, 4))
line, = ax.plot(rv, np.zeros_like(rv), 'r-')
ax.set_xlabel('r [Å]'); ax.set_ylabel('E [kcal/mol]')
ax.set_title('matplotlib H-bond (standard redraw)')

win = QWidget()
layout = QVBoxLayout(win)
layout.addWidget(fig.canvas)
slider = QSlider(Qt.Horizontal); slider.setRange(1, 100); slider.setValue(30)
layout.addWidget(slider)

fps_text = ax.text(0.02, 0.98, 'FPS: --', transform=ax.transAxes, va='top')
frame_count = [0]
last_time = [time.time()]

def update():
    De = slider.value() * 0.1
    Re = 2.5
    alpha = 3.0
    E = -De * (1 - np.exp(-alpha * (rv - Re)))**2
    line.set_ydata(E)
    ax.relim(); ax.autoscale_view()
    fig.canvas.draw_idle()
    frame_count[0] += 1
    now = time.time()
    if now - last_time[0] > 1.0:
        fps_text.set_text(f"FPS: {frame_count[0] / (now - last_time[0]):.1f}")
        frame_count[0] = 0
        last_time[0] = now

timer = QTimer()
timer.timeout.connect(update)
timer.start(16)

win.setWindowTitle("matplotlib benchmark")
win.resize(650, 500)
win.show()

if args.show == 0:
    QTimer.singleShot(3000, app.quit)
app.exec()
print("PASS: matplotlib ran successfully")
