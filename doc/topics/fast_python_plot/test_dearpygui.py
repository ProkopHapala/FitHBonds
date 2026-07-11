#!/usr/bin/env python3
"""Test dearpygui: interactive slider-driven energy plot (simulating H-bond fitting)."""
import sys, time, threading, argparse
import numpy as np

parser = argparse.ArgumentParser(description='Test dearpygui interactive H-bond plot')
parser.add_argument('--show', type=int, default=1, help='1=show window (default), 0=headless auto-close after 3s')
args = parser.parse_args()

try:
    import dearpygui.dearpygui as dpg
    print("dearpygui imported OK")
except ImportError as e:
    print(f"FAIL: Cannot import dearpygui: {e}")
    sys.exit(1)

dpg.create_context()
dpg.create_viewport(title="Dear PyGui H-bond Test", width=700, height=550)

rv = np.linspace(1.5, 5.0, 200)
series = [None]  # filled after plot creation

def update():
    De = dpg.get_value("de")
    Re = dpg.get_value("re")
    alpha = dpg.get_value("alpha")
    E = -De * (1 - np.exp(-alpha * (rv - Re)))**2
    dpg.set_value(series[0], [rv.tolist(), E.tolist()])

with dpg.window(label="H-bond Energy", width=700, height=550, tag="main"):
    with dpg.plot(label="Energy Profile", height=-300, width=-1):
        dpg.add_plot_axis(dpg.mvXAxis, label="r [Å]")
        y_axis = dpg.add_plot_axis(dpg.mvYAxis, label="E [kcal/mol]")
        series[0] = dpg.add_line_series(rv.tolist(), np.zeros_like(rv).tolist(), parent=y_axis)

    dpg.add_slider_float(label="De", default_value=3.0, min_value=0.1, max_value=10.0, tag="de", callback=update)
    dpg.add_slider_float(label="Re", default_value=2.5, min_value=1.0, max_value=5.0, tag="re", callback=update)
    dpg.add_slider_float(label="alpha", default_value=3.0, min_value=0.3, max_value=15.0, tag="alpha", callback=update)

# Initial plot update with default values
update()

dpg.setup_dearpygui()
dpg.show_viewport()

if args.show == 0:
    def close_after():
        time.sleep(3)
        dpg.stop_dearpygui()
    threading.Thread(target=close_after, daemon=True).start()

dpg.start_dearpygui()
print("PASS: dearpygui ran successfully")
