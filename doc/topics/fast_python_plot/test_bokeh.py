#!/usr/bin/env python3
"""Test bokeh: interactive slider-driven energy plot (simulating H-bond fitting)."""
import sys, argparse
import numpy as np

parser = argparse.ArgumentParser(description='Test bokeh interactive H-bond plot')
parser.add_argument('--show', type=int, default=1, help='1=open in browser (default), 0=headless construction only')
args = parser.parse_args()

try:
    from bokeh.plotting import figure, show
    from bokeh.models import Slider, ColumnDataSource, CustomJS
    from bokeh.layouts import column
    print(f"bokeh version: {import_module('bokeh').__version__}" if False else "bokeh imported OK")
except ImportError as e:
    print(f"FAIL: Cannot import bokeh: {e}")
    sys.exit(1)

rv = np.linspace(1.5, 5.0, 200)
E0 = np.zeros_like(rv)
source = ColumnDataSource(data=dict(x=rv, y=E0))

p = figure(title="H-bond Energy Profile (Bokeh)", width=600, height=350,
           x_axis_label='r [Å]', y_axis_label='E [kcal/mol]')
p.line('x', 'y', source=source, line_width=2, color='red')

slider_de = Slider(title="De", start=0.1, end=10.0, value=3.0, step=0.1)
slider_re = Slider(title="Re", start=1.0, end=5.0, value=2.5, step=0.1)
slider_alpha = Slider(title="alpha", start=0.3, end=15.0, value=3.0, step=0.1)

callback = CustomJS(args=dict(source=source, sde=slider_de, sre=slider_re, salpha=slider_alpha), code="""
    const data = source.data;
    const x = data['x'];
    const y = data['y'];
    const De = sde.value;
    const Re = sre.value;
    const alpha = salpha.value;
    for (let i = 0; i < x.length; i++) {
        y[i] = -De * Math.pow(1 - Math.exp(-alpha * (x[i] - Re)), 2);
    }
    source.change.emit();
""")

slider_de.js_on_change('value', callback)
slider_re.js_on_change('value', callback)
slider_alpha.js_on_change('value', callback)

layout = column(p, slider_de, slider_re, slider_alpha)

print(f"Bokeh layout created with {len(layout.children)} children")
print(f"Figure has {len(p.renderers)} renderers")
print(f"Sliders: De={slider_de.value}, Re={slider_re.value}, alpha={slider_alpha.value}")
if args.show == 1:
    print("Opening in browser...")
    show(layout)
else:
    print("PASS: bokeh objects constructed successfully (headless)")
