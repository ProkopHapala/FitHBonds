#!/usr/bin/env python3
"""Test plotly: interactive slider-driven energy plot (simulating H-bond fitting)."""
import sys, argparse
import numpy as np

parser = argparse.ArgumentParser(description='Test plotly interactive H-bond plot')
parser.add_argument('--show', type=int, default=1, help='1=open in browser (default), 0=headless construction only')
args = parser.parse_args()

try:
    import plotly
    import plotly.graph_objects as go
    print(f"plotly version: {plotly.__version__}")
except ImportError as e:
    print(f"FAIL: Cannot import plotly: {e}")
    sys.exit(1)

rv = np.linspace(1.5, 5.0, 200)
E = -3.0 * (1 - np.exp(-3.0 * (rv - 2.5)))**2

fig = go.Figure()
fig.add_trace(go.Scatter(x=rv, y=E, mode='lines', name='E(r)', line=dict(color='red', width=2)))

# Create sliders for De, Re, alpha
sliders = [dict(
    active=3,
    currentvalue=dict(prefix="De = "),
    steps=[dict(label=f"{v:.1f}", method="restyle",
                args=[{"y": [-v * (1 - np.exp(-3.0 * (rv - 2.5)))**2]}])
           for v in np.arange(0.5, 10.0, 0.5)]
)]

fig.update_layout(
    title="H-bond Energy Profile (Plotly)",
    xaxis_title="r [Å]",
    yaxis_title="E [kcal/mol]",
    sliders=sliders,
    width=600, height=400
)

print(f"Plotly figure created with {len(fig.data)} traces and {len(fig.layout.sliders)} slider(s)")
print(f"Data points: {len(rv)}")
if args.show == 1:
    print("Opening in browser...")
    fig.show()
else:
    print("PASS: plotly objects constructed successfully (headless)")
