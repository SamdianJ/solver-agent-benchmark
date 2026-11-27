"""Plot a completed S01 trial. Usage: python plot-s01.py TRIAL_DIR OUTPUT.png"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

trial, output = map(Path, sys.argv[1:])
setup = json.loads((trial / "verifier/metrics.json").read_text())["setup"]
traces = defaultdict(list)
with (trial / "artifacts/work/output/trajectory.csv").open() as stream:
    for row in csv.DictReader(stream):
        key = (row["scene"], float(row["dt_s"]))
        traces[key].append([float(row[k]) for k in ("t_s", "x_m", "z_m")])

plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.unicode_minus": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
angle = math.radians(setup["incline_deg"])
v0, a = setup["initial_horizontal_speed_m_s"], setup["mu"] * setup["gravity_m_s2"]
for dt, color, style in zip(setup["dt_s"], ["#176378", "#c56229"], ["-", "--"]):
    label = f"Δt = {dt * 1000:g} ms"
    ti, xi, zi = np.asarray(traces["incline", dt]).T
    drift = (xi - xi[0]) * math.cos(angle) - (zi - zi[0]) * math.sin(angle)
    ax.plot(ti, drift * 1000, style, color=color, linewidth=2, label=label)
    th, xh, _ = np.asarray(traces["horizontal", dt]).T
    phase = np.minimum(th, v0 / a)
    ideal = v0 * phase - 0.5 * a * phase**2
    bx.plot(th, ((xh - xh[0]) - ideal) * 1000, style, color=color, linewidth=2, label=label)
ax.set(title="10° 斜面静置", xlabel="接触沉降后的时间 (s)", ylabel="沿坡向下位移 (mm)", xlim=(0, 2))
bx.set(title="水平滑块减速至停止", xlabel="给定初速度后的时间 (s)", ylabel="实测位移减去理想库仑位移 (mm)", xlim=(0, 0.70))
for panel in (ax, bx):
    panel.axhline(0, color="#7b8489", linewidth=0.9)
    panel.grid(axis="y", color="#dce2e4", linewidth=0.7)
    panel.legend(frameon=False, loc="best")
fig.savefig(output, dpi=175, bbox_inches="tight")
