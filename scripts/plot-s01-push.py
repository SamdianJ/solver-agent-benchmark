"""Plot a completed S01 push batch. Usage: python scripts/plot-s01-push.py BATCH"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

batch = Path(sys.argv[1])
result = json.loads((batch / "push_comparison.json").read_text())
limit = result["protocol"]["critical_load_N"]
plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "DejaVu Sans"], "font.size": 10.5,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.unicode_minus": False})
fig, ((load, creep), (start, stop)) = plt.subplots(2, 2, figsize=(10, 6.7))
colors = {"stock": "#14647b", "gain400": "#c85a31", "quartic": "#7251a1"}
names = {"stock": "原版", "gain400": "仅调 kf", "quartic": "四次曲线"}
if "history" in result["metrics_paths"]:
    colors["history"] = "#1f7949"
    names["history"] = "切向历史"
for name, mpath in result["metrics_paths"].items():
    trial = (batch / mpath).parents[1]
    values = defaultdict(list)
    with (trial/"artifacts/work/output/push.csv").open() as stream:
        for r in csv.DictReader(stream):
            values[float(r["dt_s"])].append([float(r[k]) for k in ("t_s","command_N","x_m","vx_m_s","vy_m_s")])
    for dt, data in values.items():
        t, f, x, vx, vy = np.array(data).T
        if name == "stock" and dt == 0.0005:
            load.plot(t, f, color="#273c4c", lw=2)
            for k in [-limit, limit]:
                load.axhline(k, color="#99a9b1", ls=":", lw=1.2)
        style = dict(color=colors[name], ls="-" if dt == 0.0005 else "--", lw=1.75)
        hold = (t >= 0.5) & (t <= 1.5)
        creep.plot(t[hold] - 0.5, (x[hold] - x[hold][0]) * 1000, **style)
        loading = t <= 2.4
        start.plot(f[loading], vx[loading] * 1000, **style)
        dwell = (t >= 2.7) & (t <= 2.85)
        stop.plot(1000*(t[dwell]-2.7), np.maximum(1000*np.hypot(vx[dwell],vy[dwell]),0.01), **style)

load.set(title="完整推力程序", xlabel="时间 (s)", ylabel="质心水平推力 (N)", xlim=(0,7))
creep.set(title="正向半极限恒载下的漂移", xlabel="恒载时间 (s)", ylabel="相对恒载起点的位移 (mm)", xlim=(0,1))
start.set(title="正向加载的低速段", xlabel="水平推力 (N)", ylabel="滑块速度 (mm/s)", ylim=(-1,25), xlim=(0,1.2*limit))
start.axvline(limit, color="#7b878f", ls=":", lw=1.3)
for v in (1,20):
    start.axhline(v, color="#a0aab0", ls=":", lw=1)
stop.set(title="正向卸载后的重新停住", xlabel="推力归零后的时间 (ms)", ylabel="平面速率 (mm/s，对数)", xlim=(0,110), ylim=(0.05,500), yscale="log")
stop.set_yticks([0.1, 1, 10, 100], labels=["0.1", "1", "10", "100"])
stop.axhline(1, color="#7b878f", ls=":", lw=1.3)
for panel in (load,creep,start,stop):
    panel.grid(axis="y", color="#dce2e4", lw=0.65)
handles = [Line2D([0],[0],color=c,lw=2,label=names[k]) for k,c in colors.items()]
handles += [Line2D([0],[0],color="#384650",lw=1.4,ls=s,label=label) for s,label in (("-","0.50 ms"),("--","0.25 ms"))]
fig.legend(handles=handles,loc="upper center",ncol=len(handles),frameon=False)
fig.tight_layout(rect=(0,0,1,0.94),pad=1.5)
fig.savefig(batch/"push_response.png",dpi=160)
