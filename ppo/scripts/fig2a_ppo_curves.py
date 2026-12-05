"""Fig. 2(a) / ppo_curves.png: PPO training success (20-update moving average, random layouts) per task,
with the matched Octo baseline (all 50 starts) and the final PPO test result (all 50 starts) as a dot.
The baseline/test values are computed from the results files, not hard-coded."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, LOGS, TASKS, episodes

BASE, RESC, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def curve(path, k=20):
    rows = list(csv.DictReader(open(path)))
    ep = np.array([float(r["episodes"]) for r in rows])
    sr = np.array([float(r["succ_rate"]) for r in rows])
    return ep[k - 1:], np.convolve(sr, np.ones(k) / k, mode="valid") * 100


def mean(d):
    return 100 * sum(d.values()) / len(d)


order = [4, 9, 7]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
for ax, t in zip(axs, order):
    name, run = TASKS[t]
    e, s = curve(LOGS / f"task{t:02d}" / f"runs__{run}__train_log.csv")
    base, test = mean(episodes(t, None)), mean(episodes(t, run))
    ax.plot(e, s, color=RESC, lw=1.8, label="training success (random layouts)")
    ax.axhline(base, color=BASE, ls=":", lw=1.8, label="Octo baseline")
    ax.plot([e[-1] * 1.03], [test], "o", color=RESC, ms=7, mec="white", mew=1.5, label="PPO residual")
    ax.annotate(f"{test:.1f}%", (e[-1] * 1.03, test), xytext=(-6, 7), textcoords="offset points", ha="right", fontsize=9)
    ax.set_title(f"Task {t}: {name}", fontsize=11, loc="left", color=INK)
    ax.set_ylim(0, 100); ax.set_xlabel("Training episodes"); ax.grid(axis="x", visible=False)
axs[0].set_ylabel("Success (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()
out = ROOT / "figures" / "ppo_curves_regenerated.png"
fig.savefig(out)
print("wrote", out)
