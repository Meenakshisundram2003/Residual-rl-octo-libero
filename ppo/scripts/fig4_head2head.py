"""Fig. 4 / head2head.pdf: Octo vs PPO residual vs off-policy residual on the 15 held-out starts per task.

PPO bars are computed here from the results files (held-out starts of code/split.json).
Octo and off-policy bars are the teammate's held-out numbers (his matched Octo + off-policy eval, not in this
package), entered as constants exactly as in the report. Note: for tasks 9 and 7 the Octo bar (56.7, 82.0) is the
teammate's matched Octo; the PPO run's own matched Octo on the same starts is 54.0 and 80.0 (see table3_ppo_heldout.py)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, TASKS, episodes, heldout

order = [4, 9, 7]
labels = ["Task 4\ntop drawer", "Task 9\nwooden cabinet", "Task 7\nstove"]
OCTO_TEAMMATE = [34.7, 56.7, 82.0]      # teammate's matched Octo on held-out starts
OFFPOLICY_TEAMMATE = [89.3, 81.3, 86.7]  # teammate's off-policy residual on held-out starts

ppo = []
for t in order:
    d = {k: v for k, v in episodes(t, TASKS[t][1]).items() if k[0] in heldout(t)}
    ppo.append(round(100 * sum(d.values()) / len(d), 1))
print("PPO held-out:", ppo)  # expected [52.0, 63.3, 78.7]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.45, 2.2))
x = np.arange(3); w = 0.26
series = [("Octo baseline", OCTO_TEAMMATE, "#2a78d6"), ("PPO residual", ppo, "#eb6834"),
          ("Off-policy residual", OFFPOLICY_TEAMMATE, "#8c1d40")]
for i, (lab, vals, col) in enumerate(series):
    bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=col, label=lab)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0, 100); ax.set_ylabel("Success (%)")
ax.yaxis.grid(True, color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.55, 1.06))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "figures" / f"head2head_regenerated.{ext}", dpi=300, bbox_inches="tight")
print("wrote figures/head2head_regenerated.{pdf,png}")
