"""Shared helpers for the table and figure scripts. Paths are relative to the package root."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
LOGS = ROOT / "logs"
SPLIT = json.load(open(ROOT / "code" / "split.json"))

# task -> (name, PPO run used in the report)
TASKS = {
    4: ("top drawer", "res_task04_a0.1_s0_rand"),
    9: ("wooden cabinet", "res_task09_a0.1_s0_rand"),
    7: ("stove", "res_task07_a0.05_s0_rand_pen"),  # final config: alpha 0.05 + residual penalty 0.005
}
EXTRA_RUNS = {7: ["res_task07_a0.1_s0_rand"]}  # task 7 alpha 0.1 run (66.2%), reported in the text


def episodes(task, run):
    """Per-episode eval results: {(state_id, run_index): success}. run=None -> matched Octo baseline."""
    name = f"results__task{task:02d}_baseline_all.csv" if run is None else f"results__task{task:02d}_{run}_all.csv"
    path = RES / f"task{task:02d}" / name
    return {(int(r["state_id"]), int(r["seed"])): int(r["success"]) for r in csv.DictReader(open(path))}


def heldout(task):
    return set(SPLIT["tasks"][str(task)]["heldout"])


def compare(base, res, states=None, n_boot=10000, seed=0):
    """Mean success (%) of base and res, gain, and 95% bootstrap CI over start positions.
    Same method as code/make_report.py (resample starts with replacement, rng seed 0)."""
    keys = sorted(k for k in set(base) & set(res) if states is None or k[0] in states)
    sts = sorted({k[0] for k in keys})
    by = {s: [(base[k], res[k]) for k in keys if k[0] == s] for s in sts}
    rng = np.random.default_rng(seed)
    g = []
    for _ in range(n_boot):
        pr = [x for s in rng.choice(sts, len(sts)) for x in by[s]]
        g.append(np.mean([x[1] for x in pr]) - np.mean([x[0] for x in pr]))
    b = np.mean([base[k] for k in keys]) * 100
    r = np.mean([res[k] for k in keys]) * 100
    lo, hi = np.percentile(g, [2.5, 97.5]) * 100
    return dict(n_starts=len(sts), n_episodes=len(keys), octo=b, ppo=r, gain=r - b, lo=lo, hi=hi)


def per_start(d):
    out = {}
    for (s, _), v in d.items():
        out[s] = out.get(s, 0) + v
    return out
