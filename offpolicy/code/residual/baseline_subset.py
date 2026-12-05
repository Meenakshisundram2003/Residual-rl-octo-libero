"""Baseline (frozen Octo, no residual) success on the train / held-out scenes of split.json.  [OURS]

Uses the existing 50k evaluations runs/eval_step50000_execfull_seed{0,1,2}/results.json written by eval/libero_client.py,
whose results["tasks"][task]["episodes"][i] = {"trial": k, "success": bool, "steps": n} with trial = init-state index k
(libero_client.py:90-92, 118), so any subset of scenes can be scored.

Usage: python baseline_subset.py [--split residual/split.json] [--tasks 4,7,9] [--out residual/baseline_split.json]
"""
import argparse
import json
import os

import numpy as np

from split import DEFAULT_SPLIT, load_split

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "runs")
DEFAULT_RESULTS = [os.path.join(RUNS, f"eval_step50000_execfull_seed{s}", "results.json") for s in range(3)]


def per_scene_success(results_paths, task_id):
    """-> (n_seeds, 50) bool array of success per (seed, init state), plus the seeds."""
    rows, seeds = [], []
    for p in results_paths:
        r = json.load(open(p))
        eps = r["tasks"][str(task_id)]["episodes"]
        row = np.zeros(r["num_trials_per_task"], dtype=bool)
        for e in eps:
            row[e["trial"]] = e["success"]
        rows.append(row)
        seeds.append(r["seed"])
    return np.stack(rows), seeds


def subset_stats(S, idx):
    sub = S[:, idx]
    per_seed = sub.mean(1)
    return dict(n_scenes=len(idx), per_seed_successes=sub.sum(1).tolist(), per_seed_rate=per_seed.tolist(),
                mean_rate=float(sub.mean()), std_over_seeds=float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0,
                per_scene_rate={int(i): float(S[:, i].mean()) for i in idx})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default=DEFAULT_SPLIT)
    p.add_argument("--tasks", default="4,7,9")
    p.add_argument("--results", default=",".join(DEFAULT_RESULTS))
    p.add_argument("--out", default=os.path.join(HERE, "baseline_split.json"))
    a = p.parse_args()
    split = load_split(a.split)
    paths = a.results.split(",")
    out = {"split": split["path"], "split_generated": split["generated"], "results": paths, "tasks": {}}
    for t in [int(x) for x in a.tasks.split(",")]:
        S, seeds = per_scene_success(paths, t)
        e = split["tasks"][str(t)]
        out["tasks"][str(t)] = {"seeds": seeds, "all50": subset_stats(S, list(range(S.shape[1]))),
                                "train": subset_stats(S, e["train"]), "heldout": subset_stats(S, e["heldout"])}
        for name in ("all50", "train", "heldout"):
            s = out["tasks"][str(t)][name]
            print(f"task {t} {name:8s} ({s['n_scenes']:2d} scenes): per-seed {s['per_seed_successes']} "
                  f"-> mean {100 * s['mean_rate']:.1f}%  (sd over seeds {100 * s['std_over_seeds']:.1f}%)")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
