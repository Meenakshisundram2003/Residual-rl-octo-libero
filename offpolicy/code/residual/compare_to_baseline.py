"""Compare eval_residual.py results (results.json per seed) with the Octo baseline on the SAME scenes.  [OURS]

Baseline = baseline_split.json from baseline_subset.py (the 3 existing 50k Octo evals; per-scene success over 3 seeds).
Reports, per scene set (heldout / train):
  - residual and baseline successes per seed, mean rate, SD over seeds;
  - the difference and a two-proportion z-score (treats all episodes as independent: approximate);
  - a PAIRED scene-level comparison: for each scene, mean success over the 3 residual seeds minus over the 3 baseline seeds;
    mean difference with a 95 % bootstrap CI over scenes (2000 resamples) and a sign test.
  - if both sets are present: the train - held-out gap of the residual, next to the same gap of the baseline.
The 3-seed-per-scene baseline rate is itself noisy (0, 1/3, 2/3, 1), so the paired CI is the honest summary.

usage: python compare_to_baseline.py --task 9 --out_dir eval_final/task9 [--baseline baseline_split.json]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_set(out_dir, task, name):
    """-> dict scene -> list of successes over seeds, list of per-seed successes, seeds (None if absent)."""
    d = os.path.join(out_dir, name)
    seeds = sorted(int(x[4:]) for x in os.listdir(d) if x.startswith("seed") and x[4:].isdigit()) if os.path.isdir(d) else []
    per_scene, per_seed = {}, []
    for s in seeds:
        r = json.load(open(os.path.join(d, f"seed{s}", "results.json")))
        eps = r["tasks"][str(task)]["episodes"]
        per_seed.append(sum(e["success"] for e in eps))
        for e in eps:
            per_scene.setdefault(int(e["trial"]), []).append(int(e["success"]))
    return per_scene, per_seed, seeds


def report(task, name, per_scene, per_seed, seeds, base, rng):
    n = len(per_scene)
    n_ep = sum(len(v) for v in per_scene.values())
    rate = sum(sum(v) for v in per_scene.values()) / n_ep
    b_rate = base["mean_rate"]
    b_n = n * len(base["per_seed_successes"])
    print(f"\n[{name}] task {task}: {n} scenes x {len(seeds)} seeds")
    print(f"  residual: per-seed {per_seed} / {n} -> {100 * rate:.1f}% (SD over seeds {100 * np.std([p / n for p in per_seed], ddof=1) if len(per_seed) > 1 else 0:.1f}%)")
    print(f"  baseline: per-seed {base['per_seed_successes']} / {base['n_scenes']} -> {100 * b_rate:.1f}% (SD {100 * base['std_over_seeds']:.1f}%)")
    pooled = (rate * n_ep + b_rate * b_n) / (n_ep + b_n)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_ep + 1 / b_n))
    print(f"  difference {100 * (rate - b_rate):+.1f} points, z = {(rate - b_rate) / se:+.2f} (unpaired, {n_ep} vs {b_n} episodes)")
    scenes = sorted(per_scene)
    res = np.array([np.mean(per_scene[s]) for s in scenes])
    bas = np.array([base["per_scene_rate"][str(s)] if str(s) in base["per_scene_rate"] else base["per_scene_rate"][s]
                    for s in scenes])
    diff = res - bas
    boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
    better, worse = int((diff > 0).sum()), int((diff < 0).sum())
    print(f"  paired by scene: mean per-scene difference {100 * diff.mean():+.1f} points, 95% CI "
          f"[{100 * np.percentile(boot, 2.5):+.1f}, {100 * np.percentile(boot, 97.5):+.1f}] (bootstrap over {n} scenes); "
          f"scenes better/worse/equal {better}/{worse}/{len(diff) - better - worse}")
    print("  per scene (residual vs baseline success rate): " +
          ", ".join(f"{s}: {r:.2f} vs {b:.2f}" for s, r, b in zip(scenes, res, bas)))
    return rate, b_rate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--out_dir", required=True, help="dir holding heldout/ and/or train/ with seed*/results.json")
    p.add_argument("--baseline", default=os.path.join(HERE, "baseline_split.json"))
    a = p.parse_args()
    b = json.load(open(a.baseline))["tasks"][a.task]
    rng = np.random.default_rng(0)
    rates = {}
    for name in ("heldout", "train"):
        per_scene, per_seed, seeds = load_set(a.out_dir, a.task, name)
        if not seeds:
            continue
        rates[name] = report(a.task, name, per_scene, per_seed, seeds, b[name], rng)
    if len(rates) == 2:
        gap_r = rates["train"][0] - rates["heldout"][0]
        gap_b = rates["train"][1] - rates["heldout"][1]
        print(f"\n[gap] train - held-out: residual {100 * gap_r:+.1f} points, baseline {100 * gap_b:+.1f} points; "
              f"residual gap minus baseline gap {100 * (gap_r - gap_b):+.1f} (a positive value = more overfit to the training "
              f"scenes than the baseline's own scene-difficulty difference)")


if __name__ == "__main__":
    main()
