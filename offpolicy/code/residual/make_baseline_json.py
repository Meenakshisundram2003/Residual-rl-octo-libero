"""Build a compare_to_baseline.py baseline json from zero-residual results (eval_residual.py --zero_residual).  [OURS]

held-out: per-scene / per-seed successes of ZERO_DIR/heldout/seed*/results.json (same seeds as the residual run, same
pipeline). Sets without a zero-residual run (e.g. train) are copied from baseline_split.json (3 original Octo evals).
"""
import argparse
import json
import os

import numpy as np

from compare_to_baseline import load_set

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--task", required=True)
p.add_argument("--zero_dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--old", default=os.path.join(HERE, "baseline_split.json"))
a = p.parse_args()
old = json.load(open(a.old))["tasks"][a.task]
out, src = {}, {}
for name in ("heldout", "train"):
    per_scene, per_seed, seeds = load_set(a.zero_dir, a.task, name)
    if not seeds:
        out[name], src[name] = old[name], "baseline_split.json (3 Octo evals)"
        continue
    n = len(per_scene)
    rates = [x / n for x in per_seed]
    out[name] = dict(n_scenes=n, per_seed_successes=per_seed, mean_rate=float(np.mean(rates)),
                     std_over_seeds=float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0,
                     per_scene_rate={str(k): float(np.mean(v)) for k, v in sorted(per_scene.items())})
    src[name] = f"zero residual, seeds {seeds}"
json.dump({"source": src, "tasks": {a.task: out}}, open(a.out, "w"), indent=1)
print(f"[baseline] {a.out}: {src}")
