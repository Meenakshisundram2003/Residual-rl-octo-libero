"""Fixed train / held-out split of the 50 LIBERO init states per task. Commit split.json
so both teammates use the same one.   python make_split.py --n_heldout 15"""
import argparse, json
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--n_heldout", type=int, default=15)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="split.json")
a = p.parse_args()
rng = np.random.default_rng(a.seed)
tasks = {}
for t in range(10):
    perm = rng.permutation(50).tolist()
    tasks[str(t)] = {"train": sorted(perm[a.n_heldout:]), "heldout": sorted(perm[:a.n_heldout])}
json.dump({"seed": a.seed, "n_heldout": a.n_heldout, "tasks": tasks}, open(a.out, "w"), indent=1)
print(f"wrote {a.out}: {50 - a.n_heldout} train / {a.n_heldout} held-out per task")
