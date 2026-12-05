"""Compare two result dirs seed by seed (old vs new run of the same checkpoint and scenes).  [OURS]
Prints per-seed counts and, per shared seed, how many scenes give the same success flag and the same step count."""
import argparse
import glob
import json
import os

p = argparse.ArgumentParser()
p.add_argument("--task", required=True)
p.add_argument("--old", required=True)
p.add_argument("--new", required=True)
a = p.parse_args()


def eps(d, s):
    r = json.load(open(os.path.join(d, f"seed{s}", "results.json")))
    return {e["trial"]: (bool(e["success"]), e["steps"]) for e in r["tasks"][a.task]["episodes"]}


seeds = sorted(int(os.path.basename(x)[4:]) for x in glob.glob(os.path.join(a.old, "seed*")))
same_all = True
for s in seeds:
    o, n = eps(a.old, s), eps(a.new, s)
    keys = sorted(set(o) & set(n))
    same_flag = sum(o[k][0] == n[k][0] for k in keys)
    same_both = sum(o[k] == n[k] for k in keys)
    same_all &= same_both == len(keys) == len(o) == len(n)
    print(f"seed {s}: old {sum(v[0] for v in o.values())}/{len(o)}, new {sum(v[0] for v in n.values())}/{len(n)}; "
          f"same success flag in {same_flag}/{len(keys)} scenes, same success and steps in {same_both}/{len(keys)}")
print("IDENTICAL (bit-reproducible)" if same_all else "NOT identical: the evaluation is not deterministic")
