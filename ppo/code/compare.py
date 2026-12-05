"""Gain = success(residual) - success(baseline) on the SAME states and seeds, with a
95% bootstrap CI that resamples init STATES (seeds reuse scenes, so trials aren't independent).
    python compare.py results/task04_baseline_heldout.csv results/task04_res_s0_heldout.csv"""
import csv, sys
import numpy as np

def load(path):
    d = {}
    for r in csv.DictReader(open(path)):
        d[(int(r["state_id"]), int(r["seed"]))] = int(r["success"])
    return d

base, res = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(base) & set(res))
if len(keys) < len(base) or len(keys) < len(res):
    print(f"warning: only {len(keys)} common (state, seed) pairs are compared")
states = sorted({k[0] for k in keys})
b = np.array([base[k] for k in keys]); r = np.array([res[k] for k in keys])
print(f"baseline {b.sum()}/{len(b)} = {100*b.mean():.1f}%   residual {r.sum()}/{len(r)} = {100*r.mean():.1f}%")
print(f"gain = {100*(r.mean()-b.mean()):+.1f} points")
by_state = {s: [(base[k], res[k]) for k in keys if k[0] == s] for s in states}
rng = np.random.default_rng(0); gains = []
for _ in range(10000):
    pick = rng.choice(states, len(states))
    pairs = [p for s in pick for p in by_state[s]]
    gains.append(np.mean([p[1] for p in pairs]) - np.mean([p[0] for p in pairs]))
lo, hi = np.percentile(gains, [2.5, 97.5])
print(f"95% CI (bootstrap over {len(states)} states): [{100*lo:+.1f}, {100*hi:+.1f}] points")
print("per state (baseline -> residual successes):")
for s in states:
    bb = sum(p[0] for p in by_state[s]); rr = sum(p[1] for p in by_state[s])
    print(f"  state {s:2d}: {bb}/{len(by_state[s])} -> {rr}/{len(by_state[s])}")
