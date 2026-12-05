"""Table III (PPO part) and Fig. 4 PPO bars: PPO and matched Octo restricted to the 15 held-out starts of code/split.json.

The held-out Octo numbers (34.7 / 54.0 / 80.0) are NOT a separate run: they are the same 50-start x 10-run
baseline files, restricted to the held-out start ids. The PPO gain in Table III is measured against these.
The Octo column printed in Table III for tasks 9 and 7 (56.7 / 82.0) and all off-policy numbers come from the
teammate's own matched Octo + off-policy eval, which is not in this package."""
from common import TASKS, episodes, compare, heldout

print("Task | held-out starts | Octo (same baseline run) | PPO | gain [95% CI]")
for t, (name, run) in TASKS.items():
    c = compare(episodes(t, None), episodes(t, run), states=heldout(t))
    print(f"{t} {name} | {sorted(heldout(t))} | {c['octo']:.1f} | {c['ppo']:.1f} | "
          f"{c['gain']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]")
