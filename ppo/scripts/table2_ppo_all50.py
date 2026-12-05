"""Table II: PPO residual vs matched Octo on all 50 LIBERO start positions x 10 runs (final checkpoints).
Also prints the task 7 alpha = 0.1 run quoted in the text (66.2%)."""
from common import TASKS, EXTRA_RUNS, episodes, compare

print("Task | run | Octo | +PPO | gain [95% CI]")
for t, (name, run) in TASKS.items():
    base = episodes(t, None)
    for r in [run] + EXTRA_RUNS.get(t, []):
        c = compare(base, episodes(t, r))
        print(f"{t} {name} | {r} | {c['octo']:.1f} | {c['ppo']:.1f} | {c['gain']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"
              f"  ({c['n_starts']} starts, {c['n_episodes']} episodes each)")
