"""Section V.D hard/easy-start numbers for PPO on all 50 starts.
Hard start: Octo succeeds in <= 3 of 10 runs. Easy start: Octo succeeds in >= 8 of 10 runs.
(The held-out hard-start figures in V.D -- e.g. task 4: 8% -> 53% PPO, 90% off-policy -- use the teammate's
per-start 3-way data and classification; they are produced by the teammate's per_start_3way script.)"""
from common import TASKS, episodes, per_start

for t, (name, run) in TASKS.items():
    b, r = per_start(episodes(t, None)), per_start(episodes(t, run))
    for label, keep in [("hard (Octo <= 3/10)", lambda x: x <= 3), ("easy (Octo >= 8/10)", lambda x: x >= 8)]:
        S = [s for s in b if keep(b[s])]
        n = 10 * len(S)
        kb, kr = sum(b[s] for s in S), sum(r[s] for s in S)
        print(f"task {t} {label}: {len(S)} starts | Octo {kb}/{n} = {100 * kb / n:.1f}% | PPO {kr}/{n} = {100 * kr / n:.1f}%")
