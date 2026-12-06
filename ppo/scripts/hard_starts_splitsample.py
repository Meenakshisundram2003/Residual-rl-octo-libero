"""Section V.D, all 50 starts: hard/easy classification without selection bias.
Octo's 10 runs per start are split by run index. Even-numbered runs classify the start
(hard: Octo succeeds in <= 30% of them; easy: >= 80%). Odd-numbered runs give Octo's baseline rate.
PPO is scored on all 10 of its runs, which are independent of the classification."""
import numpy as np
from common import TASKS, episodes

for t, (name, run) in TASKS.items():
    b, r = episodes(t, None), episodes(t, run)
    seeds = sorted({k[1] for k in b})
    starts = sorted({k[0] for k in b})
    cls = [k for k in seeds if k % 2 == 0]
    ev = [k for k in seeds if k % 2 == 1]
    for label, test in [("hard", lambda x: x <= 0.3), ("easy", lambda x: x >= 0.8)]:
        S = [s for s in starts if test(np.mean([b[(s, k)] for k in cls]))]
        if not S:
            print(f"task {t} {label}: no starts")
            continue
        octo = 100 * np.mean([b[(s, k)] for s in S for k in ev])
        ppo = 100 * np.mean([r[(s, k)] for s in S for k in seeds])
        print(f"task {t} {label} (classified on even runs): {len(S)} starts | Octo on odd runs {octo:.1f}% | PPO {ppo:.1f}%")
