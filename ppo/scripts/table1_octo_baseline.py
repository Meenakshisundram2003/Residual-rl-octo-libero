"""Table I: fine-tuned Octo-Small (step 50k) success per LIBERO-Spatial task, pooled over 3 eval seeds x 50 trials.
Input: results/octo_finetune_baseline/eval_step50000_seed{0,1,2}.json (teammate's eval harness output)."""
import json
from common import RES

runs = [json.load(open(RES / "octo_finetune_baseline" / f"eval_step50000_seed{s}.json")) for s in range(3)]
print("Task | successes/trials | success %")
for t in sorted(runs[0]["tasks"], key=int):
    k = sum(r["tasks"][t]["successes"] for r in runs)
    n = sum(r["tasks"][t]["trials"] for r in runs)
    print(f"{t:>4} | {k:>3}/{n} | {100 * k / n:.1f}")
k = sum(r["overall_successes"] for r in runs); n = sum(r["overall_trials"] for r in runs)
print(f"all  | {k}/{n} | {100 * k / n:.1f}")
