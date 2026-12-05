#!/bin/bash
# FINAL evaluation of a trained residual on LIBERO-Spatial held-out (and optionally training) scenes.  [OURS]
# Uses the ORIGINAL eval_residual.py + vec_env.py + octo_batch_server.py (refuses to run without the backlog-128 fix).
# Deterministic residual, 3 seeds, every scene of the set once per seed; results.json per seed (baseline format) + summary.
#   sbatch --export=ALL,TASK=9 residual/eval_final.sbatch                 # 15 held-out scenes x 3 seeds
#   sbatch --export=ALL,TASK=9,SCENES=both residual/eval_final.sbatch     # held-out + the 35 training scenes
#   sbatch --export=ALL,TASK=9,SEEDS=10 residual/eval_final.sbatch        # 10 seeds (0..9); paired zero-residual baseline
#   optional: SCENES=heldout|train|both  SEEDS=<count N -> seeds 0..N-1>  NUM_ENVS=8  OUT=<dir>
#             BASELINE=old (baseline_split.json, the 3 original Octo evals; default for seeds 0,1,2)
#                      zero (zero residual = plain Octo, same scenes + seeds + pipeline; default otherwise)
#             (sbatch --export splits on commas, so a list like SEEDS=0,1,2 only works as a plain environment variable)
#             refuses to write into an OUT that already holds results (OVERWRITE=1 to allow)
#             CKPT=<run>/ckpt/latest.pt (default: runs/task<TASK>_seed0/ckpt/latest.pt)
# Output: $OUT/{heldout,train}/seed{0,1,2}/results.json, summary.json; $OUT/comparison.txt (vs the Octo baseline on the
# same scenes, compare_to_baseline.py + baseline json). Default OUT: residual/eval_final/task<TASK> for 3 seeds, else
# residual/eval_final_<N>seeds/task<TASK>; zero-residual baseline in $OUT/baseline_zero/<set>/seed*/.
#SBATCH -J resfit_eval
#SBATCH -A grp_xzhe1
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 0-01:30
#SBATCH -o /scratch/mganapa3/octo_libero/residual/logs/%x_%j.out

set -eo pipefail
TASK=${TASK:?set TASK, e.g. --export=ALL,TASK=9}
SCENES=${SCENES:-heldout}; SEEDS=${SEEDS:-0,1,2}; NUM_ENVS=${NUM_ENVS:-8}
expand() { if [[ "$1" =~ ^[0-9]+$ ]]; then seq -s, 0 $(( $1 - 1 )); else echo "$1"; fi; }   # a count N -> 0,1,..,N-1
SEEDS=$(expand "$SEEDS"); [ -n "$SEEDS" ] || { echo "bad SEEDS"; exit 1; }; NSEED=$(echo "$SEEDS" | tr ',' '\n' | wc -l)
BASELINE=${BASELINE:-$([ "$SEEDS" = 0,1,2 ] && echo old || echo zero)}
REPO=/scratch/mganapa3/octo_libero; RES=$REPO/residual
CKPT=${CKPT:-$RES/runs/task${TASK}_seed0/ckpt/latest.pt}
OUT=${OUT:-$([ "$SEEDS" = 0,1,2 ] && echo $RES/eval_final || echo $RES/eval_final_${NSEED}seeds)/task${TASK}}
OCTO_CKPT=/scratch/mganapa3/octo_runs/libero_spatial_octo_small; STEP=50000
case "$SCENES" in heldout) SETS="heldout" ;; train) SETS="train" ;; both) SETS="heldout train" ;; *) echo "bad SCENES=$SCENES"; exit 1 ;; esac
grep -q "backlog=128" $RES/vec_env.py && grep -q "backlog=128" $RES/octo_batch_server.py || { echo "originals lack the backlog-128 fix"; exit 1; }
[ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 1; }
PORT=$((20000 + RANDOM % 20000))
export OCTO_LIBERO_AUTHKEY=octo-libero-$RANDOM$RANDOM RESFIT_AUTHKEY=resfit-$RANDOM$RANDOM
for D in heldout train baseline_zero; do   # never mix with / overwrite earlier results (heldout/train: only if in this run's sets)
  if [ -e "$OUT/$D" ] && [[ " $SETS baseline_zero " == *" $D "* ]] && [ "${OVERWRITE:-0}" != 1 ]; then
    echo "$OUT/$D already exists; refusing (OVERWRITE=1 to allow)"; exit 1
  fi
done
mkdir -p $OUT $RES/logs
LOG=$OUT/server_${SLURM_JOB_ID:-local}.log
source /scratch/mganapa3/setup_log/env.sh
echo "eval_final task $TASK scenes $SCENES seeds $SEEDS ckpt $CKPT on $(hostname) at $(date) -> $OUT"

# guard: the checkpoint's split must be the current split.json's (same scenes the baseline numbers use)
( conda activate /scratch/mganapa3/envs/resfit && python - "$CKPT" "$TASK" "$RES/split.json" <<'EOF'
import json, sys, torch
ck, t, sp = sys.argv[1:]
d = torch.load(ck, map_location="cpu", weights_only=False)
s = json.load(open(sp))["tasks"][t]
assert s["train"] == d["split"]["train"] and s["heldout"] == d["split"]["heldout"], "checkpoint split != split.json"
print(f"[eval_final] {ck}: global_step {d['global_step']}, split matches split.json ({len(s['heldout'])} held-out, {len(s['train'])} train scenes)")
EOF
) || { echo "checkpoint split check failed"; exit 1; }

# Octo server (octo env), one batch slot per eval worker
( conda activate /scratch/mganapa3/envs/octo && source $REPO/env_train.sh && \
  exec python $RES/octo_batch_server.py --checkpoint_dir $OCTO_CKPT --step $STEP --seed 0 --port $PORT --max_batch $NUM_ENVS ) > $LOG 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 225); do
  grep -q READY $LOG && break
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -30 $LOG; exit 1; }
  sleep 4
done
grep -q READY $LOG || { echo "server not READY after 15 min"; tail -30 $LOG; exit 1; }

conda activate /scratch/mganapa3/envs/resfit
cd $RES
for S in $SETS; do
  T0=$(date +%s)
  python eval_residual.py --task_id $TASK --octo_port $PORT --ckpt "$CKPT" --scenes $S --seeds $SEEDS \
    --num_envs $NUM_ENVS --out_dir $OUT/$S
  echo "[eval_final] $S done in $(( $(date +%s) - T0 )) s"
done
BASE_JSON=$RES/baseline_split.json
if [ "$BASELINE" = zero ]; then   # baseline = zero residual on the SAME scenes and seeds, same pipeline
  for S in $SETS; do
    T0=$(date +%s)
    python eval_residual.py --task_id $TASK --octo_port $PORT --zero_residual --scenes $S --seeds $SEEDS \
      --num_envs $NUM_ENVS --out_dir $OUT/baseline_zero/$S
    echo "[eval_final] baseline $S done in $(( $(date +%s) - T0 )) s"
  done
  python make_baseline_json.py --task $TASK --zero_dir $OUT/baseline_zero --out $OUT/baseline.json
  BASE_JSON=$OUT/baseline.json
fi
python compare_to_baseline.py --task $TASK --out_dir $OUT --baseline $BASE_JSON | tee $OUT/comparison.txt
OLD=$RES/eval_final/task$TASK/heldout   # earlier 3-seed run: do the shared seeds reproduce?
if [ -d $OLD ] && [ -d $OUT/heldout ] && [ "$OUT" != "$RES/eval_final/task$TASK" ]; then
  python check_repro.py --task $TASK --old $OLD --new $OUT/heldout | tee $OUT/repro_check.txt
fi
echo "eval_final finished at $(date)"
