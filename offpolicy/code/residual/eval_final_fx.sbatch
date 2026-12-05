#!/bin/bash
# [FX VARIANT, task 4] Copy of eval_final.sbatch that uses eval_residual_fx.py + vec_env_fx.py + octo_batch_server_fx.py and the
# fx checkpoint: the residual's 123-d state contains PRIVILEGED fixture state (top-drawer slide + cabinet base xyz) that Octo
# and the task-7/9 residuals do not have (disclose this with every task-4 number).  [OURS]
# Two separate jobs (any order, may run at the same time):
#   sbatch --export=ALL,TASK=4,SCENES=heldout,SEEDS=10 residual/eval_final_fx.sbatch   # 15 held-out scenes x seeds 0..9
#   sbatch --export=ALL,TASK=4,SCENES=train,SEEDS=3 residual/eval_final_fx.sbatch      # 35 train scenes x seeds 0..2 (old protocol)
# heldout: residual + baseline (zero residual = plain Octo) on the same scenes, seeds and pipeline -> $OUT/comparison.txt.
# train:   old protocol of eval_final/task{7,9}: 3 seeds, baseline_split.json (3 original Octo evals). Whichever job ends last also
#          compares train with held-out seeds 0-2 in $OUT/old_protocol_3seeds/comparison.txt (same definition of the gap).
#   optional: NUM_ENVS=8  OUT=<dir>  CKPT=<run>/final.pt;  refuses to write over existing results (OVERWRITE=1 to allow)
# Output (default OUT eval_final_10seeds/task4): $OUT/heldout/seed*/results.json, $OUT/baseline_zero/heldout/seed*/,
# $OUT/comparison.txt; $OUT/old_protocol_3seeds/{train/seed0-2, heldout/seed0-2 (links to ../heldout), comparison.txt}.
#SBATCH -J resfit_eval_fx
#SBATCH -A grp_xzhe1
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 0-01:30
#SBATCH -o /scratch/mganapa3/octo_libero/residual/logs/%x_%j.out

set -eo pipefail
TASK=${TASK:-4}
SCENES=${SCENES:?set SCENES=heldout or SCENES=train}; SEEDS=${SEEDS:-$([ "$SCENES" = train ] && echo 3 || echo 10)}; NUM_ENVS=${NUM_ENVS:-8}
expand() { if [[ "$1" =~ ^[0-9]+$ ]]; then seq -s, 0 $(( $1 - 1 )); else echo "$1"; fi; }   # a count N -> 0,1,..,N-1
SEEDS=$(expand "$SEEDS"); [ -n "$SEEDS" ] || { echo "bad SEEDS"; exit 1; }; NSEED=$(echo "$SEEDS" | tr ',' '\n' | wc -l)
[[ "$SEEDS" =~ ^0,1,2(,|$) ]] || { echo "SEEDS must contain seeds 0,1,2"; exit 1; }
[ "$SCENES" != train ] || [ "$SEEDS" = 0,1,2 ] || { echo "SCENES=train is always the old protocol: use SEEDS=3"; exit 1; }
REPO=/scratch/mganapa3/octo_libero; RES=$REPO/residual
CKPT=${CKPT:-$RES/runs/task${TASK}_fx_seed0/final.pt}
OUT=${OUT:-$RES/eval_final_$([ "$SCENES" = train ] && echo 10 || echo $NSEED)seeds/task${TASK}}; P=$OUT/old_protocol_3seeds
OCTO_CKPT=/scratch/mganapa3/octo_runs/libero_spatial_octo_small; STEP=50000
case "$SCENES" in heldout|train) ;; *) echo "bad SCENES=$SCENES"; exit 1 ;; esac
grep -q "backlog=128" $RES/vec_env_fx.py && grep -q "backlog=128" $RES/octo_batch_server_fx.py || { echo "fx files lack the backlog-128 fix"; exit 1; }
[ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 1; }
PORT=$((20000 + RANDOM % 20000))
export OCTO_LIBERO_AUTHKEY=octo-libero-$RANDOM$RANDOM RESFIT_AUTHKEY=resfit-$RANDOM$RANDOM
for D in $([ "$SCENES" = train ] && echo old_protocol_3seeds/train || echo heldout baseline_zero); do   # never mix with / overwrite earlier results
  if [ -e "$OUT/$D" ] && [ "${OVERWRITE:-0}" != 1 ]; then echo "$OUT/$D already exists; refusing (OVERWRITE=1 to allow)"; exit 1; fi
done
mkdir -p $OUT $RES/logs
LOG=$OUT/server_${SLURM_JOB_ID:-local}.log
source /scratch/mganapa3/setup_log/env.sh
echo "eval_final_fx task $TASK scenes $SCENES seeds $SEEDS ckpt $CKPT on $(hostname) at $(date) -> $OUT"

# guard: the checkpoint's split must be the current split.json's (same scenes the baseline numbers use)
( conda activate /scratch/mganapa3/envs/resfit && python - "$CKPT" "$TASK" "$RES/split.json" <<'EOF'
import json, sys, torch
ck, t, sp = sys.argv[1:]
d = torch.load(ck, map_location="cpu", weights_only=False)
s = json.load(open(sp))["tasks"][t]
assert s["train"] == d["split"]["train"] and s["heldout"] == d["split"]["heldout"], "checkpoint split != split.json"
oc = d["obs_config"]
assert oc["fixture_state"] and oc["state_dim"] == 123, f"not a 123-d fx checkpoint: {oc}"
print(f"[eval_final] {ck}: global_step {d['global_step']}, obs {oc['state_dim']}-d with fixture state, split matches split.json ({len(s['heldout'])} held-out, {len(s['train'])} train scenes)")
EOF
) || { echo "checkpoint split check failed"; exit 1; }

# Octo server (octo env), one batch slot per eval worker
( conda activate /scratch/mganapa3/envs/octo && source $REPO/env_train.sh && \
  exec python $RES/octo_batch_server_fx.py --checkpoint_dir $OCTO_CKPT --step $STEP --seed 0 --port $PORT --max_batch $NUM_ENVS ) > $LOG 2>&1 &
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
run() {  # run <label> <out_dir> <scenes> <seeds> <--ckpt X | --zero_residual>
  local L=$1 O=$2 S=$3 SD=$4 T0=$(date +%s); shift 4
  python eval_residual_fx.py --task_id $TASK --octo_port $PORT --scenes $S --seeds $SD --num_envs $NUM_ENVS --out_dir $O "$@"
  echo "[eval_final] $L done in $(( $(date +%s) - T0 )) s"
}
if [ "$SCENES" = heldout ]; then
  run "heldout" $OUT/heldout heldout $SEEDS --ckpt "$CKPT"
  run "baseline heldout" $OUT/baseline_zero/heldout heldout $SEEDS --zero_residual
  python make_baseline_json.py --task $TASK --zero_dir $OUT/baseline_zero --out $OUT/baseline.json
  python compare_to_baseline.py --task $TASK --out_dir $OUT --baseline $OUT/baseline.json | tee $OUT/comparison.txt
else
  run "train (3 seeds)" $P/train train 0,1,2 --ckpt "$CKPT"
fi
# old protocol: train scenes, plus held-out seeds 0-2 (links) once that job has written them -> gap
if [ -f $P/train/summary.json ]; then
  if [ -f $OUT/heldout/summary.json ]; then
    mkdir -p $P/heldout
    for k in 0 1 2; do ln -sfn ../../heldout/seed$k $P/heldout/seed$k; done
  else
    echo "held-out job not finished yet: it will add the train - held-out gap to $P/comparison.txt when it ends"
  fi
  python compare_to_baseline.py --task $TASK --out_dir $P | tee $P/comparison.txt
fi
echo "eval_final_fx finished at $(date)"
