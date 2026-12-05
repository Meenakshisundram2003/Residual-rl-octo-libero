#!/bin/bash
# Start the policy server (octo env) + LIBERO client (libero env) on this node and evaluate one checkpoint.
# usage: run_eval.sh <checkpoint_dir> <step|latest> <out_dir> [seed=0] [num_trials=50] [tasks=all] [exec_horizon=whole-chunk] [port=random]
# Needs a GPU node (policy on GPU, EGL rendering). Optional env: UNNORM_STATS=<json> (override action stats, e.g. pretrained model).
set -eo pipefail
CKPT=$1; STEP=$2; OUT=$3; SEED=${4:-0}; NTRIALS=${5:-50}; TASKS=${6:-all}; EXEC=${7:-}; PORT=${8:-$((20000 + RANDOM % 20000))}
REPO=/scratch/mganapa3/octo_libero
export OCTO_LIBERO_AUTHKEY=${OCTO_LIBERO_AUTHKEY:-octo-libero-$RANDOM$RANDOM}
mkdir -p "$OUT"
source /scratch/mganapa3/setup_log/env.sh
STEP_ARG=""; [ "$STEP" != latest ] && STEP_ARG="--step $STEP"
echo "[run_eval] ckpt=$CKPT step=$STEP seed=$SEED trials=$NTRIALS tasks=$TASKS exec_horizon=${EXEC:-whole-chunk} port=$PORT out=$OUT"

( conda activate /scratch/mganapa3/envs/octo && source $REPO/env_train.sh && \
  exec python $REPO/eval/policy_server.py --checkpoint_dir "$CKPT" $STEP_ARG --seed "$SEED" --port "$PORT" ${UNNORM_STATS:+--unnorm_stats_json $UNNORM_STATS} ) > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  grep -q READY "$OUT/server.log" && break
  kill -0 $SERVER 2>/dev/null || { echo "[run_eval] server died:"; tail -30 "$OUT/server.log"; exit 1; }
  sleep 5
done
grep "\[server\]" "$OUT/server.log"

( conda activate /scratch/mganapa3/envs/libero && cd "$OUT" && \
  python $REPO/eval/libero_client.py --out_dir "$OUT" --num_trials "$NTRIALS" --tasks "$TASKS" --seed "$SEED" \
    --port "$PORT" ${EXEC:+--exec_horizon $EXEC} ) 2>&1 | tee "$OUT/client.log"
wait $SERVER || true
tail -2 "$OUT/server.log"
