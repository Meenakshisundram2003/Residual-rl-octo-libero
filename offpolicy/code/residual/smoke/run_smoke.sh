#!/bin/bash
# Phase-1 smoke tests for residual/residual_env.py (needs a GPU node; ~10 min each).
#   T1: bash run_smoke.sh T1 [task=9] [seed=0]
#       (a) the UNMODIFIED harness eval/run_eval.sh on one task (fresh eval/policy_server.py, seed 0)
#       (b) residual_env.py --smoke --residual_mode exact against a fresh, UNMODIFIED eval/policy_server.py, same seed
#       -> per-scene (success, steps) must be identical (same call sequence => same server RNG stream, same sim).
#   T2: bash run_smoke.sh T2 [task=9] [seeds=0,1,2] [workers=8]
#       residual_env.py --smoke --residual_mode scaled (a_res = 0 through ActionScaler + clips) with N parallel workers
#       sharing ONE residual/octo_batch_server.py; all 50 init states per seed.
set -eo pipefail
MODE=$1
REPO=/scratch/mganapa3/octo_libero
RES=$REPO/residual
CKPT=/scratch/mganapa3/octo_runs/libero_spatial_octo_small
STEP=50000
export OCTO_LIBERO_AUTHKEY=${OCTO_LIBERO_AUTHKEY:-octo-libero-$RANDOM$RANDOM}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.2}  # lets two JAX servers share the GPU
source /scratch/mganapa3/setup_log/env.sh

start_server() {  # $1=script $2=port $3=seed $4=log [extra args...]; same activation as eval/run_eval.sh:14-15
  local script=$1 port=$2 seed=$3 log=$4; shift 4
  ( conda activate /scratch/mganapa3/envs/octo && source $REPO/env_train.sh && \
    exec python $script --checkpoint_dir "$CKPT" --step $STEP --seed "$seed" --port "$port" "$@" ) > "$log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 120); do
    grep -q READY "$log" && return 0
    kill -0 $SERVER_PID 2>/dev/null || { echo "server died:"; tail -30 "$log"; exit 1; }
    sleep 5
  done
  echo "server not ready"; exit 1
}

if [ "$MODE" = T1 ]; then
  TASK=${2:-9}; SEED=${3:-0}
  OUT=$RES/smoke/T1_task${TASK}_seed${SEED}; mkdir -p $OUT/ours
  echo "[T1] (a) reference: eval/run_eval.sh task $TASK seed $SEED -> $OUT/ref_libero_client"
  bash $REPO/eval/run_eval.sh "$CKPT" $STEP "$OUT/ref_libero_client" "$SEED" 50 "$TASK" > "$OUT/ref_run_eval.log" 2>&1 &
  REF=$!
  PORT=$((20000 + RANDOM % 20000))
  start_server $REPO/eval/policy_server.py $PORT $SEED "$OUT/ours/server.log"
  trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
  ( conda activate /scratch/mganapa3/envs/libero && cd $OUT/ours && \
    python $RES/residual_env.py --smoke --residual_mode exact --task_id $TASK --seed $SEED --init_states 0-49 \
      --octo_port $PORT --out $OUT/ours/results.json ) > "$OUT/ours/client.log" 2>&1
  wait $SERVER_PID || true
  wait $REF
  python3 - "$OUT" "$TASK" <<'EOF'
import json, sys
out, t = sys.argv[1], sys.argv[2]
ref = {e["trial"]: (e["success"], e["steps"]) for e in json.load(open(f"{out}/ref_libero_client/results.json"))["tasks"][t]["episodes"]}
ours = {e["trial"]: (e["success"], e["steps"]) for e in json.load(open(f"{out}/ours/results.json"))["tasks"][t]["episodes"]}
diff = [k for k in ref if ref[k] != ours.get(k)]
print(f"[T1] reference {sum(v[0] for v in ref.values())}/{len(ref)}  ours {sum(v[0] for v in ours.values())}/{len(ours)}  "
      f"scenes with different (success, steps): {len(diff)} {diff[:10]}")
print("[T1] PASS: bit-identical per-scene outcomes" if not diff and len(ref) == len(ours) else "[T1] MISMATCH")
EOF
elif [ "$MODE" = T2 ]; then
  TASK=${2:-9}; SEEDS=${3:-0,1,2}; NW=${4:-8}
  OUT=$RES/smoke/T2_task${TASK}_w${NW}; mkdir -p $OUT
  PORT=$((20000 + RANDOM % 20000))
  start_server $RES/octo_batch_server.py $PORT 0 "$OUT/server.log" --max_batch $NW
  trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
  for SEED in ${SEEDS//,/ }; do
    mkdir -p $OUT/seed$SEED
    python3 -c "
from multiprocessing.connection import Client; import os
c = Client(('localhost', $PORT), authkey=os.environ['OCTO_LIBERO_AUTHKEY'].encode())
c.send({'cmd': 'seed', 'seed': $SEED}); print('[T2] server seeded', c.recv()); c.send({'cmd': 'close'}); c.recv()"
    T0=$(date +%s)
    PIDS=()
    for W in $(seq 0 $((NW - 1))); do
      IDX=$(python3 -c "print(','.join(str(i) for i in range($W, 50, $NW)))")
      ( conda activate /scratch/mganapa3/envs/libero && cd $OUT/seed$SEED && \
        python $RES/residual_env.py --smoke --residual_mode scaled --task_id $TASK --seed $SEED --worker_id $W \
          --init_states $IDX --octo_port $PORT --out $OUT/seed$SEED/part$W.json ) > $OUT/seed$SEED/worker$W.log 2>&1 &
      PIDS+=($!)
    done
    for P in "${PIDS[@]}"; do wait $P; done
    echo "[T2] seed $SEED: $(( $(date +%s) - T0 )) s wall"
    (cd $RES && python3 -c "
import glob, json; from results_io import merge_results
parts = [json.load(open(p)) for p in sorted(glob.glob('$OUT/seed$SEED/part*.json'))]
r = merge_results(parts)
r['residual'] = dict(parts[0]['residual'], policy_steps=sum(p['residual']['policy_steps'] for p in parts),
    max_abs_action_deviation_after_controller_clip=max(p['residual']['max_abs_action_deviation_after_controller_clip'] for p in parts),
    num_workers=len(parts))
json.dump(r, open('$OUT/seed$SEED/results.json', 'w'), indent=1)
print(f\"[T2] seed $SEED: {r['overall_successes']}/{r['overall_trials']} = {100 * r['overall_success_rate']:.1f}%  \"
      f\"max |executed - octo| after controller clip = {r['residual']['max_abs_action_deviation_after_controller_clip']:.2e}\")")
  done
  python3 -c "
from multiprocessing.connection import Client; import os
c = Client(('localhost', $PORT), authkey=os.environ['OCTO_LIBERO_AUTHKEY'].encode())
c.send({'cmd': 'stats'}); print('[T2] server stats', c.recv()); c.send({'cmd': 'shutdown'}); c.recv()"
  wait $SERVER_PID || true
  tail -1 $OUT/server.log
else
  echo "usage: run_smoke.sh T1|T2 ..."; exit 2
fi
