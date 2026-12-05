#!/bin/bash
# T1b: exactness of residual_env.py (zero-residual "exact" mode) vs the unmodified eval/libero_client.py,
# independent of GPU (non)determinism.
#   A, B: two independent runs of the UNMODIFIED client (task, seed, N trials), each against its own fresh UNMODIFIED
#         eval/policy_server.py through a recording proxy  -> compare A vs B = run-to-run reproducibility of the harness.
#   R   : replay recording A to residual_env.py --smoke --residual_mode exact; the replay server checks the sha1 of every
#         image our wrapper sends against what the original client sent at the same position.
# usage: bash run_record_replay.sh [task=9] [seed=0] [ntrials=50]
set -eo pipefail
TASK=${1:-9}; SEED=${2:-0}; N=${3:-50}
REPO=/scratch/mganapa3/octo_libero; RES=$REPO/residual; SM=$RES/smoke
CKPT=/scratch/mganapa3/octo_runs/libero_spatial_octo_small; STEP=50000
OUT=$SM/T1b_task${TASK}_seed${SEED}_n${N}; mkdir -p $OUT
export OCTO_LIBERO_AUTHKEY=${OCTO_LIBERO_AUTHKEY:-octo-libero-$RANDOM$RANDOM}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.2}
source /scratch/mganapa3/setup_log/env.sh
PIDS=()
trap 'kill ${PIDS[@]} 2>/dev/null || true' EXIT

wait_ready() { for i in $(seq 1 150); do grep -q READY "$1" && return 0; sleep 4; done; echo "not ready: $1"; tail "$1"; exit 1; }

pipeline() {  # $1 = A|B : fresh server -> recording proxy -> unmodified client
  local X=$1 S=$((20000 + RANDOM % 20000)) P=$((20000 + RANDOM % 20000))
  ( conda activate /scratch/mganapa3/envs/octo && source $REPO/env_train.sh && \
    exec python $REPO/eval/policy_server.py --checkpoint_dir $CKPT --step $STEP --seed $SEED --port $S ) > $OUT/server_$X.log 2>&1 &
  wait_ready $OUT/server_$X.log
  ( conda activate /scratch/mganapa3/envs/libero && \
    exec python $SM/record_replay.py record --port $P --upstream_port $S --log $OUT/rec_$X.pkl ) > $OUT/proxy_$X.log 2>&1 &
  wait_ready $OUT/proxy_$X.log
  mkdir -p $OUT/client_$X
  ( conda activate /scratch/mganapa3/envs/libero && cd $OUT/client_$X && \
    python $REPO/eval/libero_client.py --out_dir $OUT/client_$X --num_trials $N --tasks $TASK --seed $SEED --port $P ) \
    > $OUT/client_$X.log 2>&1
  for i in $(seq 1 30); do [ -f $OUT/rec_$X.pkl ] && break; sleep 2; done
}

pipeline A & PIDS+=($!)
pipeline B & PIDS+=($!)
wait ${PIDS[0]}; wait ${PIDS[1]}
echo "[T1b] A: $(grep OVERALL $OUT/client_A.log)"; echo "[T1b] B: $(grep OVERALL $OUT/client_B.log)"
( conda activate /scratch/mganapa3/envs/libero && python $SM/record_replay.py compare --log $OUT/rec_A.pkl --log2 $OUT/rec_B.pkl ) \
  | sed 's/^/[T1b] A vs B: /'

R=$((20000 + RANDOM % 20000))
( conda activate /scratch/mganapa3/envs/libero && \
  exec python $SM/record_replay.py replay --port $R --log $OUT/rec_A.pkl --report $OUT/replay_report.json ) > $OUT/replay.log 2>&1 &
wait_ready $OUT/replay.log
mkdir -p $OUT/ours
( conda activate /scratch/mganapa3/envs/libero && cd $OUT/ours && \
  python $RES/residual_env.py --smoke --residual_mode exact --task_id $TASK --seed $SEED --init_states 0-$((N - 1)) \
    --octo_port $R --out $OUT/ours/results.json ) > $OUT/ours.log 2>&1
sleep 2
echo "[T1b] replay: $(tail -1 $OUT/replay.log)"
python3 - $OUT $TASK <<'EOF'
import json, sys
out, t = sys.argv[1], sys.argv[2]
ld = lambda p: {e["trial"]: (e["success"], e["steps"]) for e in json.load(open(p))["tasks"][t]["episodes"]}
A, B, O = ld(f"{out}/client_A/results.json"), ld(f"{out}/client_B/results.json"), ld(f"{out}/ours/results.json")
d = lambda x, y: [k for k in x if x[k] != y.get(k)]
print(f"[T1b] per-scene (success, steps) differences: A vs B {len(d(A, B))} {d(A, B)[:8]} | ours(replay of A) vs A {len(d(A, O))} {d(A, O)[:8]}")
EOF
