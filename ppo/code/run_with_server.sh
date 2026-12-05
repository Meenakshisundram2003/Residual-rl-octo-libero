#!/bin/bash
# Start the frozen-Octo batched server (octo env) on this GPU node, find a working EGL device for the
# simulators, wait until the server is READY, then run
#   python -u <script.py> <args...> --octo_port PORT
# in the libero env, and stop the server afterwards. Same pattern as octo_libero/eval/run_eval.sh.
# usage: bash run_with_server.sh <log_dir> <script.py> [args...]
# env overrides: CKPT, STEP (default 50000), NENV (batch padding, default 16), PORT, MUJOCO_EGL_DEVICE_ID
set -eo pipefail
ME=/scratch/$USER
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CKPT=${CKPT:-$ME/octo_runs/libero_spatial_octo_small}
STEP=${STEP:-50000}
PORT=${PORT:-$((20000 + RANDOM % 20000))}
LOGDIR=$1; shift
mkdir -p "$LOGDIR"
export OCTO_LIBERO_AUTHKEY=${OCTO_LIBERO_AUTHKEY:-octo-libero-$RANDOM$RANDOM}
source $ME/setup_log/env.sh
echo "[run] node $(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# 1) frozen Octo server in the background
( conda activate $ME/envs/octo && export PYTHONPATH=$ME/octo_libero:${PYTHONPATH} && \
  exec python $HERE/octo_server_batched.py --checkpoint_dir "$CKPT" --step "$STEP" --port "$PORT" --pad_to "${NENV:-16}" ) \
  > "$LOGDIR/server_${PORT}.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

# 2) while Octo loads: find an EGL device this job may use (multi-GPU nodes expose devices of other jobs)
conda activate $ME/envs/libero
probe() {  # $1 = "default" or an EGL device index
  if [ "$1" = default ]; then
    env -u MUJOCO_EGL_DEVICE_ID timeout 300 python "$HERE/egl_probe.py" > "$LOGDIR/egl_probe_$1.log" 2>&1
  else
    MUJOCO_EGL_DEVICE_ID=$1 timeout 300 python "$HERE/egl_probe.py" > "$LOGDIR/egl_probe_$1.log" 2>&1
  fi
}
if [ -n "${MUJOCO_EGL_DEVICE_ID:-}" ]; then
  echo "[run] EGL: using preset MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID"
elif probe default; then
  echo "[run] EGL: default device works"
else
  FOUND=""
  for i in $(seq 0 15); do
    if probe $i; then export MUJOCO_EGL_DEVICE_ID=$i; FOUND=1; break; fi
  done
  if [ -z "$FOUND" ]; then
    echo "[run] EGL: no working device found. Last probe output:"; tail -n 30 "$LOGDIR/egl_probe_default.log"; exit 1
  fi
  echo "[run] EGL: using MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID"
fi
rm -f "$LOGDIR"/egl_probe_*.log

# 3) wait for the Octo server
for i in $(seq 1 120); do
  grep -q READY "$LOGDIR/server_${PORT}.log" && break
  kill -0 $SERVER 2>/dev/null || { echo "[run] Octo server died:"; tail -40 "$LOGDIR/server_${PORT}.log"; exit 1; }
  sleep 5
done
grep "\[server\]" "$LOGDIR/server_${PORT}.log"

# 4) run the job
cd "$HERE"
python -u "$@" --octo_port "$PORT"
