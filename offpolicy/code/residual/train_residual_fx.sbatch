#!/bin/bash
# [FX VARIANT, task 4] Copy of train_residual.sbatch that runs train_fx.py: the residual's low-dim state additionally
# contains PRIVILEGED fixture state (top-drawer slide position + cabinet base xyz; state 123 instead of 119), which
# Octo and the task-9/7 runs do not have. Run dir: runs/task<TASK>_fx_seed<SEED> (default TASK=4).
#   sbatch residual/train_residual_fx.sbatch            (TASK defaults to 4)
# ResFiT residual training for ONE LIBERO-Spatial task on the frozen Octo-Small 50k policy.
# Resumable: re-submitting with the same TASK/SEED continues from $RUN_DIR/ckpt/latest.pt (train.py auto-resume).
# Slurm sends USR1 10 min before the 4 h limit -> train.py saves a checkpoint and exits cleanly.
#   sbatch --export=ALL,TASK=9 residual/train_residual.sbatch
#   optional: SEED=0  NUM_ENVS=8  NUM_EVAL_ENVS=5  OVERRIDES="algo.n_step=5 agent.actor_lr=5e-6"  AUTO_RESUBMIT=1
#             ALLOW_GENERATED_SPLIT=1 only if split.json were a generated placeholder (it is the teammate's split now)
# Measured (session 2, interactive, via train.py directly): 18.5-20 env steps/s with 8 + 5 workers; 300k steps ~ 5.1 h
# => 2 jobs (job 1 reaches ~208k steps). Tested: a fresh 8k-step run of train.py. NOT tested: resume from a checkpoint
# (needed by job 2), and this sbatch file end-to-end.
#SBATCH -J resfit_libero_fx
#SBATCH -A grp_xzhe1
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 0-04:00
#SBATCH --signal=B:USR1@600
#SBATCH -o /scratch/mganapa3/octo_libero/residual/logs/%x_%j.out

set -eo pipefail
TASK=${TASK:-4}  # [FX] default: task 4 (top drawer)
SEED=${SEED:-0}; NUM_ENVS=${NUM_ENVS:-8}; NUM_EVAL_ENVS=${NUM_EVAL_ENVS:-5}
REPO=/scratch/mganapa3/octo_libero; RES=$REPO/residual
CKPT=/scratch/mganapa3/octo_runs/libero_spatial_octo_small; STEP=50000
RUN_DIR=${RUN_DIR:-$RES/runs/task${TASK}_fx_seed${SEED}}  # [FX] separate from the non-FX runs
PORT=$((20000 + RANDOM % 20000))
export OCTO_LIBERO_AUTHKEY=octo-libero-$RANDOM$RANDOM RESFIT_AUTHKEY=resfit-$RANDOM$RANDOM
mkdir -p $RUN_DIR $RES/logs
source /scratch/mganapa3/setup_log/env.sh
echo "job $SLURM_JOB_ID task $TASK seed $SEED on $(hostname) at $(date) -> $RUN_DIR"
[ -f $RUN_DIR/DONE ] && { echo "already DONE ($(cat $RUN_DIR/DONE))"; exit 0; }
GEN=$(python3 -c "import json; print(json.load(open('$RES/split.json')).get('generated', False))")
SPLIT_FLAG=""
if [ "$GEN" = "True" ]; then
  [ "${ALLOW_GENERATED_SPLIT:-0}" = 1 ] || { echo "split.json is the GENERATED placeholder; set ALLOW_GENERATED_SPLIT=1 to use it"; exit 1; }
  SPLIT_FLAG=--allow_generated_split
fi

# Octo server (octo env), batch = all train + eval workers
( conda activate /scratch/mganapa3/envs/octo && source $REPO/env_train.sh && \
  exec python $RES/octo_batch_server_fx.py --checkpoint_dir $CKPT --step $STEP --seed $SEED --port $PORT \
    --max_batch $((NUM_ENVS + NUM_EVAL_ENVS)) ) > $RUN_DIR/server_$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 225); do  # up to 15 min (the server took ~6 min to load in testing)
  grep -q READY $RUN_DIR/server_$SLURM_JOB_ID.log && break
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -30 $RUN_DIR/server_$SLURM_JOB_ID.log; exit 1; }
  sleep 4
done
grep -q READY $RUN_DIR/server_$SLURM_JOB_ID.log || { echo "server not READY after 15 min"; tail -30 $RUN_DIR/server_$SLURM_JOB_ID.log; exit 1; }

# Learner (resfit env); it spawns the LIBERO workers itself (libero env)
conda activate /scratch/mganapa3/envs/resfit
cd $RES
python train_fx.py --task_id $TASK --octo_port $PORT --run_dir $RUN_DIR --seed $SEED --num_envs $NUM_ENVS \
  --num_eval_envs $NUM_EVAL_ENVS --time_budget_min 215 $SPLIT_FLAG ${OVERRIDES:-} &
TRAIN=$!
trap 'echo "USR1 -> train.py"; kill -USR1 $TRAIN 2>/dev/null || true' USR1
RC=0
while kill -0 $TRAIN 2>/dev/null; do wait $TRAIN && RC=0 || RC=$?; done  # a USR1 interrupts wait; keep waiting
echo "train.py exited with code $RC at $(date)"
if [ $RC -eq 0 ] && [ ! -f $RUN_DIR/DONE ] && [ "${AUTO_RESUBMIT:-0}" = 1 ]; then  # never resubmit after a crash
  echo "not DONE -> resubmitting"; sbatch --export=ALL $RES/train_residual_fx.sbatch  # not $0 (Slurm spools a copy)
fi
exit $RC
