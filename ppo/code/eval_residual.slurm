#!/bin/bash
# Held-out (or train-split) evaluation, baseline or residual, with the batched Octo server.
#   baseline : TASK=4 STATES=heldout sbatch eval_residual.slurm
#   residual : TASK=4 STATES=heldout CKPT_RES=runs/res_task04_a0.1_s0/ckpt_latest.pt sbatch eval_residual.slurm
#SBATCH -J res_eval
#SBATCH -A grp_xzhe1            # <-- your Slurm account
#SBATCH -p public
#SBATCH -q public
#SBATCH -G 1
#SBATCH --exclude=sg048,sg049
#SBATCH -c 20
#SBATCH --mem=64G
#SBATCH -t 0-04:00
#SBATCH -o logs/%x_%j.out
set -eo pipefail
: "${TASK:?set TASK}"
STATES=${STATES:-heldout}; SEEDS=${SEEDS:-0-9}; export NENV=${NENV:-16}; VIDEOS=${VIDEOS:-10}
cd "$SLURM_SUBMIT_DIR"
T=$(printf %02d $TASK)
if [ -z "${CKPT_RES:-}" ]; then
  NAME=task${T}_baseline_${STATES}${TAG:+_$TAG}; MODE="--baseline"
else
  NAME=task${T}_$(basename $(dirname "$CKPT_RES"))_${STATES}${TAG:+_$TAG}; MODE="--ckpt $CKPT_RES"
fi
echo "job $SLURM_JOB_ID on $(hostname) at $(date) -> results/$NAME.csv"
bash run_with_server.sh "results/logs_$NAME" eval_residual.py --task_id "$TASK" --split split.json \
    --states "$STATES" --seeds "$SEEDS" --n_envs "$NENV" $MODE \
    --video_dir "videos/$NAME" --video_n "$VIDEOS" --out "results/$NAME.csv" ${EVAL_EXTRA:-}
echo "finished at $(date)"
