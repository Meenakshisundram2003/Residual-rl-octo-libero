#!/bin/bash
# Counterfactual replay of saved actions (original scene vs. distractor bowl removed), 2x2 videos.
#   TASK=4 BDIR=actions/task04_baseline RDIR=actions/task04_residual sbatch replay.slurm
#SBATCH -J replay
#SBATCH -A grp_xzhe1
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH --exclude=sg048,sg049
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-00:45
#SBATCH -o logs/%x_%j.out
set -eo pipefail
: "${TASK:?set TASK}" "${BDIR:?set BDIR}" "${RDIR:?set RDIR}"
cd "$SLURM_SUBMIT_DIR"
T=$(printf %02d $TASK)
bash run_with_server.sh results/logs_replay replay_actions.py --task_id "$TASK" --baseline_dir "$BDIR" --residual_dir "$RDIR" \
    --out "videos/replay_task${T}" --max_pairs "${MAXP:-4}" ${PAIRS:+--pairs $PAIRS}
