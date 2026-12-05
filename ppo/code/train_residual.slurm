#!/bin/bash
# One <=4h chunk of residual PPO. Chain several with submit_chain.sh; each resumes from ckpt_latest.pt.
#   cd /scratch/$USER/residual_rl && TASK=4 ALPHA=0.1 SEED=0 ./submit_chain.sh 6
#SBATCH -J res_ppo
#SBATCH -A grp_xzhe1            # <-- your Slurm account (sacctmgr -nP show assoc user=$USER format=account)
#SBATCH -p public
#SBATCH -q public
#SBATCH -G 1
#SBATCH --exclude=sg048,sg049
#SBATCH -c 20                       # NENV simulator processes + Octo server + trainer
#SBATCH --mem=64G
#SBATCH -t 0-04:00
#SBATCH -o logs/%x_%j.out
set -eo pipefail
: "${TASK:?set TASK, e.g. TASK=4}"
ALPHA=${ALPHA:-0.1}; SEED=${SEED:-0}; export NENV=${NENV:-16}; EXTRA=${EXTRA:-}
cd "$SLURM_SUBMIT_DIR"
RUN=runs/res_task$(printf %02d $TASK)_a${ALPHA}_s${SEED}${TAG:+_$TAG}
echo "job $SLURM_JOB_ID on $(hostname) at $(date) -> $RUN"
bash run_with_server.sh "$RUN" train_residual_ppo.py --task_id "$TASK" --split split.json --run_dir "$RUN" \
    --alpha "$ALPHA" --seed "$SEED" --n_envs "$NENV" --time_limit_min 215 $EXTRA
echo "finished at $(date)"
