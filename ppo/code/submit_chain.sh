#!/bin/bash
# Usage (from this folder): TASK=4 ALPHA=0.1 SEED=0 ./submit_chain.sh 6   -> 6 chained 4h jobs, each resumes the last
set -euo pipefail
N=${1:-4}; mkdir -p logs
jid=$(sbatch --parsable --export=ALL train_residual.slurm)
echo "submitted $jid"
for _ in $(seq 2 "$N"); do
  jid=$(sbatch --parsable --export=ALL --dependency=afterany:$jid train_residual.slurm)
  echo "submitted $jid (runs after the previous one)"
done
