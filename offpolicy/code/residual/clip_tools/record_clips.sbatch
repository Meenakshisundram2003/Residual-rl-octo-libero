#!/bin/bash
# [OURS] Side-by-side clips "Octo alone" | "Octo + residual" on held-out scenes (clip_tools/record_clips.py). Safety checks as in
# eval_final(.sbatch/_fx.sbatch): backlog=128, checkpoint split == split.json (in the script), refuses to overwrite.
#   sbatch --export=ALL,TASK=9 residual/clip_tools/record_clips.sbatch      (TASK=9, 7 or 4; task 4 = fx env / fx evaluator / fx server)
#   optional: OUT=<dir under clips/> (default clips/)  SCENES=14:49:6 (colon separated)  MAX_TRIES=10  OVERWRITE=1
#SBATCH -J resfit_clips
#SBATCH -A grp_xzhe1
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 0-01:30
#SBATCH -o /scratch/mganapa3/octo_libero/residual/clips/logs/%x_%j.out

set -eo pipefail
TASK=${TASK:?set TASK=9, 7 or 4}
RES=/scratch/mganapa3/octo_libero/residual; REPO=/scratch/mganapa3/octo_libero
case "$TASK" in
  9) DEF=14:49:6; CKPT=$RES/runs/task9_seed0/ckpt_final_300k/latest.pt; FX= ;;
  7) DEF=3:36;   CKPT=$RES/runs/task7_seed0/ckpt_final_300k/latest.pt; FX= ;;
  4) DEF=38:40:18; CKPT=$RES/runs/task4_fx_seed0/ckpt_final_300k/final.pt; FX=_fx ;;
  *) echo "bad TASK=$TASK"; exit 1 ;;
esac
SCENES=${SCENES:-$DEF}; OUT=${OUT:-$RES/clips}; MAX_TRIES=${MAX_TRIES:-10}
case "$OUT" in $RES/clips|$RES/clips/*) ;; *) echo "OUT must be under $RES/clips"; exit 1 ;; esac
OCTO_CKPT=/scratch/mganapa3/octo_runs/libero_spatial_octo_small; STEP=50000
export PYTHONDONTWRITEBYTECODE=1 OCTO_LIBERO_AUTHKEY=octo-libero-$RANDOM$RANDOM RESFIT_AUTHKEY=resfit-$RANDOM$RANDOM
PORT=$((20000 + RANDOM % 20000))
grep -q "backlog=128" $RES/vec_env$FX.py && grep -q "backlog=128" $RES/octo_batch_server$FX.py || { echo "vec_env$FX / octo_batch_server$FX lack the backlog-128 fix"; exit 1; }
[ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT"; exit 1; }
for S in ${SCENES//:/ }; do
  [ ! -e "$OUT/task${TASK}_scene$S.mp4" ] || [ "${OVERWRITE:-0}" = 1 ] || { echo "$OUT/task${TASK}_scene$S.mp4 exists; refusing (OVERWRITE=1 to allow)"; exit 1; }
done
[ ! -e "$OUT/manifest_task$TASK.json" ] || [ "${OVERWRITE:-0}" = 1 ] || { echo "$OUT/manifest_task$TASK.json exists; refusing (OVERWRITE=1 to allow)"; exit 1; }
mkdir -p $OUT/logs
LOG=$OUT/logs/server_task${TASK}_${SLURM_JOB_ID:-local}.log
source /scratch/mganapa3/setup_log/env.sh
echo "record_clips task $TASK scenes $SCENES ckpt $CKPT on $(hostname) at $(date) -> $OUT"
( conda activate /scratch/mganapa3/envs/octo && source $REPO/env_train.sh && \
  exec python -B $RES/octo_batch_server$FX.py --checkpoint_dir $OCTO_CKPT --step $STEP --seed 0 --port $PORT --max_batch 8 ) > $LOG 2>&1 &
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
python -B clip_tools/record_clips.py --task_id $TASK --octo_port $PORT --ckpt "$CKPT" --scenes ${SCENES//:/,} --out_dir $OUT \
  --max_tries $MAX_TRIES ${FX:+--fx}
echo "record_clips finished at $(date)"
