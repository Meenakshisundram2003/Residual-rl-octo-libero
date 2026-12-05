# Residual RL on frozen Octo (LIBERO-Spatial): steps on Sol, using your own setup

Weak tasks: **4 = top drawer** (baseline 24/50 with seed 0) and **9 = on the wooden cabinet** (29/50). Task 7 (stove) is next weakest.
Everything lives under `/scratch/$USER`. Nothing is read from or written to `/scratch/mganapa3`.

## A. Lay out the files (login node is fine)
```bash
ME=/scratch/$USER; H=$ME/octo_libero_handoff/octo_libero_handoff
ls $ME/envs                                   # must NOT already contain octo/ or libero/ from another project
mv $H/octo_libero $ME/octo_libero
mkdir -p $ME/octo_runs && mv $H/checkpoint/libero_spatial_octo_small $ME/octo_runs/
rm -rf $H/residual_rl $H/residual_rl.zip      # old version
cd $ME && unzip residual_rl.zip               # this new zip -> $ME/residual_rl
# point the teammate's harness at your folders instead of his
grep -rl /scratch/mganapa3 $ME/octo_libero --include=*.py --include=*.sh --include=*.sbatch | xargs sed -i "s#/scratch/mganapa3#$ME#g"
grep -rn mganapa3 $ME/octo_libero --include=*.py --include=*.sh --include=*.sbatch   # should print nothing
```

## B. Build the two environments (GPU node, ~1-2 h, mostly downloads)
```bash
interactive -p public -q public -G a100:1 -c 8 --mem=32G -t 0-03:00
bash /scratch/$USER/residual_rl/setup_sol.sh 2>&1 | tee /scratch/$USER/setup_log/setup_$(date +%m%d_%H%M).log
```
Check the end of the output: `jax devices: [cuda(id=0)]`, tf 2.15.0, transformers 4.40.2, torch 1.11.0+cu113, and the 10 tasks (4 = drawer, 9 = cabinet).

## C. Set your Slurm account (once)
```bash
sacctmgr -nP show assoc user=$USER format=account      # pick one
cd /scratch/$USER/residual_rl
sed -i 's/YOUR_ACCOUNT/<account>/' train_residual.slurm eval_residual.slurm
sed -i 's/grp_xzhe1/<account>/' /scratch/$USER/octo_libero/*.sbatch
```

## D. Check the baseline reproduces with YOUR envs (same GPU node, ~5-10 min)
```bash
bash /scratch/$USER/octo_libero/eval/run_eval.sh /scratch/$USER/octo_runs/libero_spatial_octo_small 50000 \
     /scratch/$USER/octo_libero/runs/repro_task04 0 50 4
```
Expect roughly 24/50 on task 4 (anything ~17-31 is fine; the exact number varies with GPU randomness).

## E. Test the residual pipeline without the simulator (seconds)
```bash
source /scratch/$USER/setup_log/env.sh && conda activate /scratch/$USER/envs/libero
cd /scratch/$USER/residual_rl
python train_residual_ppo.py --task_id 4 --run_dir runs/fake --fake --n_envs 2 --num_steps 64 --total_env_steps 3000
rm -rf runs/fake
```

## F. Zero-residual check + held-out baselines (batch jobs)
```bash
cd /scratch/$USER/residual_rl && mkdir -p logs
TASK=4 STATES=train   SEEDS=0-2 VIDEOS=4 sbatch eval_residual.slurm   # zero-residual check: expect ~50% (teammate: 54/105)
TASK=4 STATES=heldout SEEDS=0-9          sbatch eval_residual.slurm   # baseline, 150 trials (teammate's 3 seeds: 12/45 = 27%)
TASK=9 STATES=heldout SEEDS=0-9          sbatch eval_residual.slurm   # baseline (teammate: 25/45 = 56%)
```
Results: `results/*.csv`; the last line of `logs/res_eval_<jobid>.out` prints the success count.
**If the zero-residual check is far below about 40%, stop**: the wrapper differs from the harness. Send the log.

## G. Train the residual (drawer first)
```bash
TASK=4 ALPHA=0.1 SEED=0 ./submit_chain.sh 6        # 6 chained 4 h jobs; each resumes from ckpt_latest.pt
squeue -u $USER
tail -f logs/res_ppo_<jobid>.out
column -s, -t runs/res_task04_a0.1_s0/train_log.csv | tail
```
Look at:
* `succ_rate`: training-split success. It starts near the baseline (~0.5 on train states) and should rise.
* `mean_abs_res`: the size of the correction. It should grow and stay below alpha (0.1).
* `approx_kl`: should stay below ~0.02. `sec_per_update` tells you the speed.

If `succ_rate` hasn't risen after about 1 day, try one of these in a new run:
`ALPHA=0.25 ...`, or `TAG=priv EXTRA=--priv_actor ...` (gives the actor object positions).

## H. Cabinet, extra seeds, alpha ablation
```bash
TASK=9 ALPHA=0.1 SEED=0 ./submit_chain.sh 6
TASK=4 ALPHA=0.1 SEED=1 ./submit_chain.sh 6        # more seeds of the main config if compute allows
TASK=4 ALPHA=0.05 SEED=0 ./submit_chain.sh 6; TASK=4 ALPHA=0.25 SEED=0 ./submit_chain.sh 6
```

## I. Evaluate on held-out states and compare
```bash
TASK=4 STATES=heldout CKPT_RES=runs/res_task04_a0.1_s0/ckpt_latest.pt sbatch eval_residual.slurm
TASK=4 STATES=train   CKPT_RES=runs/res_task04_a0.1_s0/ckpt_latest.pt sbatch eval_residual.slurm   # overfitting gap
python compare.py results/task04_baseline_heldout.csv results/task04_res_task04_a0.1_s0_heldout.csv
```
`compare.py` prints both counts, the gain in points and a 95% CI (bootstrap over init states).
Videos: `videos/<name>/stateXX_seedY_{success,fail}.mp4`. Use the same state/seed for baseline-vs-residual pairs.

## Files
| file | env | what |
|---|---|---|
| setup_sol.sh | - | builds envs/octo + envs/libero (teammate's recipe) |
| octo_server_batched.py | octo | frozen Octo server; same protocol as eval/policy_server.py + `act_batch` |
| residual_env.py | libero | parallel LIBERO sims, a = a_base + alpha*tanh(u), 10 settle steps, max 220, sparse reward |
| train_residual_ppo.py | libero | PPO (CPU), resumable, logs train_log.csv / episodes.csv |
| eval_residual.py | libero | baseline (`--baseline`) or residual on fixed states x seeds, videos |
| compare.py, make_split.py, split.json | any | stats; 35/15 train/held-out split (seed 0) |
| run_with_server.sh, *.slurm, submit_chain.sh | - | start server + run job; Slurm wrappers |
