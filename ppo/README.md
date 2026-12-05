# EEE 598 Team 7: PPO (ResiP-style) residual on frozen Octo-Small, LIBERO-Spatial

These are the files behind the PPO residual results in the report: Tables I–III, Figs. 2(a) and 4, Section V.D,
and the slide-20 clips. Checkpoints are not included; their paths, sizes and hashes are in `checkpoints_list.txt`, sent alongside this zip.
PPO part by Abhinav Viswanathan (Sol user aviswa30). Fine-tuning, the Octo baseline and the off-policy (ResFiT-style)
residual are by Meenakshisundram Ganapathi Subramanian (mganapa3). Their code and data are not in this zip.

**Repository / git:** the PPO code is **not in git** and has no repo link (`git_status.txt`: `/scratch/aviswa30/residual_rl`
is not a git repository). `code/STEPS.md` is the README: setup, smoke tests, training and evaluation commands.
The teammate's Octo eval harness (`octo_libero`) is a git repository with no remote configured.

## Item map

| # | Requested | Where |
|---|---|---|
| 1 | PPO code: training, eval, env wrapper, Slurm | `code/` (copied from the deployed Sol folder `/scratch/aviswa30/residual_rl`; SHA-256 sums in `code/SHA256SUMS`). Main files: `train_residual_ppo.py` (PPO trainer), `residual_env.py` (vectorised LIBERO + Octo residual wrapper), `eval_residual.py`, `octo_server_batched.py` (batched frozen-Octo server), `run_with_server.sh`, `train_residual.slurm`, `submit_chain.sh`, `eval_residual.slurm`, `split.json`, `setup_sol.sh` (builds both conda envs). Video tools: `make_report.py`, `make_pairs.py`, `replay_actions.py`, `replay.slurm`, `pairs_ffmpeg.sh`, `crop_replay.py`. Diagnostics: `check_random_reset.py`, `egl_probe.py`, `compare.py`, `make_split.py`. |
| 2 | Checkpoints | Not in the zip. See `checkpoints_list.txt` (about 1.8 MB each, so each is under 100 MB). |
| 3 | PPO per-episode and per-start results, 50 starts × 10 runs | `results/taskXX/results__taskXX_<run>_all.csv` (one row per episode: task_id, state_id, seed = run index 0–9, success, length); `results/taskXX/per_start_summary_<run>.csv` (successes out of 10 per start, Octo vs PPO); `results/taskXX/summary_<run>.md` |
| 4 | Matched Octo 10-run eval on all 50 starts (46.2 / 61.6 / 74.6) | `results/taskXX/results__taskXX_baseline_all.csv` |
| 4b | "34.7 / 54.0 / 80.0 on 15 held-out" | This is **not a separate run**. It is the same baseline file restricted to the 15 held-out start ids in `code/split.json`. `scripts/table3_ppo_heldout.py` computes it. |
| 5 | PPO training logs (Fig. 2a) | `logs/taskXX/runs__<run>__train_log.csv` (one row per PPO update: env steps, episodes, training success, mean abs residual, losses, KL, policy std), `__episodes.csv` (one row per training episode: update, env_step, state_id = −1 meaning a random layout, success, length), `__args.json` (full hyper-parameters). Slurm stdout of every training and eval job: `logs/slurm_stdout/` |
| 6 | Plot and table scripts | `scripts/` (see below) |
| 7 | Slide-20 clips | `clips/` (manifest below) |
| 8 | Conda/pip env files | `env/`: `libero_env.yml` (Python 3.8.13; torch 1.11.0+cu113, robosuite 1.4.0, mujoco 3.2.3, LIBERO @8f1084e) and `octo_env.yml` (Python 3.10.22; jax 0.4.20 CUDA 12, tensorflow 2.15.0, transformers 4.40.2, octo @241fb35); `*_nobuilds.yml` variants; `*_pip_freeze.txt`; `env.sh` (cache paths sourced before `conda activate`) |
| 9 | `sacct` output | `sacct/sacct_ppo_jobs.txt` (readable table) and `.psv` (machine-readable); `job_to_run.txt` (which job trained or evaluated which run); `wallclock_per_run.txt` (summed hours per run) |

### Runs, results and wall-clock

| Task | Run name | Config | Octo → PPO, all 50 starts | Training wall-clock (1× A100) | Training jobs |
|---|---|---|---|---|---|
| 4 top drawer | `res_task04_a0.1_s0_rand` | α = 0.1 | 46.2 → 56.6 | 7.4 h | 2204674–76 |
| 9 wooden cabinet | `res_task09_a0.1_s0_rand` | α = 0.1 | 61.6 → 72.2 | 8.1 h | 2172864–66 |
| 7 stove (final) | `res_task07_a0.05_s0_rand_pen` | α = 0.05, residual penalty 0.005 | 74.6 → 74.2 | 8.4 h | 2244031, 2244033, 2244034 |
| 7 stove (first try) | `res_task07_a0.1_s0_rand` | α = 0.1 | 74.6 → 66.2 | 8.8 h | 2204677–79 |

Notes on the jobs:
- Training was split into chained 4 h jobs. Each 500-episode evaluation took about 0.4–0.55 h on one A100.
- Jobs 2243841–43 (task 7, α = 0.05) crashed at start-up within 2 minutes (a `TypeError`). Their time is included in the 8.4 h.
- `sacct` also lists earlier round-1 runs (`res_task04_a0.1_s0`, `res_task09_a0.1_s0`, `res_task09_a0.1_s0_lr1e-4`), which trained on the 35 fixed train starts. Those runs aren't used in the report's tables.

All four reported runs use the same setup:
- one training seed (0), about 1.6M environment steps, and random layouts (`--random_scenes`; training episodes have state_id −1, and the Slurm logs print "all 50 benchmark states stay unseen");
- evaluation on all 50 LIBERO starts × 10 runs from the final checkpoint;
- PPO settings: 16 envs × 128 steps, 5 epochs × 4 minibatches, clip 0.2, lr 1e-4, target KL 0.01, γ 0.995, λ 0.95, hidden 256, initial log-std −1.

The actor gets a 21-D input. The critic also gets object positions (an asymmetric actor-critic).

Other files:
- `results/task07/results__task07_res_task07_a0.1_s0_rand_all_half.csv` (370/500 = 74.0%, job 2243531) is an extra evaluation that is not in the report. The log doesn't record its eval flags.
- The `*_all_vid.csv` files come from a separate, shorter evaluation (runs 0–1 only) that saved the videos used for the clips. They are not used in any table.

Note on runs: the per-episode "seed" column is a repeat index. It does not reach Octo's diffusion sampler, which draws from one global RNG on the server. So Octo and PPO episodes with the same (start, seed) do **not** share the same sampling noise.

## Scripts (`scripts/`, plain Python 3 + numpy + matplotlib; run from inside `scripts/`)

| Script | Produces | Check |
|---|---|---|
| `table1_octo_baseline.py` | Table I. Fine-tuned Octo per task, 3 eval seeds × 50 trials. Input: the teammate's eval outputs, copied to `results/octo_finetune_baseline/`. | 44.0 / 72.7 / 61.3 on tasks 4 / 7 / 9; 81.3 overall |
| `table2_ppo_all50.py` | Table II, plus the task 7 α = 0.1 result quoted in the text. 95% CI = bootstrap over starts, 10,000 resamples, rng seed 0, the same method as `code/make_report.py`. | +10.4 [−1.4, +22.4]; +10.6 [+2.8, +18.6]; −0.4 [−4.6, +3.8]; α = 0.1: −8.4 [−13.8, −3.0] |
| `table3_ppo_heldout.py` | PPO part of Table III and the PPO bars of Fig. 4 (15 held-out starts), plus the same-run Octo held-out numbers. | Octo 34.7 / 54.0 / 80.0, PPO 52.0 / 63.3 / 78.7, gains +17.3 / +9.3 / −1.3 |
| `hard_starts.py` | Section V.D numbers on all 50 starts (hard = Octo ≤ 3/10, easy = Octo ≥ 8/10) | Task 4 hard 11.3% → 49.1%, easy 92.9% → 64.3% |
| `fig2a_ppo_curves.py` | Fig. 2(a) → `figures/ppo_curves_regenerated.png` (20-update moving average of training success; the baseline line and PPO dot are computed from the results files) | Matches `figures/ppo_curves.png` used in the report |
| `fig4_head2head.py` | Fig. 4 → `figures/head2head_regenerated.{pdf,png}` | Matches `figures/head2head.pdf` |

Numbers that come from the teammate's data, so his scripts must supply them:
- **Table I.** The inputs are included here, but they are his eval outputs.
- **Table III.** The Octo column values 56.7 (task 9) and 82.0 (task 7), all off-policy columns, and the off-policy − PPO CIs. Note that Table III's PPO gain is measured against the PPO run's own matched Octo (54.0 / 80.0), while the Octo column prints his matched Octo for tasks 9 and 7.
- **Fig. 4.** The Octo and off-policy bars are entered as constants in `fig4_head2head.py`.
- **Section V.D, held-out sentences.** "10 of 15 starts hard, 8% → 53% PPO → 90% off-policy" and the task 9 equivalents use his per-start three-way data and his classification of hard starts. Classified with the PPO run's own baseline, task 4 has 8 hard held-out starts, going from 2.5% to 45.0%.
- **Fig. 2(b)** (`offpolicy_curves.png`) and **Fig. 3** (`per_start_3way.png`).
- **The "task 7, start 36" example.**

## Clip manifest (slide 20)

Each clip shows Octo alone (left) and Octo + PPO residual (right) on the same start position and run index. Both are from the final checkpoints. The clips were recorded in the `*_all_vid` evaluations and joined side by side by `code/make_report.py` or `code/pairs_ffmpeg.sh`. A clip is only made when Octo failed and PPO succeeded in that episode.

| File | Task | Start | Run index | Octo | PPO | Per-start successes, Octo → PPO (out of 10) | Video-eval jobs (Octo / PPO) |
|---|---|---|---|---|---|---|---|
| `task04_start00_side_by_side.mp4` | 4 top drawer | 0 | 1 | fail | success | 2 → 10 | 2243862 / 2243863 |
| `task09_start09_side_by_side.mp4` | 9 wooden cabinet | 9 | 0 | fail | success | 4 → 9 | 2205845 / 2205849 |
| `task07_start28_side_by_side.mp4` | 7 stove (α 0.05 + penalty) | 28 | 1 | fail | success | 6 → 10 | 2267844 / 2267845 |

The task 7 `*_all_vid.csv` files are on Sol (`/scratch/aviswa30/residual_rl/results/task07_*_all_vid.csv`) and are not in this zip. Their totals are in the Slurm logs: Octo 78/100, PPO 80/100.

## Running it

The code is the deployed Sol version. The Slurm account is `grp_xzhe1`, with `-G 1 --exclude=sg048,sg049`; `sacct` shows every job got one A100.
`--random_scenes` and, for task 7, `--res_penalty 0.005` were passed through `EXTRA=...` with `TAG=rand` or `TAG=rand_pen`.

Training (task 4): `cd /scratch/aviswa30/residual_rl && TASK=4 ALPHA=0.1 SEED=0 TAG=rand EXTRA="--random_scenes" ./submit_chain.sh 3`
Evaluation: `TASK=4 STATES=all SEEDS=0-9 CKPT_RES=runs/res_task04_a0.1_s0_rand/ckpt_latest.pt sbatch eval_residual.slurm` (for the baseline, leave out `CKPT_RES`).
