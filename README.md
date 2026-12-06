# Residual RL on a fine-tuned Octo policy: a LIBERO-Spatial study

EEE 598 (RL for Robotics), Team 7: Meenakshisundram Ganapathi Subramanian and Abhinav Viswanathan.
Code, evaluation results and scripts behind the report *"Residual RL on a Fine-Tuned Octo Policy: A LIBERO-Spatial Study"*.

We fine-tune Octo-Small on LIBERO-Spatial (81.3% over all 10 tasks, 1,219 of 1,500 episodes), freeze it, and train a small
residual policy on top of it for the three weakest tasks (4: top drawer, 9: wooden cabinet, 7: stove). Two recipes are compared:
an on-policy PPO residual (ResiP-style, by Abhinav) and an off-policy residual (ResFiT-style, by Meenakshisundram).

## Run it (CPU only, under a minute)

```bash
python3 -m pip install -r requirements.txt     # numpy, matplotlib
bash reproduce_all.sh
```

No simulator, GPU, Octo checkpoint or Slurm is needed. The script re-computes every table and figure from the saved
per-episode evaluation files in this repository and writes text to `outputs/` and figures to `outputs/offpolicy/` and `ppo/figures/`.

Expected output (all computed from files, none typed in):

| Report item | Expected |
|---|---|
| Table I, fine-tuned Octo, tasks 4 / 7 / 9 / all | 44.0 / 72.7 / 61.3 / 81.3 (1,219 of 1,500) |
| Table II, PPO on all 50 starts, gain over Octo with 95% CI | task 4 +10.4 [−1.4, +22.4]; task 9 +10.6 [+2.8, +18.6]; task 7 −0.4 [−4.6, +3.8]; task 7 with α = 0.1: −8.4 [−13.8, −3.0] |
| Table III, 15 held-out starts: Octo / PPO / off-policy | task 4: 34.7 / 52.0 / 89.3; task 9: 56.7 / 63.3 / 81.3; task 7: 82.0 / 78.7 / 86.7 |
| Table III, off-policy − PPO with 95% CI | +37.3 [+17.3, +56.0]; +18.0 [+5.3, +32.7]; +8.0 [−4.7, +22.0] |
| Figs. 2(a), 2(b), 3, 4 | regenerated as PNG/PDF; they match the figures in the report |

Confidence intervals are percentile bootstraps over start positions (10,000 resamples, numpy `default_rng` seed 0).

## What is in the repository

```
reproduce_all.sh          one command: all tables and figures
requirements.txt
ppo/                      PPO (ResiP-style) residual, by Abhinav. Has its own README with an item map
  code/                   trainer, vectorised LIBERO + Octo wrapper, Slurm scripts, STEPS.md (setup, smoke tests, commands)
  results/                per-episode CSVs: 50 starts x 10 runs per task, plus the matched Octo baseline
  logs/ scripts/ figures/ clips/ env/ sacct/
offpolicy/                off-policy (ResFiT-style) residual, by Meenakshisundram
  code/residual/          trainer, evaluation, environment, Octo batch server, Slurm scripts; its README has a file table
  code/eval, code/octo_libero_policy/   the Octo evaluation harness the residual code imports
  results/eval_final_10seeds/   per-seed held-out results (10 seeds x 15 starts per task) and the matched Octo baseline
  results/runs/           training and held-out-check logs of the three final runs
  clips/                  rollout videos
  env/                    conda environment exports
  reproduce_offpolicy.py  CPU script behind Table III and Figs. 2(b), 3, 4
```

## Protocol in brief

- **Base policy.** Octo-Small fine-tuned for 50k steps on LIBERO-Spatial; action chunks of 4; episodes up to 220 steps.
- **Residual.** The executed action is `a = clip(a_octo + α·tanh(u), −1, 1)` on the 6 arm dimensions; Octo keeps the gripper. α = 0.1 unless a run says otherwise (the final PPO run on task 7 uses α = 0.05 and a residual penalty of 0.005). The reward is 1 on success.
- **PPO.** 16 environments × 128 steps, 5 epochs × 4 minibatches, clip 0.2, learning rate 1e-4, target KL 0.01, γ = 0.995, λ = 0.95. About 1.6M simulator steps per task on random layouts. The actor sees 21 inputs; the critic also sees object positions.
- **Off-policy.** TD3-style actor with 10 LayerNorm Q-networks, a 200k replay buffer, 3-step returns, 4 critic updates per simulator step and 1 actor update per 4 critic updates. 300k steps per task, trained on 35 of the 50 starts. The observation includes object poses (119 dimensions; 123 on task 4) and no images.
- **Evaluation.** 10 runs per start; Octo's sampling noise differs from run to run. All-50-starts results are reported for PPO. Head-to-head results use the 15 held-out starts (`ppo/code/split.json`).

## Compute

Training wall-clock, one A100 per job, summed over chained Slurm jobs (sacct elapsed time):

| Task | PPO, about 1.6M steps | Off-policy, 300k steps |
|---|---|---|
| 4 top drawer | 7.4 h | 5.7 h |
| 9 wooden cabinet | 8.1 h | 5.9 h |
| 7 stove | 8.4 h | 5.9 h |

PPO totals include short crashed start-ups (task 7). Each off-policy task was trained as two chained jobs: the first stopped at its 215-minute time budget (about 186k steps on task 9) and the second resumed from the checkpoint, which stores the replay buffer; n-step return windows restart at the resume point. The two failed start-up attempts on task 4 (about 20 minutes each) are not counted. The off-policy method uses about 5× fewer simulator steps but each step is slower (4 critic updates through 10 Q-networks), so the wall-clock gap is much smaller than the step gap.

## Re-running training and evaluation (optional, needs a GPU cluster)

Training was run on ASU's Sol cluster. The Slurm scripts and conda environment files are included (`ppo/env/`, `offpolicy/env/`), and `ppo/code/STEPS.md` and `offpolicy/code/residual/README.md` give the commands. This needs LIBERO, the Octo code and the fine-tuned Octo checkpoint. The scripts keep the absolute cluster paths they were run with (listed in `offpolicy/PATHS.txt` and in `ppo/README.md`); change them to your own. We only tested on Sol, and the grader script above does not use any of this.

## Checkpoints

- PPO residual policies: `ppo/checkpoints/` holds the four final checkpoints (`ckpt_latest.pt`, about 1.8 MB each: actor, critic, optimizer and normalizer state) for task 4, task 9, task 7 (final, alpha 0.05 with penalty) and task 7 (alpha 0.1). `ppo/checkpoints/SHA256SUMS` lists their hashes (`cd ppo && sha256sum -c checkpoints/SHA256SUMS`).
- Off-policy residual policies (about 218 MB each, with critics and optimizer state) and the fine-tuned Octo checkpoint (546 MB) are too large for this repository and are available on request. The reproduction script does not need them.

## Limitations

- One training seed per configuration; the intervals reflect start-position and evaluation variability only.
- PPO and off-policy are not a controlled comparison. They differ in observations (the off-policy actor sees object poses), training starts (random layouts against 35 fixed starts), step budgets (1.6M against 300k) and the task 7 setting. The report states this too.
- On the 15 held-out starts, PPO's own gains over Octo are not significant (all three intervals include zero); the off-policy gains are significant on tasks 4 and 9. On task 7 neither recipe shows a clear gain.
- The Octo baseline appears with slightly different numbers where it was evaluated in separate runs (the PPO and off-policy evaluations of the same held-out starts: 54.0 and 56.7 on task 9, 80.0 and 82.0 on task 7). Each comparison uses the matching baseline.

## Licence and credits

Our code is MIT-licensed (`LICENSE`); see `NOTICE.md` for the exceptions. The PPO code derives from the ResiP reference implementation (MIT). The off-policy code derives in part from the ResFiT reference implementation (CC BY-NC 4.0), so those files are for non-commercial use.
