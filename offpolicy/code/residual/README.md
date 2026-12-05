# residual/ — ResFiT residual off-policy RL on the frozen Octo-Small LIBERO-Spatial policy

Goal: one residual policy per LIBERO-Spatial task (0-based task index is a flag everywhere; first task 9), trained with
the official ResFiT code ("Residual Off-Policy RL for Finetuning Behavior Cloning Policies", arXiv 2509.19301) on top of
the frozen Octo-Small checkpoint `/scratch/mganapa3/octo_runs/libero_spatial_octo_small` step 50000.

**Reference code**: `/scratch/mganapa3/residual-offpolicy-rl` (read-only clone of github.com/amazon-far/residual-offpolicy-rl)
at commit **`66262b06a0caf159fb001504949b7b48ccda5f64`**. Line numbers below refer to that commit.

**License**: the reference repo is **CC BY-NC 4.0** (`resfit_port/LICENSE`, copied verbatim; third-party notices in
`resfit_port/THIRD-PARTY`). Files copied from it keep their headers (Amazon CC-BY-NC-4.0; `utils.py` Facebook MIT;
`rb_transforms.py` Meta MIT), and any modified copy says so in a notice. Code in this folder that derives from the repo is
therefore for **non-commercial use only**.

Tags: **[REPO]** taken from the reference repo · **[OURS]** our choice, not specified by repo or paper · **NOT SPECIFIED** =
neither the repo nor the paper says.

## Processes and conda envs
| process | conda env | file |
|---|---|---|
| Octo policy server (one, shared) | `octo` (unchanged) | `octo_batch_server.py` (or the unmodified `eval/policy_server.py` for 1 client) |
| LIBERO env workers | `libero` (unchanged, Py 3.8) | `residual_env.py` |
| learner (Phase 2-3) | NEW `resfit` (Py 3.10, torch 2.x, torchrl 0.9.2) | `train.py`, `eval_residual.py` |

The libero env can't host the learner: it has Python 3.8 and torch 1.11, with no `torch.func`, which `critic.py:13` needs. torchrl/tensordict 0.9
also need Python ≥ 3.9 and torch ≥ 2.1. Keeping LIBERO in its own unchanged env keeps the simulator identical to the baseline harness.
Use conda **activation**, as `eval/run_eval.sh` does: the libero env sets `MUJOCO_GL=egl` and
`LIBERO_CONFIG_PATH=/scratch/mganapa3/libero_config`, which points to the LIBERO copy at `/scratch/mganapa3/LIBERO`.

## Files (Phase 1)
| file | what it does | where it comes from |
|---|---|---|
| `split.py` | loads / validates `split.json` (train vs held-out init-state indices per task); generates one with a fixed seed if missing (`"generated": true`) | [OURS] |
| `split.json` | **the teammate's split** (`teammate_split.json`, tasks 0-9, 35 train / 15 held-out, lists verbatim, `"generated": false`). The old generated placeholder is `split_placeholder.json` | teammate |
| `baseline_subset.py` → `baseline_split.json` | baseline success on train / held-out scenes, using the existing 50k `results.json` files (per-scene episodes, `trial` = init-state index) | [OURS] |
| `results_io.py` | results.json in the baseline format (`libero_client.py:74-79, 118-138`), plus a `residual` block | format from `eval/libero_client.py` |
| `octo_batch_server.py` | multi-client Octo server with the same protocol as `eval/policy_server.py`. Concurrent `act` requests become one `sample_actions` call, padded to `--max_batch`. Each client keeps its own history and `t`. Reuses `OctoLiberoPolicy._observation` and `octo_gripper_to_env` | [OURS]. Per-request semantics = `octo_libero_policy/policy.py:79-90` |
| `residual_env.py` | `ResidualLiberoEnv`: one task (`--task_id`), reset by init-state index, Octo queried once per 4-step chunk, executes `a_base + residual` (normalized space, then clipped), reward 1 on success, ends on success or 220 steps, returns low-dim obs + current base action. Has `zero_residual` exact mode, `--smoke` and `--serve` modes | env loop = `eval/libero_client.py:90-113`. Base+residual combination = [REPO] `residual_env_wrapper.py:130-145`, `normalization.py`. Terminal-obs zero base action = [REPO] `residual_env_wrapper.py:180-192`. Terminated/truncated semantics = [REPO] `dexmg.py:315-318` |
| `resfit_port/resfit/rl_finetuning/utils/normalization.py` | `ActionScaler` / `StateStandardizer` | [REPO] verbatim copy of `resfit/rl_finetuning/utils/normalization.py` |
| `smoke/run_smoke.sh` | Phase-1 tests T1 / T2 (below) | [OURS] |
| `smoke/record_replay.py`, `smoke/run_record_replay.sh` | recording proxy / replay server for the policy protocol; T1b exactness test | [OURS] |
| `smoke/render_determinism_probe.py` | sim-state vs rendered-image reproducibility across processes | [OURS] |

### Action path (`residual_env.py`)
- `base_n = ActionScaler.scale(a_base)`. The scaler is built as in `train_residual_td3.py:246-251`, from dataset min/max with
  `action_scale` = `agent.actor.action_scale` (default 0.1, `residual_td3.py:97`) and `min_range_per_dim` 0.1
  (`residual_td3.py:21`). Stats come from Octo's `dataset_statistics.json`, i.e. the base policy's training data.
  **[OURS]**: the gripper dim uses [-1, 1], because the stored gripper stats use Octo's 0/1 convention.
- `combined_n = base_n + [1,1,1,1,1,1,0] * residual` **[OURS: residual on arm dims 0-5 only]**. The residual is
  `action_scale·tanh(·)` from the actor (`actor.py:172`).
- `a_env = unscale(combined_n)` (clamps to [-1,1] first, `normalization.py:128-132`). Then `a_env[6] = a_base[6]`
  **[OURS: gripper = Octo's]**, then `clip(a_env, -1, 1)` **[OURS]**. This last clip equals the OSC controller's own input
  clip (`robosuite/controllers/base_controller.py:120`), so it changes nothing that is executed.
- `info["scaled_action"] = combined_n`, unclamped, as the repo stores it (`residual_env_wrapper.py:145` →
  `train_residual_td3.py:754, 978`).

### Observation (**[OURS]**, low-dim; the paper uses images + joint state and explicitly *no* object state, Sec. IV-A)
`state` = `robot0_proprio-state` (39) ++ `object-state` (70), raw float32; the learner standardizes it. Verified orders
(task 9): proprio = `joint_pos(7), joint_pos_cos(7), joint_pos_sin(7), joint_vel(7), eef_pos(3), eef_quat(4),
gripper_qpos(2), gripper_qvel(2)`; object = for `akita_black_bowl_1, akita_black_bowl_2, cookies_1,
glazed_rim_porcelain_ramekin_1, plate_1`: `pos(3), quat(4), to_robot0_eef_pos(3), to_robot0_eef_quat(4)`.
`task_onehot` (10). `base_action` / `base_naction` (7) = Octo's action for the next step, raw and normalized.
Not included: fixture poses (wooden cabinet, stove) and drawer joint state. That matters for task 4; to discuss before task 4.

## Verification (Phase 1)
**Baseline on the TEAMMATE's split (current `split.json`)**, from the same 3-seed 50k evals (`baseline_split.json`):

| task | all 50 | train 35 | held-out 15 (per seed) |
|---|---|---|---|
| 9 | 61.3 % | 63.8 % | **55.6 %** (8, 8, 9) |
| 7 | 72.7 % | 69.5 % | **80.0 %** (12, 12, 12) |
| 4 | 44.0 % | 51.4 % | **26.7 %** (5, 3, 4) |

Superseded: baseline on our earlier generated placeholder split (`baseline_split_placeholder.json`):

| task | all 50 | train 35 | held-out 15 (per seed) |
|---|---|---|---|
| 4 | 44.0 % | 39.0 % | 55.6 % (8, 11, 6) |
| 7 | 72.7 % | 73.3 % | 71.1 % (9, 11, 12) |
| 9 | 61.3 % | 57.1 % | **71.1 %** (11, 10, 11) |

With this generated split, task 9's held-out baseline is already 71 %. Any comparison with the teammate's PPO number
(61 → ~72 %) therefore needs **their** held-out indices.

**T2 — zero residual through the full scaled path** (`smoke/run_smoke.sh T2 9 0,1,2 8`): a_res = 0 through
`ActionScaler.scale` → `+0` → `unscale` → clips, with 8 parallel workers sharing one `octo_batch_server.py`. All 50 init
states per seed: **33/50, 33/50, 28/50 → 62.7 %** (94/150). The baseline on the same 50 scenes × 3 seeds is 61.3 %
(92/150). PASS (target 61 ± 10 %). Max |executed − Octo action| after the controller's clip = 1.7e-7 (float32 round trip).
Throughput (with two other JAX servers on the GPU at the same time): 108 ms per padded batch of 8, 2.7 real rows per batch,
~19 queries/s ≈ 75 policy steps/s over 8 workers. To be re-measured without contention.

**T1 — bit-exact vs a fresh run of the unmodified client: NOT achievable, because the harness itself is not
bit-reproducible** (`smoke/run_smoke.sh T1 9 0`). Ours (exact zero-residual mode, unmodified `eval/policy_server.py`)
scored 29/50 and the reference `eval/run_eval.sh` scored 29/50, but 30 scenes differ in (success, steps). Diagnosis:
- **T1b** (`smoke/run_record_replay.sh 9 0 50`): two runs of the unmodified client (A, B; same seed, fresh servers,
  recording proxy `smoke/record_replay.py`) give 29/50 vs 30/50, with 24 of 50 scenes differing. Whenever the server got an
  identical image it returned an identical action (max diff 0.0), so Octo/JAX is deterministic. The images first differed
  at message 17.
- `smoke/render_determinism_probe.py`, two processes, same init state + same 60 actions: sim state diff **0.0**. The
  agentview images differ on 7 of 60 steps by **≤ 1 intensity level** in a few pixels. EGL rendering is not
  bit-reproducible, Octo reacts to the tiny pixel change, and the trajectories diverge.
- **Replaying recording A into `residual_env.py --residual_mode exact`** (the replay server returns A's recorded actions
  and checks image hashes): our wrapper sent the same command sequence (2167 messages, 2115 action chunks) and reproduced
  **all 50 scenes' (success, steps) exactly** (0 differences). Image bytes differed from query 5 on, which is the same
  rendering noise. ⇒ **Our episode logic (reset, settle, chunking, stepping, success/timeout) is exactly that of
  `eval/libero_client.py`.**
- Consequence for all evaluations here and in the baseline: at a fixed seed, per-scene outcomes are not reproducible
  run to run. Only success *rates* over many episodes are meaningful.

Correction to the Phase-0 report: with conda activation, LIBERO resolves to `/scratch/mganapa3/LIBERO/libero/libero`
(`LIBERO_CONFIG_PATH`), not the openpi copy. The files cited (`bddl_base_domain.py`, `env_wrapper.py`, the task-9 init
states and bddl) are byte-identical in both copies.

## Phase 2 — learner port (`resfit` env)
**Env** `/scratch/mganapa3/envs/resfit` (`env/create_resfit_env.sh`, freeze in `env/pip_freeze_resfit.txt`): Python 3.10.22,
torch 2.7.1+cu126, torchvision 0.22.1, torchrl 0.9.2 (the repo README.md:34 pin; uploaded before torch 2.8, so it is built
for 2.7; its C++ extension loads), tensordict 0.9.1, numpy 1.26.4 (< 2 so arrays pickle across to the libero env),
hydra-core 1.3.8, omegaconf, einops, tabulate, psutil, pyyaml, wandb (import only), pytest.

**Copied files** (`resfit_port/resfit/rl_finetuning/`, same relative paths as the repo, so the repo's own
`resfit.rl_finetuning...` imports work unchanged). Exact edits are in `PORT_DIFF.patch`.
| file | status |
|---|---|
| `config/rlpd.py`, `config/residual_td3.py` | verbatim (dataclass configs; hydra ConfigStore registration kept) |
| `off_policy/common_utils/{__init__,utils,helper,data_aug}.py`, `off_policy/rl/__init__.py` | verbatim |
| `off_policy/networks/{encoder,min_vit}.py` | verbatim (imported by q_agent.py, not used in low-dim mode) |
| `utils/rb_transforms.py` (MIT, Meta), `utils/normalization.py` | verbatim |
| `off_policy/rl/q_agent.py` | **edited [OURS]**: `rl_cameras=[]` ⇒ low-dim mode (no encoders, `encoder_opt=None`, `_encode` returns an empty `[B,0]` feature, unbatched check on `observation.state`); optional `residual_action_mask` buffer multiplied into every action `_act_default` returns (env actions, target actions, actor-loss actions, eval actions) |
| `off_policy/rl/actor.py` | **edited [OURS]**: `repr_dim == 0` ⇒ no `compress` layer; policy MLP input = `cat(observation.state, observation.base_action)`. `build_fc`, init, `action_scale`, TruncatedNormal unchanged |
| `off_policy/rl/critic.py` | **edited [OURS]**: `num_patch == 0` ⇒ `SpatialEmbQEnsemble` has no spatial trunk; heads get `cat(observation.state, action)`. Heads, vmap, per-head init, min-of-2 target, ensemble-mean policy value unchanged |
| `utils/checkpoint.py` | **edited [OURS]**: `save_checkpoint` tolerates `encoder_opt is None` |
Not copied: `train_residual_td3.py` (ported, see next), `evaluate_dexmg.py`, `wrappers/`, `dexmg/`, `lerobot/`,
`hugging_face.py`, `performance.py`, `dtype.py` (image/env/dataset specific).

**`learner_loop.py`** — port (not a copy) of `train_residual_td3.py` (no meaningful raw diff; mapping instead):
| ours | repo `train_residual_td3.py` | change |
|---|---|---|
| `make_config` | hydra entry l.1192-1195 + `config/*.py` | [OURS] recomputes `algo.stddev_schedule` after overrides (quirk below) |
| `Learner.__init__` | QAgent l.365-372; online buffer l.390-410 | `rl_cameras=[]`, residual mask; `transform=None` on the buffer (n-step done per env) |
| `PerEnvNStep` | `MultiStepTransform` on the buffer l.406 | [OURS] one `Compose(MultiStepTransform)` per env, called with `.inv(td)` exactly as `TensorDictReplayBuffer.add` does (torchrl 0.9.2 replay_buffers.py:1379-1392) |
| `add_transitions` | `_add_transitions_to_buffer` l.147-199 | per-env n-step |
| `warmup` | l.718-792 | [OURS] state-standardizer stats fit on the warm-up data, then transitions inserted in order (repo: dataset stats l.254-258) |
| `critic_warmup` | `_run_critic_warmup` l.867-937 | PER branch not ported (uniform sampling, the default) |
| `collect_step` | l.944-993, 1018 | — |
| `update` | l.1023-1088 | [OURS] `num_updates_per_iteration × num_envs` updates per vector step (per-transition UTD 4, 1 actor update per 4 critic updates, as with 1 env) |
| `act_eval` | `evaluate_dexmg.py:176` | deterministic mean, stddev 0 |
Not ported: offline/demo buffer (online-only, user decision), HF caches, W&B, PER priority updates.

**Repo quirk found (verified by `tests/test_lowdim_agent.py::test_config_stddev_quirk_and_fix`)**: `stddev_schedule` is an
`init=False` field filled in `__post_init__` (`rlpd.py:213-216`). Overriding `algo.stddev_max/min` on the structured
config, as the hydra command lines in `shell/paper_runs/coffee/*` and `README.md` do, leaves the schedule at
`linear(0.05,0.05,300000)`. In the repo those `stddev_max=0.025` overrides therefore most likely had no effect (inferred
from the config mechanics; not run in the repo itself). With our default preset (0.05) this makes no difference;
`make_config` recomputes the schedule so overrides do take effect.

### Verification (Phase 2): `python -m pytest -q tests/` in the resfit env (log: `tests/pytest_all.log`)
- `test_nstep_multienv.py` (2): the stored n-step transitions from interleaved multi-env arrival through `PerEnvNStep` are
  **identical** (all keys, `torch.equal`) to one repo-style buffer per env. A single shared transform with interleaved envs
  gives different, wrong next-observations (negative control).
- `test_lowdim_agent.py` (4): actor input 126 = 119 + 7, critic head input 126; 10 heads; zero-init ⇒ residual exactly 0;
  masked gripper residual exactly 0 even with noise; critic + actor updates on real n-step batches are finite and change
  weights; ActionScaler round trip; stddev quirk and fix; default preset = (n 3, γ 0.99, action_scale 0.1, actor_lr 1e-6,
  UTD 4, 10 heads).
- `test_toy_learner.py` (1): toy point mass (`tests/toy_env.py`) through the exact `learner_loop.Learner` code
  (warm-up → critic warm-up → collect/update; 16 envs; repo hyperparameters, except learning_starts 2000, critic warm-up
  1000, actor_lr 1e-4, hidden 256). Criterion fixed beforehand: deterministic success on 256 fixed scenes ≥ base + 0.25.
  - toy v1 (bias 0.08 / radius 0.05 / horizon 40): base **0.762** → 0.941 / 0.977 / 0.977 / **0.980** at 2k/4k/6k/8k
    steps. Clear learning, but the criterion could not be met (base was mis-calibrated, not ~0.5) → FAIL.
  - toy v2 (bias 0.09 / radius 0.03 / horizon 50): base **0.676** → 0.504 (2k, below base) → 0.801 → 0.922 → **0.926**
    (8k) → PASS with **zero margin** (0.92578 ≥ 0.92578). Weak as stand-alone evidence. Note the early dip below base right
    after the actor starts updating.
  - extra run, toy v2 with `TOY_STEPS=12000` (`tests/pytest_toy_12k.log`): 0.676 → 0.691 / 0.906 / **0.973** / 0.934 /
    0.961 / 0.926 → PASS, again zero margin at the last point, but 0.91-0.97 from 4k on. Same seeds as the 8k run with a
    different curve ⇒ GPU training is not bit-reproducible.
  - Summary: in 3 runs the learner cut the failure rate from 24-32 % to 2-9 %. The single-endpoint criterion is noisy,
    so judge LIBERO runs by curves over several evaluations, not by one endpoint.
  - zero-init check inside the test: evaluation right after warm-up equals the base policy exactly.

## Phase 3 files — written, **UNTESTED** (only syntax-checked; see PROGRESS.md for the test steps)
| file | what it does | origin |
|---|---|---|
| `vec_env.py` | N LIBERO workers (`residual_env.py --serve`) as a vector env with SAME_STEP autoreset; held-out `evaluate()` | replaces `dexmg.py:562-689` (AsyncVectorEnv) |
| `train.py` | one residual per task (`--task_id`): `learner_loop` warm-up → critic warm-up → main loop, CSV logs, held-out eval, checkpoint/auto-resume, time budget / SIGUSR1 | `train_residual_td3.py:main` (+ [OURS] logging/ckpt) |
| `eval_residual.py` | deterministic residual (or `--zero_residual`), held-out scenes, seeds 0,1,2 → baseline-format results.json | `evaluate_dexmg.py:176` (deterministic mean) |
| `train_residual.sbatch` | 1 A100, 4 h, USR1 at -10 min, resumable, `TASK` required | `finetune_libero_spatial.sbatch` conventions |

### Measured speed (session 2, node sg046, A100 + 16 CPUs; `runs/smoke_t9`)
8 train workers + 5 eval workers + batched server + learner: **18.5-20 env steps/s** during training (UTD 4 ⇒ 32
critic + 8 actor updates per vector step), held-out eval of 15 episodes ≈ 50 s. Estimate for the default 300k steps
(eval every 10k): ≈ 270 min of training + ≈ 28 min of evals + ≈ 6 min startup and warm-ups ≈ **5.1 h ⇒ 2 jobs of 4 h**
(job 1 ≈ 208k steps with `--time_budget_min 215`, job 2 ≈ 1.6 h). The warm-up rate (~75/s) and critic-warm-up cost
(~12 ms/update) in this estimate are assumptions, not measurements.

## Task-4 FX variant (privileged fixture state) — `*_fx` files
**DISCLOSURE: this variant gives the residual PRIVILEGED simulator state that Octo (image-only), the ResFiT paper
(images + joint state, "no privileged object state", Sec. IV-A) and our task-9/7 runs do NOT have:** the top-drawer slide
position (joint `wooden_cabinet_1_top_level`, m) and the cabinet base position (body `wooden_cabinet_1_base`, xyz, m),
read from MuJoCo and appended to `state` (109 → 113; 123 with the task one-hot). Report task-4 results from it as such.
Why: the default low-dim obs has no drawer or cabinet state. In task 4 the target bowl sits in the open top drawer
(14-16 cm open across init states) and the cabinet shifts ~5 mm between scenes. Cabinet z is constant (0.905).
| file | copy of | change |
|---|---|---|
| `residual_env_fx.py` | `residual_env.py` | `--fixture_state` appends the 4 values (off ⇒ same code path, bit-identical on the same input) |
| `vec_env_fx.py` | `vec_env.py` | runs `residual_env_fx.py` workers; records `obs_dims` from the workers |
| `train_fx.py` | `train.py` | fixture state ON by default (`--no_fixture_state`); state size from the workers (asserts 123); `obs_config` in `run_args.json` + every checkpoint; resume refuses a mismatch |
| `eval_residual_fx.py` | `eval_residual.py` | reads `obs_config` from the checkpoint; `--zero_residual` runs with the fixture state on by default |
| `train_residual_fx.sbatch` | `train_residual.sbatch` | calls `train_fx.py`; TASK default 4; run dir `runs/task<TASK>_fx_seed<SEED>` |
| `tests/check_fixture_state_fx.py` | — | checks (dims, variation, live reads, flag-off equivalence) |
Verified (`smoke/fx_test/`): check script PASS; tiny training run PASS (checkpoint obs_config state_dim 123, actor input
130); `--zero_residual` task-4 held-out 15/45 = 33.3 % vs baseline 26.7 % (noise).

## Not verified / open
- Resume from a checkpoint (`train.py` load path; job 2 depends on it). Checkpoint saving is tested.
- `eval_residual.py --ckpt` (loading a trained residual for evaluation). The `--zero_residual` path is tested
  (30/45 = 66.7 % on the placeholder split's held-out scenes, against a 71.1 % baseline).
- `train_residual.sbatch` end-to-end (validated with `bash -n`, `sbatch --test-only`, and a local DONE re-run only).
- Cause of the session-2 worker-startup stall (seen only when two runs started workers at the same time).
- Task 4: object-state lacks the drawer joint and cabinet pose.
