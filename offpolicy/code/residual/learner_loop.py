"""ResFiT residual-TD3 learner loop, ported from resfit/rl_finetuning/scripts/train_residual_td3.py (CC BY-NC 4.0,
amazon-far/residual-offpolicy-rl @ 66262b06) for: several parallel envs, low-dim observations, online-only data.
Runs in the "resfit" env. Used by train.py (LIBERO) AND tests/test_toy_learner.py, so the test exercises this exact code.

Block-by-block origin (repo line numbers):
  make_config ............ hydra structured config + dotlist overrides  (train_residual_td3.py:1192-1195, config/*.py)
  Learner.__init__ ....... QAgent(..., residual_actor=True) l.365-372; replay buffer l.390-410
  add_transitions ........ _add_transitions_to_buffer l.147-199 (+ [OURS] one MultiStepTransform per env)
  warmup ................. env warm-up l.718-792 (+ [OURS] state-standardizer stats from the warm-up data)
  critic_warmup .......... _run_critic_warmup l.867-937 (uniform sampling, so the PER branch is not ported)
  collect_step ........... main loop (1) l.944-993
  update ................. main loop (4) l.1023-1088 (+ [OURS] updates x num_envs to keep the per-transition UTD)
Not ported: LeRobot dataset / offline buffer (online-only, user decision), HF buffer caches, W&B, PER priority updates
(sampling_strategy must be "uniform", the repo default rlpd.py:197).

Env interface expected (residual/vec_env.py for LIBERO, tests/toy_env.py for the toy):
  reset() -> raw_obs;  step(residual: torch [E, A]) -> raw_next_obs, reward [E], terminated [E] bool, truncated [E] bool,
  info with "scaled_action" [E, A] (executed combined normalized action) and "final_obs" (list of E raw obs or None;
  SAME_STEP autoreset, as dexmg.py:667-673). raw_obs = {"state": [E, Ds] raw, "base_naction": [E, A],
  optional "extra": [E, De] appended AFTER standardization (e.g. the task one-hot)}.
"""
from __future__ import annotations

import os
import sys
import time

import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from torchrl.data import LazyTensorStorage, TensorDictPrioritizedReplayBuffer
from torchrl.envs.transforms import Compose

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "resfit_port"))

from resfit.rl_finetuning.config.residual_td3 import ResidualTD3DexmgConfig  # noqa: E402
from resfit.rl_finetuning.off_policy.common_utils import utils  # noqa: E402
from resfit.rl_finetuning.off_policy.rl.q_agent import QAgent  # noqa: E402
from resfit.rl_finetuning.utils.normalization import StateStandardizer  # noqa: E402
from resfit.rl_finetuning.utils.rb_transforms import MultiStepTransform  # noqa: E402

LOWDIM_KEYS = ["observation.state", "observation.base_action"]  # train_residual_td3.py:360 (minus images)


def make_config(overrides: list[str] | None = None):
    """OmegaConf.structured(ResidualTD3DexmgConfig) + dotlist overrides, like the repo's hydra entry point
    (train_residual_td3.py:1192-1195). [OURS] stddev_schedule is recomputed from algo.stddev_max/min/step after the
    overrides: it is an init=False field filled in __post_init__ (rlpd.py:213-216), so a plain override of stddev_max
    would otherwise leave the schedule at its default (see README, "repo quirks")."""
    cfg = OmegaConf.structured(ResidualTD3DexmgConfig)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    a = cfg.algo
    cfg.algo.stddev_schedule = f"linear({a.stddev_max},{a.stddev_min},{a.stddev_step})"
    return cfg


class PerEnvNStep:
    """[OURS] One repo MultiStepTransform (utils/rb_transforms.py) per env. Each env's transitions go through ITS OWN
    transform, exactly as the repo sends its single env's stream through the buffer's transform on rb.add. The emitted
    n-step transitions then go into one shared buffer that has no transform. tests/test_nstep_multienv.py checks that
    the stored transitions equal those of one repo-style buffer per env."""

    def __init__(self, num_envs: int, n_steps: int, gamma: float):
        self.n_steps, self.gamma, self.num_envs = n_steps, gamma, num_envs
        self.reset()

    def reset(self):
        """(Re)create the per-env windows (e.g. after resuming, when the envs restart their episodes)."""
        # The replay buffer wraps its transform in a Compose (torchrl ReplayBuffer.__init__); we do the same.
        self.transforms = [Compose(MultiStepTransform(n_steps=self.n_steps, gamma=self.gamma))
                           for _ in range(self.num_envs)]

    def __call__(self, env_idx: int, td: TensorDict) -> TensorDict | None:
        """td: one transition with batch_size [1] (as built in train_residual_td3.py:182-197). Returns exactly what
        the repo's rb.add(td) would store, or None while the window fills: TensorDictPrioritizedReplayBuffer inherits
        TensorDictReplayBuffer.add, which does `data = self._transform.inv(data)` and stores the result
        (torchrl 0.9.2, data/replay_buffers/replay_buffers.py:1379-1392)."""
        return self.transforms[env_idx].inv(td)


class Learner:
    def __init__(self, cfg, state_dim: int, action_dim: int, num_envs: int, residual_mask=None, device="cuda"):
        assert cfg.algo.offline_fraction == 0.0, "online-only port (user decision); set algo.offline_fraction=0.0"
        assert cfg.algo.sampling_strategy == "uniform", "PER priority updates are not ported"
        self.cfg, self.num_envs = cfg, num_envs
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.mask = None if residual_mask is None else torch.tensor(residual_mask, dtype=torch.float32, device=self.device)
        # train_residual_td3.py:365-372 (images -> none: rl_cameras=[], low-dim mode [OURS])
        self.agent = QAgent(obs_shape=(0, 0, 0), prop_shape=(state_dim,), action_dim=action_dim, rl_cameras=[],
                            cfg=cfg.agent, residual_actor=True, residual_action_mask=residual_mask)
        # train_residual_td3.py:390-410; uniform sampling = alpha = beta = 0, never updating priorities
        self.online_batch_size = int(cfg.algo.batch_size * (1 - cfg.algo.offline_fraction))  # l.393
        self.rb = TensorDictPrioritizedReplayBuffer(
            storage=LazyTensorStorage(max_size=cfg.algo.buffer_size, device="cpu"),
            alpha=0.0, beta=0.0, eps=1e-6, priority_key="_priority",
            transform=None,  # [OURS] the n-step transform is applied per env before adding (PerEnvNStep)
            pin_memory=self.device.type == "cuda", prefetch=cfg.algo.prefetch_batches,
            batch_size=self.online_batch_size,
        )
        self.nstep = PerEnvNStep(num_envs, cfg.algo.n_step, cfg.algo.gamma)
        self.standardizer: StateStandardizer | None = None
        self.global_step = 0
        self.actor_updates = 0
        self.num_updates = 0

    # ------------------------------------------------------------------ observations
    def prep(self, raw: dict) -> dict[str, torch.Tensor]:
        """Raw env obs -> agent obs, as BasePolicyVecEnvWrapper._augment_obs (residual_env_wrapper.py:170-178):
        observation.state = standardize(state) [++ extra], observation.base_action = normalized base action."""
        state = torch.as_tensor(raw["state"], dtype=torch.float32, device=self.device)
        state = self.standardizer.standardize(state)
        if raw.get("extra") is not None:
            state = torch.cat([state, torch.as_tensor(raw["extra"], dtype=torch.float32, device=self.device)], -1)
        base = torch.as_tensor(raw["base_naction"], dtype=torch.float32, device=self.device)
        return {"observation.state": state, "observation.base_action": base}

    def _prep_final(self, final_obs_list):
        if final_obs_list is None:
            return None
        out = []
        for fo in final_obs_list:
            if fo is None:
                out.append(None)
            else:
                p = self.prep({k: (v if v is None else torch.as_tensor(v)[None]) for k, v in fo.items()})
                out.append({k: v[0] for k, v in p.items()})
        return out

    # ------------------------------------------------------------------ buffer
    def add_transitions(self, obs, next_obs, actions, reward, done, final_obs=None):
        """Port of _add_transitions_to_buffer (train_residual_td3.py:147-199) with a per-env n-step transform."""
        obs_keys_set = set(LOWDIM_KEYS)
        for i in range(self.num_envs):
            if done[i] and final_obs is not None and final_obs[i] is not None:  # l.168-170
                next_obs_i = dict(final_obs[i])
            else:
                next_obs_i = {k: v[i] for k, v in next_obs.items()}  # l.172
            curr_obs_i = {k: v[i] for k, v in obs.items()}
            curr_obs_i = {k: v.cpu() for k, v in curr_obs_i.items() if k in obs_keys_set}  # l.177
            next_obs_i = {k: v.cpu() for k, v in next_obs_i.items() if k in obs_keys_set}
            td = TensorDict(
                {
                    "obs": TensorDict(curr_obs_i, batch_size=[]),
                    "next": TensorDict(
                        {
                            "obs": TensorDict(next_obs_i, batch_size=[]),
                            "done": torch.as_tensor(done[i]).cpu(),
                            "reward": torch.as_tensor(reward[i], dtype=torch.float32).cpu(),
                        },
                        batch_size=[],
                    ),
                    "action": torch.as_tensor(actions[i], dtype=torch.float32).cpu(),
                    "_priority": torch.tensor(10.0, dtype=torch.float32),  # l.194
                },
                batch_size=[],
            ).unsqueeze(0)
            out = self.nstep(i, td)
            if out is not None:
                self.rb.add(out)

    # ------------------------------------------------------------------ warm-up
    def _random_residual(self, raw_obs):
        """train_residual_td3.py:730-745 (+ [OURS] mask: no residual on masked dims)."""
        E, A, s = self.num_envs, self.action_dim, self.cfg.algo.random_action_noise_scale
        rand = (torch.rand((E, A), device=self.device) * 2 - 1) * s
        if not self.cfg.algo.use_base_policy_for_warmup:
            rand = rand - torch.as_tensor(raw_obs["base_naction"], dtype=torch.float32, device=self.device)
        if self.mask is not None:
            rand = rand * self.mask
        return rand

    def warmup(self, env, raw_obs, log=print):
        """Env warm-up until learning_starts transitions (train_residual_td3.py:718-792). [OURS] Transitions are staged
        raw, the StateStandardizer is fit on all staged states (min_std = offline_data.min_state_std, residual_td3.py:22),
        then they are standardized and inserted in collection order (the repo takes these stats from the demo dataset,
        l.254-258, which we don't have)."""
        staged, n, reward_sum, episodes = [], 0, 0.0, 0
        while n < self.cfg.algo.learning_starts:
            res = self._random_residual(raw_obs)
            nxt, reward, term, trunc, info = env.step(res)
            done = term | trunc
            staged.append((raw_obs, nxt, info["scaled_action"], reward, done, info.get("final_obs")))
            reward_sum += float(torch.as_tensor(reward).sum())
            episodes += int(torch.as_tensor(done).sum())
            n += self.num_envs
            raw_obs = nxt
        states = [torch.as_tensor(s[0]["state"], dtype=torch.float32) for s in staged]
        for s in staged:
            if s[5] is not None:
                states += [torch.as_tensor(fo["state"], dtype=torch.float32)[None] for fo in s[5] if fo is not None]
        states = torch.cat(states, 0)
        self.standardizer = StateStandardizer(states.mean(0), states.std(0), min_std=self.cfg.offline_data.min_state_std,
                                              device=self.device)
        for o, nx, act, r, d, fo in staged:
            self.add_transitions(self.prep(o), self.prep(nx), act, r, d, self._prep_final(fo))
        log(f"[warm-up] {n} transitions, {episodes} episodes, success rate {reward_sum / max(episodes, 1):.3f}, "
            f"buffer {len(self.rb)}")
        return raw_obs, dict(warmup_transitions=n, warmup_episodes=episodes, warmup_success=reward_sum / max(episodes, 1))

    def critic_warmup(self, log=print):
        """_run_critic_warmup (train_residual_td3.py:867-937): critic-only updates, stddev 0 (l.889)."""
        metrics = {}
        for i in range(self.cfg.algo.critic_warmup_steps):
            batch = self.rb.sample(self.online_batch_size).to(self.device, non_blocking=True)
            metrics = self.agent.update(batch, stddev=0.0, update_actor=False, bc_batch=None, ref_agent=self.agent)
            self.num_updates += 1
            if i % 1000 == 0:
                log(f"[critic warm-up] {i}/{self.cfg.algo.critic_warmup_steps} critic_qt={metrics['train/critic_qt']:.4f} "
                    f"critic_loss={metrics['train/critic_loss']:.4f}")
        return metrics

    # ------------------------------------------------------------------ main loop
    def collect_step(self, env, raw_obs):
        """train_residual_td3.py:944-993 (one vector step)."""
        obs = self.prep(raw_obs)
        with torch.no_grad(), utils.eval_mode(self.agent):
            stddev = utils.schedule(self.cfg.algo.stddev_schedule, self.global_step)
            action = self.agent.act(obs, eval_mode=False, stddev=stddev, cpu=False)
        if self.cfg.algo.progressive_clipping_steps > 0:  # l.949-951
            action = action * min(1.0, self.global_step / self.cfg.algo.progressive_clipping_steps)
        nxt, reward, term, trunc, info = env.step(action)
        done = term | trunc  # l.954
        self.add_transitions(obs, self.prep(nxt), info["scaled_action"], reward, done,
                             self._prep_final(info.get("final_obs")))
        self.global_step += self.num_envs  # l.1018
        return nxt, reward, done, info, stddev

    def update(self, stddev):
        """train_residual_td3.py:1023-1088. [OURS] num_updates_per_iteration * num_envs updates per vector step, so the
        per-transition UTD and the 1-actor-per-cadence-critic-updates ratio equal the repo's num_envs == 1 case."""
        cfg = self.cfg.algo
        metrics = {}
        if not (self.global_step % cfg.update_every_n_steps == 0 or self.global_step == self.num_envs):
            return metrics
        actor_update_cadence = cfg.num_updates_per_iteration // cfg.actor_updates_per_iteration  # l.1025
        for i in range(cfg.num_updates_per_iteration * self.num_envs):
            batch = self.rb.sample(self.online_batch_size).to(self.device, non_blocking=True)
            update_actor = (i + 1) % actor_update_cadence == 0  # l.1046
            if update_actor:
                if cfg.actor_lr_warmup_steps > 0:  # l.1050-1055
                    lr = self.cfg.agent.actor_lr * min(1.0, self.actor_updates / cfg.actor_lr_warmup_steps)
                    for g in self.agent.actor_opt.param_groups:
                        g["lr"] = lr
                self.actor_updates += 1
            metrics = self.agent.update(batch, stddev, update_actor, bc_batch=None, ref_agent=self.agent)
            self.num_updates += 1
            metrics["data/batch_terminal_R"] = batch["next"]["reward"][~batch["nonterminal"]].mean()  # l.1085-1086
            metrics["data/terminal_share"] = (~batch["nonterminal"]).float().mean()
        return metrics

    @torch.no_grad()
    def act_eval(self, raw_obs):
        """Deterministic residual for evaluation: eval_mode=True -> distribution mean, stddev 0 (evaluate_dexmg.py:176)."""
        with utils.eval_mode(self.agent):
            return self.agent.act(self.prep(raw_obs), eval_mode=True, stddev=0.0, cpu=False)


def timer():
    t0 = time.time()
    return lambda: time.time() - t0
