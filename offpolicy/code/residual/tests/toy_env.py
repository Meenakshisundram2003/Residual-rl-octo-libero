"""[OURS] Toy vectorized env with the same interface as the LIBERO vec env (see learner_loop.py docstring).

2-D point mass, goal-reaching with a sparse reward, horizon 50, terminate on success (|p - g| < 0.03).
Frozen "base policy": proportional controller a = clip(g - p + bias(g), -1, 1), where bias = (+0.09, 0) for goals with
g_x > 0, else 0. Biased scenes settle 0.09 from the goal and only succeed if they pass within 0.03 of it on the way
(v1 used bias 0.08 / radius 0.05 / horizon 40: base success came out at 0.76, not the intended ~0.5).
A 3rd action dim plays the "gripper": the base sets it to +1, it is masked from the residual and has no effect.
Action path identical to residual_env.py: ActionScaler (action_scale 0.1) -> scale(base) + mask*res -> unscale ->
gripper = base -> clip to [-1, 1]. Dynamics p += 0.1 * a[:2]. SAME_STEP autoreset with info["final_obs"].
"""
import torch

from resfit.rl_finetuning.utils.normalization import ActionScaler

MASK = [1.0, 1.0, 0.0]


class ToyResidualVecEnv:
    def __init__(self, num_envs, seed=0, device="cpu", horizon=50, bias=0.09, radius=0.03, action_scale=0.1,
                 scenes=None, autoreset=True):
        self.E, self.H, self.bias, self.r, self.dev = num_envs, horizon, bias, radius, torch.device(device)
        self.scaler = ActionScaler(-torch.ones(3), torch.ones(3), action_scale=action_scale, device=self.dev)
        self.mask = torch.tensor(MASK, device=self.dev)
        self.g = torch.Generator().manual_seed(seed)
        self.fixed = scenes  # optional (start [E,2], goal [E,2]) for evaluation
        self.autoreset = autoreset

    def _sample(self, n):
        return ((torch.rand(n, 2, generator=self.g) - 0.5).to(self.dev), (torch.rand(n, 2, generator=self.g) - 0.5).to(self.dev))

    def _base(self, p, g):
        b = torch.zeros_like(p)
        b[:, 0] = self.bias * (g[:, 0] > 0).float()
        a = torch.clamp(g - p + b, -1, 1)
        return torch.cat([a, torch.ones(len(p), 1, device=self.dev)], -1)

    def _obs(self, p, g, terminal=None):
        bn = self.scaler.scale(self._base(p, g))
        if terminal is not None:
            bn = torch.where(terminal[:, None], torch.zeros_like(bn), bn)  # as residual_env_wrapper.py:185-190
        return {"state": torch.cat([p, g], -1), "base_naction": bn}

    def reset(self):
        self.p, self.goal = (self.fixed[0].clone(), self.fixed[1].clone()) if self.fixed is not None else self._sample(self.E)
        self.t = torch.zeros(self.E, dtype=torch.long, device=self.dev)
        return self._obs(self.p, self.goal)

    def step(self, residual):
        base = self._base(self.p, self.goal)
        comb = self.scaler.scale(base) + self.mask * residual.to(self.dev)
        a = self.scaler.unscale(comb)
        a[:, 2] = base[:, 2]
        a = torch.clamp(a, -1, 1)
        self.p = self.p + 0.1 * a[:, :2]
        self.t += 1
        success = (self.p - self.goal).norm(dim=-1) < self.r
        trunc = (self.t >= self.H) & ~success
        done = success | trunc
        obs = self._obs(self.p, self.goal, terminal=done)
        info = {"scaled_action": comb, "success": success, "final_obs": None}
        if self.autoreset and done.any():
            info["final_obs"] = [{k: v[i] for k, v in obs.items()} if done[i] else None for i in range(self.E)]
            idx = torch.nonzero(done).flatten()
            p_new, g_new = self._sample(len(idx))
            self.p[idx], self.goal[idx], self.t[idx] = p_new, g_new, 0
            new = self._obs(self.p, self.goal)
            obs = {k: torch.where(done[:, None], new[k], obs[k]) for k in obs}
        return obs, success.float(), success, trunc, info


def evaluate(scenes, residual_fn, device, horizon=50):
    """Run each fixed scene once (no autoreset); residual_fn(raw_obs) -> residual. Returns success rate."""
    env = ToyResidualVecEnv(len(scenes[0]), device=device, horizon=horizon, scenes=scenes, autoreset=False)
    obs = env.reset()
    finished = torch.zeros(env.E, dtype=torch.bool, device=env.dev)
    succ = torch.zeros(env.E, dtype=torch.bool, device=env.dev)
    for _ in range(horizon):
        obs, _, s, tr, _ = env.step(residual_fn(obs))
        succ |= s & ~finished
        finished |= s | tr
        if finished.all():
            break
    return succ.float().mean().item()
