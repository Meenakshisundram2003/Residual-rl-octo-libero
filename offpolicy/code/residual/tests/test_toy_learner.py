"""[OURS] The ported learner (learner_loop.Learner = repo QAgent/TD3 update + repo n-step buffer, multi-env) improves a
biased base policy on the toy env (tests/toy_env.py), through exactly the warmup -> critic_warmup -> collect_step/update
code that train.py uses for LIBERO.

Hyper-parameters: the repo's residual config (n_step 3, gamma 0.99, UTD 4 with 1 actor update per 4 critic updates,
10 Q-heads with min-of-2 targets, tau 0.005, critic_lr 1e-4, action_scale 0.1, exploration std 0.05, warm-up noise 0.2,
zero-init last actor layer) EXCEPT, to fit a minutes-long test: learning_starts 2000, critic_warmup_steps 1000,
actor_lr 1e-4 (repo 1e-6), hidden_dim 256 (repo 1024), buffer 100k.
Pass criterion (fixed before running): deterministic success on 256 fixed scenes >= base + 0.25 (base ~0.5).
Run 1 (toy v1, base 0.762) improved to 0.980 but could not meet base + 0.25 -> toy recalibrated (toy_env.py);
toy v2 base measured 0.676 (not ~0.5), so the criterion requires >= 0.926.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from learner_loop import Learner, make_config  # noqa: E402
from toy_env import MASK, ToyResidualVecEnv, evaluate  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NUM_ENVS, TOTAL_STEPS, EVAL_EVERY = 16, int(os.environ.get("TOY_STEPS", 8000)), 2000


def test_toy_learner_improves(capsys=None):
    torch.manual_seed(0)
    cfg = make_config(["algo.offline_fraction=0.0", f"agent.device={DEV}", "algo.prefetch_batches=0",
                       "algo.learning_starts=2000", "algo.critic_warmup_steps=1000", "agent.actor_lr=1e-4",
                       "agent.critic.hidden_dim=256", "agent.actor.hidden_dim=256", "algo.buffer_size=100000"])
    env = ToyResidualVecEnv(NUM_ENVS, seed=1, device=DEV)
    g = torch.Generator().manual_seed(123)
    scenes = ((torch.rand(256, 2, generator=g) - 0.5).to(DEV), (torch.rand(256, 2, generator=g) - 0.5).to(DEV))

    base = evaluate(scenes, lambda o: torch.zeros(len(o["state"]), 3, device=DEV), DEV)
    lr = Learner(cfg, state_dim=4, action_dim=3, num_envs=NUM_ENVS, residual_mask=MASK, device=DEV)
    obs = env.reset()
    obs, w = lr.warmup(env, obs)
    init = evaluate(scenes, lr.act_eval, DEV)
    assert abs(init - base) < 1e-9, "zero-init residual must reproduce the base policy exactly"
    lr.critic_warmup()
    curve = [(lr.global_step, init)]
    while lr.global_step < TOTAL_STEPS:
        obs, _, _, _, stddev = lr.collect_step(env, obs)
        m = lr.update(stddev)
        if lr.global_step % EVAL_EVERY == 0:
            curve.append((lr.global_step, evaluate(scenes, lr.act_eval, DEV)))
            print(f"[toy] step {lr.global_step}: success {curve[-1][1]:.3f} critic_loss {m['train/critic_loss']:.4f} "
                  f"updates {lr.num_updates} actor_updates {lr.actor_updates}", flush=True)
    final = evaluate(scenes, lr.act_eval, DEV)
    print(f"[toy] base {base:.3f} | warm-up success {w['warmup_success']:.3f} | curve {curve} | final {final:.3f}")
    assert lr.actor_updates * 4 == lr.num_updates - cfg.algo.critic_warmup_steps  # 1 actor per 4 critic updates
    assert final >= base + 0.25, (base, final, curve)


if __name__ == "__main__":
    test_toy_learner_improves()
