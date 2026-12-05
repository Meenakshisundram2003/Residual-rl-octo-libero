"""[OURS, test tool] Verify that train.py's load() restores everything from a checkpoint (resfit env, GPU).
Builds a fresh Learner with DELIBERATELY different RNG states, calls the real train.load() (or train_fx.load()) on the
run dir's ckpt/latest.pt, and compares with what the checkpoint holds: step counters, replay-buffer size, every RNG state
(python, numpy, torch CPU, CUDA, env init-state sampler), standardizer, agent weights, optimizer state, and that the
per-env n-step windows start empty.
  python smoke/verify_resume.py RUN_DIR [--fx]
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--fx", action="store_true")
    p.add_argument("--num_envs", type=int, default=8)
    a = p.parse_args()
    if a.fx:
        import train_fx as tr
    else:
        import train as tr
    from learner_loop import Learner

    ck = os.path.join(a.run_dir, "ckpt", "latest.pt")
    d = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(d["config"])
    state_dim = d["obs_config"]["state_dim"] if a.fx else 119

    class Env:  # load() only touches env.rng
        rng = np.random.default_rng(987654321)

    env = Env()
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    lr = Learner(cfg, state_dim=state_dim, action_dim=7, num_envs=a.num_envs, residual_mask=tr.ARM_MASK,
                 device="cuda")
    before = {k: v.detach().clone() for k, v in lr.agent.state_dict().items()}
    out = tr.load(a.run_dir, lr, env)
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

    r = d["rng"]
    check("global_step", lr.global_step == d["global_step"], f"{lr.global_step}")
    check("actor_updates / num_updates", (lr.actor_updates, lr.num_updates) == (d["actor_updates"], d["num_updates"]),
          f"{lr.actor_updates} / {lr.num_updates}")
    learning_starts, n = cfg.algo.learning_starts, cfg.algo.n_step
    expected_rb = learning_starts - (n - 1) * a.num_envs + d["global_step"]
    check("replay buffer size", len(lr.rb) == expected_rb,
          f"{len(lr.rb)} (expected warm-up {learning_starts} - (n-1)*envs + steps = {expected_rb})")
    check("python RNG", random.getstate() == r["python"])
    check("numpy RNG", all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
                           for x, y in zip(np.random.get_state(), r["numpy"])))
    check("torch CPU RNG", torch.equal(torch.get_rng_state(), r["torch"]))
    check("CUDA RNG", r["cuda"] is not None and all(torch.equal(x, y) for x, y in zip(torch.cuda.get_rng_state_all(), r["cuda"])))
    check("env init-state sampler RNG", env.rng.bit_generator.state == r["env_sampler"])
    s = d["standardizer"]
    check("standardizer mean/std", torch.equal(lr.standardizer._mean.cpu(), s["mean"]) and
          torch.equal(lr.standardizer._std.cpu(), s["std"]), f"(dim {tuple(s['mean'].shape)})")
    sd = lr.agent.state_dict()
    same_ckpt = all(torch.equal(sd[k].cpu(), d["agent_state_dict"][k]) for k in sd)
    changed = any(not torch.equal(sd[k], before[k]) for k in sd)
    check("agent weights = checkpoint (and differ from the fresh init)", same_ckpt and changed)
    st = lr.agent.critic_opt.state_dict()["state"]
    steps = {int(v["step"]) for v in st.values()} if st else set()
    check("critic optimizer state restored", bool(st), f"(Adam step counts {sorted(steps)[:3]})")
    windows = [t[0]._buffer for t in lr.nstep.transforms]
    check("n-step windows restart empty", all(w is None for w in windows), f"({len(windows)} envs)")
    if a.fx:
        check("obs_config saved", out[2] == d["obs_config"] and d["obs_config"]["state_dim"] == 123, f"{d['obs_config']}")
    print("ALL RESUME CHECKS PASSED" if all(results) else "SOME RESUME CHECKS FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
