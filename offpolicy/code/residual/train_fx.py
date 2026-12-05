"""[FX VARIANT, task 4] Copy of train.py using vec_env_fx / residual_env_fx with the PRIVILEGED fixture state ON by
default (top-drawer slide + cabinet base xyz, +4 => state 113 + task one-hot 10 = 123). The state size is taken from
the workers, and the setting is saved in run_args.json and in every checkpoint ("obs_config"); resume refuses a
mismatch. Octo and the task-9/7 runs do not have this state. [OURS]

Train one ResFiT residual policy for one LIBERO-Spatial task (resfit env).

Port of train_residual_td3.py:main (l.205-1186) via learner_loop.Learner: env warm-up -> critic warm-up -> main loop,
on LiberoVecEnv (8 workers, train scenes of split.json) sharing one octo_batch_server.py. Held-out eval (deterministic
residual, eval_env workers) every --eval_every env steps, as train_residual_td3.py:998-1016 (eval_first). [OURS]: CSV
logging instead of W&B, checkpoint + auto-resume (the repo script has none), time budget / SIGUSR1 for the 4 h limit.

usage: python train.py --task_id 9 --octo_port P --run_dir DIR [--split split.json] [--allow_generated_split]
                       [--num_envs 8] [--num_eval_envs 5] [overrides like algo.n_step=5 agent.actor_lr=5e-6 ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import signal
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from learner_loop import Learner, make_config  # noqa: E402
from resfit.rl_finetuning.utils.checkpoint import save_checkpoint  # noqa: E402
from resfit.rl_finetuning.utils.normalization import StateStandardizer  # noqa: E402
from split import get_task_split  # noqa: E402
from vec_env_fx import LiberoVecEnv, seed_octo_server  # noqa: E402  [FX]

ARM_MASK = [1, 1, 1, 1, 1, 1, 0]  # [OURS] residual on arm dims 0-5 only
STATE_DIM_NO_FX = 109 + 10  # [FX] reference only; the actual size comes from the workers (env.obs_dims)


class CSVLog:
    def __init__(self, path):
        self.path, self.fields = path, None
        if os.path.exists(path):
            with open(path) as f:
                self.fields = next(csv.reader(f), None)

    def write(self, row: dict):
        row = {k: (float(v) if torch.is_tensor(v) else v) for k, v in row.items()}
        if self.fields is None:
            self.fields = list(row)
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self.fields)
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in self.fields])


def rng_state(env):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "env_sampler": env.rng.bit_generator.state}


def save(run_dir, lr: Learner, env, counters, cfg, split_info, obs_config):
    ck = os.path.join(run_dir, "ckpt")
    os.makedirs(ck, exist_ok=True)
    tmp = os.path.join(ck, "latest.pt.tmp")
    st = lr.standardizer
    save_checkpoint(lr.agent, tmp, lr.global_step, config=cfg,  # utils/checkpoint.py:71-131 (repo)
                    actor_updates=lr.actor_updates, num_updates=lr.num_updates, counters=counters, split=split_info,
                    standardizer={"mean": st._mean.cpu(), "std": st._std.cpu(), "min_std": st.min_std},
                    rng=rng_state(env), obs_config=obs_config)
    rb_tmp, rb_dir = os.path.join(ck, "rb.tmp"), os.path.join(ck, "rb")
    shutil.rmtree(rb_tmp, ignore_errors=True)
    lr.rb.dumps(rb_tmp)  # what optimized_replay_buffer_dumps wraps (hugging_face.py:112)
    shutil.rmtree(rb_dir, ignore_errors=True)
    os.replace(rb_tmp, rb_dir)
    os.replace(tmp, os.path.join(ck, "latest.pt"))  # checkpoint is valid only once both are in place
    print(f"[ckpt] saved step {lr.global_step} -> {ck}", flush=True)


def load(run_dir, lr: Learner, env):
    ck = os.path.join(run_dir, "ckpt")
    # map to CPU: the saved RNG states must stay CPU ByteTensors for torch.set_rng_state; load_state_dict copies the
    # weights into the (GPU) parameters and Optimizer.load_state_dict casts its state to the parameters' device.
    d = torch.load(os.path.join(ck, "latest.pt"), map_location="cpu", weights_only=False)
    lr.agent.load_state_dict(d["agent_state_dict"])
    lr.agent.actor_opt.load_state_dict(d["optimizer_state_dict"]["actor_opt"])
    lr.agent.critic_opt.load_state_dict(d["optimizer_state_dict"]["critic_opt"])
    s = d["standardizer"]
    lr.standardizer = StateStandardizer(s["mean"], s["std"], min_std=s["min_std"], device=lr.device)
    lr.global_step, lr.actor_updates, lr.num_updates = d["global_step"], d["actor_updates"], d["num_updates"]
    lr.rb.sampler._empty()  # as train_residual_td3.py:456 before loads
    lr.rb.loads(os.path.join(ck, "rb"))
    lr.nstep.reset()  # episodes restart after resume: start fresh n-step windows (nothing wrong is stored)
    r = d["rng"]
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["torch"])
    if r["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(r["cuda"])
    env.rng.bit_generator.state = r["env_sampler"]
    print(f"[ckpt] resumed step {lr.global_step}, buffer {len(lr.rb)}", flush=True)
    return d["counters"], d.get("split"), d.get("obs_config")


def run_eval(eval_env, lr, scenes, step, log, octo_port, seed):
    t0 = time.time()
    seed_octo_server(octo_port, 10_000 + seed)  # NOTE: shared RNG -> also perturbs the concurrent training samples
    eps = eval_env.evaluate(scenes, lr.act_eval)
    rate = float(np.mean([e["success"] for e in eps]))
    log.write({"global_step": step, "heldout_success": rate, "n": len(eps), "successes": sum(e["success"] for e in eps),
               "per_scene": json.dumps({e["trial"]: int(e["success"]) for e in sorted(eps, key=lambda e: e["trial"])}),
               "eval_s": time.time() - t0})
    print(f"[eval] step {step}: held-out {rate:.3f} ({sum(e['success'] for e in eps)}/{len(eps)}) "
          f"in {time.time() - t0:.0f}s", flush=True)
    return rate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--octo_port", type=int, required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--split", default=os.path.join(HERE, "split.json"))
    p.add_argument("--allow_generated_split", action="store_true")
    p.add_argument("--num_envs", type=int, default=8)
    p.add_argument("--num_eval_envs", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=None, help="default: eval_interval_every_steps (10k)")
    p.add_argument("--ckpt_every", type=int, default=25_000)
    p.add_argument("--log_every", type=int, default=1_000)
    p.add_argument("--time_budget_min", type=float, default=215)
    p.add_argument("--no_fixture_state", action="store_true", help="[FX] turn the privileged fixture state off")
    p.add_argument("overrides", nargs="*", help="repo config dotlist, e.g. algo.n_step=5")
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = make_config(["algo.offline_fraction=0.0", f"agent.device={dev}", *a.overrides])
    cfg.seed = a.seed
    eval_every = a.eval_every or cfg.eval_interval_every_steps
    train_idx, heldout_idx, split = get_task_split(a.task_id, a.split, allow_generated=a.allow_generated_split)
    split_info = {"path": split["path"], "generated": split["generated"], "train": train_idx, "heldout": heldout_idx}
    os.makedirs(a.run_dir, exist_ok=True)
    fixture = not a.no_fixture_state
    json.dump({"args": vars(a), "split": split_info, "fixture_state": fixture},
              open(os.path.join(a.run_dir, "run_args.json"), "w"), indent=1)

    random.seed(a.seed)  # train_residual_td3.py:293-306
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cuda.matmul.allow_tf32 = True  # l.211-213
        torch.backends.cudnn.allow_tf32 = True

    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    t_start = time.time()
    logs = os.path.join(a.run_dir, "worker_logs")
    env = LiberoVecEnv(a.task_id, a.num_envs, a.octo_port, train_idx, seed=a.seed,
                       action_scale=cfg.agent.actor.action_scale, log_dir=logs, name="train", fixture_state=fixture)
    eval_env = LiberoVecEnv(a.task_id, a.num_eval_envs, a.octo_port, heldout_idx, seed=a.seed + 1, autoreset=False,
                            action_scale=cfg.agent.actor.action_scale, log_dir=logs, name="eval", fixture_state=fixture)
    state_dim = env.obs_dims["state"] + env.obs_dims["task_onehot"]  # [FX] from the workers, not hard-coded
    assert state_dim == (123 if fixture else 119), state_dim
    assert eval_env.obs_dims == env.obs_dims, (eval_env.obs_dims, env.obs_dims)
    obs_config = {"fixture_state": fixture, "state_dim": state_dim, "obs_dims": env.obs_dims}
    print(f"[fx] obs_config {obs_config}", flush=True)
    lr = Learner(cfg, state_dim=state_dim, action_dim=7, num_envs=a.num_envs, residual_mask=ARM_MASK, device=dev)
    train_log = CSVLog(os.path.join(a.run_dir, "train_log.csv"))
    eval_log = CSVLog(os.path.join(a.run_dir, "eval_log.csv"))

    resumed = os.path.exists(os.path.join(a.run_dir, "ckpt", "latest.pt"))
    if resumed:
        counters, saved_split, saved_obs = load(a.run_dir, lr, env)
        if saved_obs != obs_config:
            raise RuntimeError(f"obs_config mismatch: checkpoint {saved_obs} vs now {obs_config}; use a new --run_dir")
        if saved_split is not None and (saved_split["train"] != train_idx or saved_split["heldout"] != heldout_idx):
            raise RuntimeError(f"split mismatch: the checkpoint in {a.run_dir} was trained with a different "
                               f"train/held-out split ({saved_split['path']}); use a new --run_dir")
        obs = env.reset()
    else:
        counters = {"episodes": 0, "successes": 0}
        obs = env.reset()
        obs, w = lr.warmup(env, obs)
        counters.update(w)
        lr.critic_warmup()
        if cfg.eval_first:
            run_eval(eval_env, lr, heldout_idx, 0, eval_log, a.octo_port, a.seed)
        save(a.run_dir, lr, env, counters, cfg, split_info, obs_config)

    recent, t_iter, steps0, metrics = [], time.time(), lr.global_step, {}
    while lr.global_step < cfg.algo.total_timesteps:
        prev = lr.global_step
        obs, reward, done, info, stddev = lr.collect_step(env, obs)
        for ep in info["episode"]:
            if ep is not None:
                counters["episodes"] += 1
                counters["successes"] += int(ep["success"])
                recent.append(int(ep["success"]))
        metrics = lr.update(stddev) or metrics
        g = lr.global_step
        if g // a.log_every != prev // a.log_every:
            sps = (g - steps0) / max(time.time() - t_iter, 1e-6)
            row = {"global_step": g, "episodes": counters["episodes"],
                   "train_success_last50": float(np.mean(recent[-50:])) if recent else "",
                   "sps": sps, "stddev": stddev, "num_updates": lr.num_updates, "actor_updates": lr.actor_updates,
                   "buffer": len(lr.rb), "elapsed_min": (time.time() - t_start) / 60}
            row.update({k: v for k, v in metrics.items() if not k.startswith("_")})
            if "_actions" in metrics:  # train_residual_td3.py:1118-1125
                row["train/residual_l1_magnitude"] = metrics["_actions"].abs().mean().item()
                row["train/residual_l2_magnitude"] = metrics["_actions"].pow(2).mean().item()
            train_log.write(row)
            print(f"[{g}] sps {sps:.1f} eps {counters['episodes']} succ50 {row['train_success_last50']} "
                  f"critic_loss {metrics.get('train/critic_loss', float('nan')):.4f} "
                  f"actor_loss {metrics.get('train/actor_loss_base', float('nan')):.4f}", flush=True)
        if g // eval_every != prev // eval_every:
            run_eval(eval_env, lr, heldout_idx, g, eval_log, a.octo_port, a.seed)
        if g // a.ckpt_every != prev // a.ckpt_every:
            save(a.run_dir, lr, env, counters, cfg, split_info, obs_config)
        if stop["flag"] or (time.time() - t_start) / 60 > a.time_budget_min:
            print(f"[train] stopping at step {g} (signal={stop['flag']}), saving for resume", flush=True)
            save(a.run_dir, lr, env, counters, cfg, split_info, obs_config)
            break
    else:
        save(a.run_dir, lr, env, counters, cfg, split_info, obs_config)
        shutil.copy(os.path.join(a.run_dir, "ckpt", "latest.pt"), os.path.join(a.run_dir, "final.pt"))
        open(os.path.join(a.run_dir, "DONE"), "w").write(f"{lr.global_step}\n")
        print(f"[train] DONE at step {lr.global_step}", flush=True)
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
