"""[FX VARIANT, task 4] Copy of eval_residual.py using vec_env_fx / residual_env_fx. With --ckpt the fixture setting and
state size come from the checkpoint's "obs_config"; with --zero_residual the PRIVILEGED fixture state is ON by default
(--no_fixture_state to turn it off). [OURS]

Evaluate a trained residual (or the zero residual) on one task's held-out scenes (resfit env).

Deterministic residual: Learner.act_eval = agent.act(eval_mode=True) -> distribution mean, stddev 0 (evaluate_dexmg.py:176).
Octo stays stochastic, as in the baseline. For each seed: re-seed the shared Octo server RNG and the workers, run every
held-out scene once, write <out_dir>/seed<k>/results.json in the baseline format (results_io.py; trial = init-state index)
plus a "residual" block, and <out_dir>/summary.json.
--zero_residual: same pipeline with a_res = 0 (the T2 path) -> paired baseline on exactly the same scenes and seeds.

usage: python eval_residual.py --task_id 9 --octo_port P --out_dir DIR (--ckpt RUN/final.pt | --zero_residual)
                               [--split split.json] [--allow_generated_split] [--seeds 0,1,2] [--scenes heldout|train|all]
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from learner_loop import Learner  # noqa: E402
from resfit.rl_finetuning.utils.normalization import StateStandardizer  # noqa: E402
from results_io import make_results  # noqa: E402
from split import get_task_split  # noqa: E402
from train_fx import ARM_MASK  # noqa: E402  [FX]
from vec_env_fx import LiberoVecEnv, seed_octo_server  # noqa: E402  [FX]


def load_learner(ckpt_path, num_envs, device):
    d = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = OmegaConf.create(d["config"])
    cfg.agent.device = str(device)
    cfg.algo.buffer_size = 1  # no training here
    cfg.algo.prefetch_batches = 0
    oc = d["obs_config"]  # [FX] saved by train_fx.py
    lr = Learner(cfg, state_dim=oc["state_dim"], action_dim=7, num_envs=num_envs, residual_mask=ARM_MASK, device=device)
    lr.agent.load_state_dict(d["agent_state_dict"])
    s = d["standardizer"]
    lr.standardizer = StateStandardizer(s["mean"], s["std"], min_std=s["min_std"], device=device)
    return lr, cfg, d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--octo_port", type=int, required=True)
    p.add_argument("--out_dir", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt")
    g.add_argument("--zero_residual", action="store_true")
    p.add_argument("--split", default=os.path.join(HERE, "split.json"))
    p.add_argument("--allow_generated_split", action="store_true")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--scenes", choices=["heldout", "train", "all"], default="heldout")
    p.add_argument("--num_envs", type=int, default=5)
    p.add_argument("--action_scale", type=float, default=0.1, help="only used with --zero_residual (else from ckpt)")
    p.add_argument("--no_fixture_state", action="store_true", help="[FX] --zero_residual only: fixture state off")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_idx, heldout_idx, split = get_task_split(a.task_id, a.split, allow_generated=a.allow_generated_split)
    scenes = {"heldout": heldout_idx, "train": train_idx, "all": list(range(50))}[a.scenes]

    if a.zero_residual:
        lr, action_scale, meta = None, a.action_scale, {"mode": "zero_residual"}
        fixture = not a.no_fixture_state
        fn = lambda o: torch.zeros(len(o["state"]), 7)
    else:
        lr, cfg, d = load_learner(a.ckpt, a.num_envs, dev)
        action_scale = cfg.agent.actor.action_scale
        meta = {"mode": "residual", "ckpt": os.path.abspath(a.ckpt), "global_step": d["global_step"]}
        fixture = bool(d["obs_config"]["fixture_state"])
        fn = lr.act_eval
    meta.update(deterministic_residual=True, action_scale=action_scale, scenes=a.scenes, split=split["path"],
                split_generated=split["generated"], residual_dims=ARM_MASK, fixture_state=fixture,
                privileged_state_note="FX variant: state includes top-drawer slide + cabinet base xyz" if fixture else None)

    summary = {"task_id": a.task_id, "scenes": scenes, "seeds": {}, **meta}
    for seed in [int(s) for s in a.seeds.split(",")]:
        seed_octo_server(a.octo_port, seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env = LiberoVecEnv(a.task_id, a.num_envs, a.octo_port, scenes, seed=seed, autoreset=False,
                           action_scale=action_scale, log_dir=os.path.join(a.out_dir, "worker_logs"), name=f"eval_s{seed}",
                           fixture_state=fixture)
        if lr is not None:
            assert env.obs_dims["state"] + env.obs_dims["task_onehot"] == lr.agent.actor.policy[0].in_features - 7
        t0, started = time.time(), datetime.datetime.now().isoformat()
        eps = env.evaluate(scenes, fn)
        res = make_results(task_suite="libero_spatial", seed=seed, server_info=env.server_info, task_id=a.task_id,
                           language=env.language, episodes=eps, max_steps=220, num_settle_steps=10, started=started,
                           wall_time_s=time.time() - t0, extra={"residual": meta})
        env.close()
        os.makedirs(os.path.join(a.out_dir, f"seed{seed}"), exist_ok=True)
        json.dump(res, open(os.path.join(a.out_dir, f"seed{seed}", "results.json"), "w"), indent=1)
        summary["seeds"][seed] = {"successes": res["overall_successes"], "trials": res["overall_trials"],
                                  "success_rate": res["overall_success_rate"]}
        print(f"[eval] seed {seed}: {res['overall_successes']}/{res['overall_trials']} = "
              f"{100 * res['overall_success_rate']:.1f}%", flush=True)
    rates = [v["success_rate"] for v in summary["seeds"].values()]
    summary.update(mean_success_rate=float(np.mean(rates)), std_over_seeds=float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0)
    json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1)
    print(f"[eval] mean {100 * summary['mean_success_rate']:.1f}% over seeds {list(summary['seeds'])} -> {a.out_dir}")


if __name__ == "__main__":
    main()
