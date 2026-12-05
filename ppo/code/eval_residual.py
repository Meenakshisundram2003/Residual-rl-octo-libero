"""
Evaluate baseline (frozen Octo, residual = 0) or a trained residual on a fixed list of
init states x seeds. Run BOTH with the same --states/--seeds so the comparison is fair.

    # baseline on held-out states, 10 seeds
    python eval_residual.py --task_id 4 --split split.json --states heldout --seeds 0-9 \
        --baseline --out results/task04_baseline_heldout.csv
    # residual (deterministic = mean action)
    python eval_residual.py --task_id 4 --split split.json --states heldout --seeds 0-9 \
        --ckpt runs/res_task04_a0.1_s0/ckpt_latest.pt --out results/task04_res_s0_heldout.csv

Also the zero-residual sanity check: --baseline --states train  (should match ~baseline rate).
"""
import argparse
import csv
import json
import os

import numpy as np

from residual_env import FakeOcto, OctoConnClient, ResidualVecEnv, SimPool


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--split", default="split.json")
    p.add_argument("--states", default="heldout", choices=["heldout", "train", "all"])
    p.add_argument("--seeds", default="0-9")
    p.add_argument("--baseline", action="store_true", help="residual = 0 (pure Octo)")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--alpha", type=float, default=None, help="override; default = value used in training")
    p.add_argument("--stochastic", action="store_true", help="sample residual instead of using the mean")
    p.add_argument("--n_envs", type=int, default=16)
    p.add_argument("--octo_port", type=int, default=5555)
    p.add_argument("--fake", action="store_true")
    p.add_argument("--remove_distractor", action="store_true",
                   help="DIAGNOSTIC ONLY: move the non-target black bowl off the table after each scene loads")
    p.add_argument("--exec_horizon", type=int, default=4,
                   help="actions executed per Octo query (4 = whole chunk; 1 = re-plan every step). Baseline only.")
    p.add_argument("--state_ids", default=None, help="comma-separated init-state ids; overrides --states")
    p.add_argument("--save_actions", default=None, help="dir: save the executed actions of every episode (.npz) for replay")
    p.add_argument("--video_dir", default=None)
    p.add_argument("--video_n", type=int, default=0, help="save videos for the first N episodes")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    split = json.load(open(args.split))["tasks"][str(args.task_id)]
    states = split["train"] + split["heldout"] if args.states == "all" else split[args.states]
    if args.state_ids:
        states = [int(x) for x in args.state_ids.split(",")]
    jobs = [(s, sd) for sd in parse_seeds(args.seeds) for s in states]
    queue = list(reversed(jobs))
    print(f"{len(jobs)} episodes ({len(states)} states x {len(parse_seeds(args.seeds))} seeds)")

    agent, rms_a, train_args = None, None, {}
    if not args.baseline:
        import torch

        from train_residual_ppo import Agent, RunningMeanStd

        ck = torch.load(args.ckpt)
        train_args = ck["args"]
        da, dc, act = ck["dims"]
        agent = Agent(da, dc, act, train_args["hidden"], train_args["init_log_std"])
        agent.load_state_dict(ck["agent"])
        agent.eval()
        rms_a = RunningMeanStd(da)
        rms_a.load(ck["rms_a"])
    if args.exec_horizon != 4 and not args.baseline:
        raise SystemExit("--exec_horizon != 4 is only for the baseline (the residual was trained with whole chunks)")
    alpha = args.alpha if args.alpha is not None else train_args.get("alpha", 0.0)
    res_dims = train_args.get("res_dims", 6)

    sims = SimPool(args.task_id, args.n_envs, fake=args.fake, remove_distractor=args.remove_distractor)
    if args.remove_distractor:
        print("DIAGNOSTIC: distractor bowl removed from every scene (not the benchmark task)", flush=True)
    octo = FakeOcto() if args.fake else OctoConnClient(args.octo_port, sims.instruction)
    env = ResidualVecEnv(sims, octo, lambda i: queue.pop() if queue else None,
                         alpha=0.0 if args.baseline else alpha, res_dims=res_dims,
                         priv_actor=train_args.get("priv_actor", False), exec_horizon=args.exec_horizon)
    if args.exec_horizon != 4:
        print(f"Octo re-plans every {args.exec_horizon} step(s) instead of every 4", flush=True)

    results, frames, ep_count = [], {}, 0
    rec = {}  # env idx -> episode number being recorded
    if args.video_dir:
        os.makedirs(args.video_dir, exist_ok=True)

    def start_rec(i):
        nonlocal ep_count
        if args.video_dir and ep_count < args.video_n and env.active[i]:
            rec[i] = ep_count
            frames[i] = []
        ep_count += 1

    for i in range(env.n):
        start_rec(i)
    acts = {i: [] for i in range(env.n)}
    if args.save_actions:
        os.makedirs(args.save_actions, exist_ok=True)

    while env.active.any():
        A, _ = env.features()
        if args.baseline:
            u = np.zeros((env.n, res_dims), np.float32)
        else:
            with torch.no_grad():
                d = agent.dist(torch.from_numpy(rms_a.norm(A)))
                u = (d.sample() if args.stochastic else d.mean).numpy()
        for i in rec:
            frames[i].append(env.frame(i))
        if args.save_actions:
            a_exec = env.compose(u)  # exactly what env.step sends to the simulator
            for i in range(env.n):
                if env.active[i]:
                    acts[i].append(a_exec[i].copy())
        _, _, fin = env.step(u)
        for f in fin:
            results.append(f)
            i = f["env"]
            if args.save_actions:
                tag = "success" if f["success"] else "fail"
                np.savez(os.path.join(args.save_actions, f"state{f['state_id']:02d}_seed{f['seed']}_{tag}.npz"),
                         actions=np.array(acts[i], np.float64), state_id=f["state_id"], seed=f["seed"],
                         success=int(f["success"]), task_id=args.task_id, remove_distractor=int(args.remove_distractor))
                acts[i] = []
            if i in rec:
                import imageio

                tag = "success" if f["success"] else "fail"
                path = os.path.join(args.video_dir, f"state{f['state_id']:02d}_seed{f['seed']}_{tag}.mp4")
                imageio.mimsave(path, [x for x in frames[i] if x is not None], fps=20)
                del rec[i], frames[i]
            start_rec(i)

    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["task_id", "state_id", "seed", "success", "length"])
        for f in sorted(results, key=lambda r: (r["seed"], r["state_id"])):
            w.writerow([args.task_id, f["state_id"], f["seed"], int(f["success"]), f["length"]])
    n_s = sum(f["success"] for f in results)
    print(f"{'BASELINE' if args.baseline else 'RESIDUAL'} task {args.task_id} [{args.states}]: "
          f"{n_s}/{len(results)} = {100 * n_s / max(1, len(results)):.1f}%  -> {args.out}")


if __name__ == "__main__":
    main()
