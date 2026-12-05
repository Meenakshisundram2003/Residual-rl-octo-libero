"""
PPO for a residual policy on frozen Octo (LIBERO-Spatial), CleanRL-style, resumable.

Example (one weak task, train split only):
    python train_residual_ppo.py --task_id 4 --split split.json \
        --run_dir runs/res_task04_a0.1_s0 --alpha 0.1 --seed 0 --octo_port 5555

Re-running the same command resumes from run_dir/ckpt_latest.pt. The script exits
cleanly (exit 0) when --time_limit_min is reached, so chained Slurm jobs can continue.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from residual_env import FakeOcto, OctoConnClient, ResidualVecEnv, SimPool


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--split", default="split.json")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--octo_port", type=int, default=5555)
    p.add_argument("--fake", action="store_true", help="fake sim + fake Octo (pipeline test)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_envs", type=int, default=16)
    p.add_argument("--num_steps", type=int, default=128, help="rollout length per env per update")
    p.add_argument("--total_env_steps", type=float, default=3e6)
    p.add_argument("--alpha", type=float, default=0.1, help="residual bound (normalized action units)")
    p.add_argument("--res_dims", type=int, default=6, help="6 = leave gripper to Octo, 7 = all")
    p.add_argument("--priv_actor", action="store_true", help="give object positions to the actor")
    p.add_argument("--obj_noise", type=float, default=0.0, help="with --priv_actor: Gaussian noise (m) on object positions, training only")
    p.add_argument("--obj_dropout", type=float, default=0.0, help="with --priv_actor: prob. of zeroing each object's position, training only")
    p.add_argument("--res_penalty", type=float, default=0.0,
                   help="per-step reward penalty  res_penalty * mean(tanh(u)^2): keeps the residual near zero unless it raises success")
    p.add_argument("--random_scenes", action="store_true",
                   help="train on a freshly randomised LIBERO layout every episode instead of the fixed train-split states")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--update_epochs", type=int, default=5)
    p.add_argument("--num_minibatches", type=int, default=4)
    p.add_argument("--clip_coef", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_coef", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--target_kl", type=float, default=0.02)
    p.add_argument("--init_log_std", type=float, default=-1.0)
    p.add_argument("--critic_warmup_updates", type=int, default=5, help="train only the critic first")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--save_every", type=int, default=5, help="updates between checkpoints")
    p.add_argument("--snapshot_every", type=int, default=25, help="updates between kept snapshots")
    p.add_argument("--time_limit_min", type=float, default=225, help="exit cleanly after this (Slurm 4h)")
    return p.parse_args()


# ------------------------------------------------------------------------------- model
class RunningMeanStd:
    def __init__(self, dim):
        self.mean, self.var, self.count = np.zeros(dim), np.ones(dim), 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d**2 * self.count * bc / tot) / tot
        self.count = tot

    def norm(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)

    def state(self):
        return dict(mean=self.mean, var=self.var, count=self.count)

    def load(self, s):
        self.mean, self.var, self.count = s["mean"], s["var"], s["count"]


def mlp(i, o, h, last_std):
    net = nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, np.sqrt(2))
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight, last_std)
    return net


class Agent(nn.Module):
    def __init__(self, da, dc, act, hidden, init_log_std):
        super().__init__()
        self.actor = mlp(da, act, hidden, 0.01)
        nn.init.zeros_(self.actor[-1].weight)  # residual starts at exactly 0 => pure Octo
        self.critic = mlp(dc, 1, hidden, 1.0)
        self.log_std = nn.Parameter(torch.full((act,), init_log_std))

    def value(self, c):
        return self.critic(c).squeeze(-1)

    def dist(self, a):
        return torch.distributions.Normal(self.actor(a), self.log_std.exp().expand(a.shape[0], -1))


# ------------------------------------------------------------------------------- main
def main():
    args = parse()
    os.makedirs(args.run_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.run_dir, "args.json"), "w"), indent=2)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    split = json.load(open(args.split))
    train_states = split["tasks"][str(args.task_id)]["train"]
    print(f"task {args.task_id}: training on {len(train_states)} init states")

    sims = SimPool(args.task_id, args.n_envs, fake=args.fake)
    octo = FakeOcto() if args.fake else OctoConnClient(args.octo_port, sims.instruction)
    if args.random_scenes:
        print("training on freshly randomised scenes (no fixed init states); all 50 benchmark states stay unseen")
        job_fn = lambda i: (-1, int(rng.integers(1 << 30)))  # noqa: E731
    else:
        job_fn = lambda i: (int(rng.choice(train_states)), int(rng.integers(1 << 30)))  # noqa: E731
    env = ResidualVecEnv(sims, octo, job_fn, alpha=args.alpha, res_dims=args.res_dims, priv_actor=args.priv_actor,
                         obj_noise=args.obj_noise, obj_dropout=args.obj_dropout, seed=args.seed)
    if args.priv_actor:
        print(f"object-centric residual: actor sees {len(env.obj_keys)} object position keys {env.obj_keys} "
              f"(noise {args.obj_noise} m, dropout {args.obj_dropout})", flush=True)

    A0, C0 = env.features()
    da, dc, act = A0.shape[1], C0.shape[1], args.res_dims
    agent = Agent(da, dc, act, args.hidden, args.init_log_std)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    rms_a, rms_c = RunningMeanStd(da), RunningMeanStd(dc)

    update, global_step, episodes = 0, 0, 0
    ckpt_path = os.path.join(args.run_dir, "ckpt_latest.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path)
        agent.load_state_dict(ck["agent"])
        opt.load_state_dict(ck["opt"])
        rms_a.load(ck["rms_a"])
        rms_c.load(ck["rms_c"])
        update, global_step, episodes = ck["update"], ck["global_step"], ck["episodes"]
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed from update {update}, env step {global_step}")

    def save(path):
        torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), rms_a=rms_a.state(), rms_c=rms_c.state(),
                        update=update, global_step=global_step, episodes=episodes, np_rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(), args=vars(args), dims=(da, dc, act)), path + ".tmp")
        os.replace(path + ".tmp", path)

    log_path = os.path.join(args.run_dir, "train_log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["update", "env_steps", "episodes", "succ_rate", "n_eps", "mean_len", "mean_abs_res",
                      "pg_loss", "v_loss", "approx_kl", "std", "sec_per_update"])
    epf = open(os.path.join(args.run_dir, "episodes.csv"), "a", newline="")
    eplog = csv.writer(epf)

    T, N = args.num_steps, args.n_envs
    batch = T * N
    mb = batch // args.num_minibatches
    t_start = time.time()
    next_done = np.zeros(N, bool)

    while global_step < args.total_env_steps:
        if (time.time() - t_start) / 60 > args.time_limit_min:
            save(ckpt_path)
            print("time limit reached; checkpoint saved, exiting for resume")
            break
        t0 = time.time()
        OA = np.zeros((T, N, da), np.float32)
        OC = np.zeros((T, N, dc), np.float32)
        U = np.zeros((T, N, act), np.float32)
        LP = np.zeros((T, N), np.float32)
        R = np.zeros((T, N), np.float32)
        D = np.zeros((T, N), np.float32)
        V = np.zeros((T, N), np.float32)
        finished_all, res_mag = [], []
        raw_a, raw_c = [], []

        for s in range(T):
            A, C = env.features()
            raw_a.append(A)
            raw_c.append(C)
            OA[s], OC[s] = rms_a.norm(A), rms_c.norm(C)
            D[s] = next_done
            with torch.no_grad():
                ta, tc = torch.from_numpy(OA[s]), torch.from_numpy(OC[s])
                d = agent.dist(ta)
                u = d.sample()
                LP[s] = d.log_prob(u).sum(-1).numpy()
                V[s] = agent.value(tc).numpy()
            U[s] = u.numpy()
            full_u = np.zeros((N, env.res_dims), np.float32)
            full_u[:, :act] = U[s]
            res_mag.append(np.abs(args.alpha * np.tanh(full_u)).mean())
            r, next_done, fin = env.step(full_u)
            if args.res_penalty > 0:
                r = r - args.res_penalty * np.mean(np.tanh(full_u) ** 2, axis=1)
            R[s] = r
            finished_all += fin
            global_step += N

        rms_a.update(np.concatenate(raw_a))
        rms_c.update(np.concatenate(raw_c))

        # GAE. Time-limit ends are treated as terminal (t/220 is in the features, so the
        # value function can see the deadline).
        with torch.no_grad():
            _, Cn = env.features()
            next_v = agent.value(torch.from_numpy(rms_c.norm(Cn))).numpy()
        adv = np.zeros_like(R)
        last = 0
        for s in reversed(range(T)):
            nonterm = 1.0 - (next_done.astype(np.float32) if s == T - 1 else D[s + 1])
            nv = next_v if s == T - 1 else V[s + 1]
            delta = R[s] + args.gamma * nv * nonterm - V[s]
            last = delta + args.gamma * args.gae_lambda * nonterm * last
            adv[s] = last
        ret = adv + V

        b_oa, b_oc = torch.from_numpy(OA.reshape(batch, da)), torch.from_numpy(OC.reshape(batch, dc))
        b_u, b_lp = torch.from_numpy(U.reshape(batch, act)), torch.from_numpy(LP.reshape(batch))
        b_adv, b_ret = torch.from_numpy(adv.reshape(batch)), torch.from_numpy(ret.reshape(batch))
        critic_only = update < args.critic_warmup_updates

        pg_l = v_l = kl = 0.0
        for _ in range(args.update_epochs):
            perm = torch.randperm(batch)
            for st in range(0, batch, mb):
                idx = perm[st:st + mb]
                v = agent.value(b_oc[idx])
                v_loss = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                if critic_only:
                    loss = args.vf_coef * v_loss
                    pg_loss = torch.tensor(0.0)
                else:
                    d = agent.dist(b_oa[idx])
                    lp = d.log_prob(b_u[idx]).sum(-1)
                    ratio = (lp - b_lp[idx]).exp()
                    a_ = b_adv[idx]
                    a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                    pg_loss = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                    ent = d.entropy().sum(-1).mean()
                    loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent
                    with torch.no_grad():
                        kl = ((ratio - 1) - (lp - b_lp[idx])).mean().item()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                opt.step()
                pg_l, v_l = pg_loss.item(), v_loss.item()
            if not critic_only and args.target_kl and kl > args.target_kl:
                break

        update += 1
        episodes += len(finished_all)
        for f in finished_all:
            eplog.writerow([update, global_step, f["state_id"], int(f["success"]), f["length"]])
        succ = np.mean([f["success"] for f in finished_all]) if finished_all else float("nan")
        mlen = np.mean([f["length"] for f in finished_all]) if finished_all else float("nan")
        row = [update, global_step, episodes, round(float(succ), 4), len(finished_all), round(float(mlen), 1),
               round(float(np.mean(res_mag)), 5), round(pg_l, 5), round(v_l, 5), round(kl, 5),
               round(float(agent.log_std.exp().mean()), 4), round(time.time() - t0, 1)]
        log.writerow(row)
        logf.flush()
        epf.flush()
        print(("[warmup] " if critic_only else "") +
              f"upd {update} steps {global_step} succ {succ:.3f} ({len(finished_all)} eps) "
              f"|res| {np.mean(res_mag):.4f} kl {kl:.4f} {time.time() - t0:.0f}s")

        if update % args.save_every == 0:
            save(ckpt_path)
        if update % args.snapshot_every == 0:
            save(os.path.join(args.run_dir, f"ckpt_{update:05d}.pt"))

    save(ckpt_path)
    env.close()
    logf.close()
    epf.close()


if __name__ == "__main__":
    main()
