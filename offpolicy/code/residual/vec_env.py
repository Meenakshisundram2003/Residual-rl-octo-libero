"""LiberoVecEnv (resfit env): N parallel LIBERO workers (residual_env.py --serve, libero env) behind the vector-env
interface learner_loop.py expects. Replaces gymnasium AsyncVectorEnv + VectorizedEnvWrapper (dexmg.py:562-689) and the
obs augmentation of BasePolicyVecEnvWrapper (residual_env_wrapper.py:170-178; standardization happens in Learner.prep).
SAME_STEP autoreset (dexmg.py:667-673): a finished env is reset inside the same step to a new init state drawn uniformly
(seeded) from `init_states` [OURS]; its terminal obs goes to info["final_obs"][i].  ** UNTESTED (Phase 3) **
"""
from __future__ import annotations

import os
import queue
import subprocess
import threading
import time
from multiprocessing.connection import Client, Listener

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ACTIVATE_LIBERO = "source /scratch/mganapa3/setup_log/env.sh && conda activate /scratch/mganapa3/envs/libero"


def seed_octo_server(port, seed, authkey=None):
    """Re-seed the shared JAX RNG of octo_batch_server.py (its "seed" command)."""
    c = Client(("localhost", port), authkey=(authkey or os.environ.get("OCTO_LIBERO_AUTHKEY", "octo-libero")).encode())
    c.send({"cmd": "seed", "seed": int(seed)})
    c.recv()
    c.send({"cmd": "close"})
    c.recv()
    c.close()


class LiberoVecEnv:
    def __init__(self, task_id, num_envs, octo_port, init_states, seed=0, action_scale=0.1, max_steps=220,
                 num_settle_steps=10, autoreset=True, log_dir=None, device="cpu", name="train", startup_timeout=900):
        self.task_id, self.num_envs, self.autoreset = task_id, num_envs, autoreset
        self.init_states = list(init_states)
        self.rng = np.random.default_rng([seed, task_id, 12345])
        self.device = torch.device(device)
        os.environ.setdefault("RESFIT_AUTHKEY", f"resfit-{os.getpid()}-{np.random.randint(1 << 30)}")
        self.listener = Listener(("localhost", 0), backlog=128, authkey=os.environ["RESFIT_AUTHKEY"].encode())  # backlog fix (default 1 drops simultaneous connects)
        port = self.listener.address[1]
        log_dir = log_dir or os.path.join(HERE, "logs")
        os.makedirs(log_dir, exist_ok=True)
        self.procs, self.conns = [], [None] * num_envs
        # The learner runs inside the activated resfit env; a child `conda activate libero` that inherits CONDA_* vars
        # does not switch `python` (found in session 2: workers ran the system python). Start workers without them;
        # activation is still needed because it sets MUJOCO_GL / LIBERO_CONFIG_PATH (libero conda-meta/state).
        child_env = {k: v for k, v in os.environ.items() if not (k.startswith("CONDA") or k.startswith("_CE_"))}
        self.logs = [os.path.join(log_dir, f"{name}_worker{i}.log") for i in range(num_envs)]
        for i in range(num_envs):
            cmd = (f"{ACTIVATE_LIBERO} && exec python {HERE}/residual_env.py --serve --task_id {task_id} "
                   f"--octo_port {octo_port} --learner_port {port} --worker_id {i} --seed {seed * 1000 + i} "
                   f"--action_scale {action_scale} --max_steps {max_steps} --num_settle_steps {num_settle_steps}")
            log = open(self.logs[i], "a")
            self.procs.append(subprocess.Popen(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, env=child_env))
        self._accept_all(startup_timeout)

    def _accept_all(self, timeout):
        """Accept every worker's connection, failing fast (with the log tail) if a worker dies before connecting."""
        q = queue.Queue()

        def _acc():
            for _ in range(self.num_envs):
                try:
                    q.put(self.listener.accept())
                except OSError as e:
                    q.put(e)
                    return

        threading.Thread(target=_acc, daemon=True).start()
        got, deadline = 0, time.time() + timeout
        while got < self.num_envs:
            try:
                c = q.get(timeout=2)
            except queue.Empty:
                dead = [i for i, p in enumerate(self.procs) if p.poll() is not None]
                if dead or time.time() > deadline:
                    self._kill_workers()
                    tail = open(self.logs[dead[0]]).read()[-1500:] if dead else ""
                    raise RuntimeError(f"LIBERO worker(s) {dead or 'all'} did not connect "
                                       f"({'exited' if dead else 'timeout'}); log {self.logs[dead[0] if dead else 0]}:\n{tail}")
                continue
            if isinstance(c, Exception):
                raise c
            hello = c.recv()
            self.conns[hello["hello"]] = c
            self.server_info, self.language = hello["server_info"], hello["language"]
            got += 1
        assert all(c is not None for c in self.conns)

    def _kill_workers(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()

    # ------------------------------------------------------------------ helpers
    def _next_init(self):
        return int(self.rng.choice(self.init_states))

    def _stack(self, obs_list):
        """worker obs dicts -> learner raw obs: state (109), extra = task one-hot (10), base_naction (7)."""
        t = lambda k: torch.as_tensor(np.stack([o[k] for o in obs_list]), dtype=torch.float32, device=self.device)
        return {"state": t("state"), "extra": t("task_onehot"), "base_naction": t("base_naction")}

    @staticmethod
    def _single(o):
        return {"state": torch.as_tensor(o["state"]), "extra": torch.as_tensor(o["task_onehot"]),
                "base_naction": torch.as_tensor(o["base_naction"])}

    # ------------------------------------------------------------------ vector-env API (training)
    def reset(self, init_idx=None):
        for i, c in enumerate(self.conns):
            c.send({"cmd": "reset", "init_idx": self._next_init() if init_idx is None else int(init_idx[i])})
        return self._stack([c.recv()["obs"] for c in self.conns])

    def step(self, residual):
        res = residual.detach().cpu().numpy().astype(np.float32)
        for i, c in enumerate(self.conns):
            c.send({"cmd": "step", "residual": res[i].tolist(),
                    "next_init_idx": self._next_init() if self.autoreset else None})
        outs = [c.recv() for c in self.conns]
        obs = self._stack([o["obs"] for o in outs])
        reward = torch.tensor([o["reward"] for o in outs], dtype=torch.float32, device=self.device)
        term = torch.tensor([o["terminated"] for o in outs], dtype=torch.bool, device=self.device)
        trunc = torch.tensor([o["truncated"] for o in outs], dtype=torch.bool, device=self.device)
        final = [self._single(o["final_obs"]) if "final_obs" in o else None for o in outs]
        info = {"scaled_action": torch.as_tensor(np.stack([o["info"]["scaled_action"] for o in outs]), device=self.device),
                "final_obs": final if any(f is not None for f in final) else None,
                "episode": [dict(success=o["info"]["success"], steps=o["info"]["steps"], init_idx=o["info"]["init_idx"])
                            if (o["terminated"] or o["truncated"]) else None for o in outs]}
        return obs, reward, term, trunc, info

    # ------------------------------------------------------------------ evaluation (no autoreset)
    def evaluate(self, scenes, residual_fn):
        """Run each scene in `scenes` once; residual_fn(raw_obs_batch) -> residual [n, 7]. Returns episode dicts
        {trial (= init-state index), success, steps}, the baseline results.json episode format."""
        queue, active, obs, episodes = list(scenes), {}, {}, []
        for i, c in enumerate(self.conns):
            if queue:
                active[i] = queue.pop(0)
                c.send({"cmd": "reset", "init_idx": active[i]})
        for i in active:
            obs[i] = self.conns[i].recv()["obs"]
        while active:
            idx = sorted(active)
            res = residual_fn(self._stack([obs[i] for i in idx])).detach().cpu().numpy().astype(np.float32)
            for j, i in enumerate(idx):
                self.conns[i].send({"cmd": "step", "residual": res[j].tolist(), "next_init_idx": None})
            for i in idx:
                o = self.conns[i].recv()
                obs[i] = o["obs"]
                if o["terminated"] or o["truncated"]:
                    episodes.append(dict(trial=active[i], success=bool(o["info"]["success"]), steps=o["info"]["steps"]))
                    if queue:
                        active[i] = queue.pop(0)
                        self.conns[i].send({"cmd": "reset", "init_idx": active[i]})
                        obs[i] = self.conns[i].recv()["obs"]
                    else:
                        del active[i]
        return episodes

    def close(self):
        for c in self.conns:
            try:
                c.send({"cmd": "close"})
                c.recv()
            except (OSError, EOFError):
                pass
        for p in self.procs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
        self.listener.close()
