"""
Residual-RL environment around a FROZEN Octo policy on LIBERO-Spatial.

    a = a_base (frozen Octo, chunk of 4) + alpha * tanh(u)   (u = residual policy output)

Evaluation rules kept from the baseline harness:
    10 no-op settle steps after set_init_state, then at most 220 steps,
    whole Octo chunk executed (one Octo query every 4 env steps),
    reward = 1 on success (LIBERO's `done`), else 0.

Runs in the *libero* conda env. Octo stays in its own env behind octo_server_batched.py
(same protocol as octo_libero/eval/policy_server.py; image/gripper handling copied from
octo_libero/eval/libero_client.py).
"""
import multiprocessing as mp
import os

import numpy as np

MAX_STEPS = 220
NUM_SETTLE = 10
CHUNK = 4
ACT_DIM = 7
SETTLE_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
ROBOT_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
IMAGE_KEY = "agentview_image"


# --------------------------------------------------------------------------------------
# 1. Octo client
# --------------------------------------------------------------------------------------
class OctoConnClient:
    """Client for octo_server_batched.py (or the original eval/policy_server.py, unbatched).
    Same protocol and preprocessing as octo_libero/eval/libero_client.py:
      image = obs["agentview_image"] rotated 180 deg (raw render -> training orientation), 256x256 uint8
      reply "env" = (4, 7) actions, gripper already mapped to LIBERO (-1 open, +1 close)."""

    def __init__(self, port, instruction, authkey=None, connect_timeout=900):
        import time
        from multiprocessing.connection import Client

        authkey = authkey or os.environ.get("OCTO_LIBERO_AUTHKEY", "octo-libero")
        deadline = time.time() + connect_timeout
        while True:
            try:
                self.conn = Client(("localhost", int(port)), authkey=authkey.encode())
                break
            except ConnectionRefusedError:
                if time.time() > deadline:
                    raise
                time.sleep(5)
        self.instruction = instruction
        self.conn.send({"cmd": "info"})
        self.info = self.conn.recv()
        assert self.info["action_horizon"] == CHUNK, self.info
        assert self.info["window_size"] == 1, "residual env assumes window_size=1 (no history), as in the baseline"
        self.batched = True

    @staticmethod
    def to_policy_image(obs):
        return np.ascontiguousarray(obs[IMAGE_KEY][::-1, ::-1])  # rot180, as libero_client.py

    def reset(self, env_ids, seeds=None):
        pass  # window_size=1: the server keeps no per-episode history

    def query_batch(self, obs_list, env_ids):
        imgs = [self.to_policy_image(o) for o in obs_list]
        if self.batched:
            self.conn.send({"cmd": "act_batch", "images": imgs, "instruction": self.instruction})
            out = self.conn.recv()
            if "error" not in out:
                return np.asarray(out["env"], np.float32)
            self.batched = False  # original server: fall back to one query per env
            print("[octo] server has no act_batch; using one query per env (slower)", flush=True)
        acts = []
        for im in imgs:
            self.conn.send({"cmd": "act", "image": im, "instruction": self.instruction})
            acts.append(self.conn.recv()["env"])
        return np.asarray(acts, np.float32)

    def close(self):
        try:
            self.conn.send({"cmd": "close"})
            self.conn.recv()
        except (EOFError, OSError, BrokenPipeError):
            pass


class FakeOcto:
    """Stand-in for testing without Octo: moves toward the goal with a constant bias,
    so a residual has something real to correct."""

    def __init__(self, bias=(0.25, -0.2, 0.0), seed=0):
        self.bias = np.array(bias, dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    def reset(self, env_ids, seeds=None):
        pass

    def query_batch(self, obs_list, env_ids):
        out = []
        for o in obs_list:
            d = np.clip((o["goal_pos"] - o["robot0_eef_pos"]) * 10 + self.bias, -1, 1)
            a = np.zeros((CHUNK, ACT_DIM), np.float32)
            a[:, :3] = d + self.rng.normal(0, 0.05, (CHUNK, 3))
            a[:, 6] = -1
            out.append(a)
        return np.stack(out)


# --------------------------------------------------------------------------------------
# 2. Simulator workers (one LIBERO env per process)
# --------------------------------------------------------------------------------------
def _make_libero_env(task_id, img_size):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=img_size, camera_widths=img_size)
    return env


def _remove_distractor_bowl(env):
    """Diagnostic only: move the black bowl that is NOT the task's target off the table (onto the floor, out of view).
    Target = the bowl named in the task goal (BDDL); fallback = remove the highest bowl (e.g. the one on the cabinet)."""
    sim = env.env.sim
    joints = [n for n in sim.model.joint_names if "bowl" in n]
    if len(joints) < 2:
        raise RuntimeError(f"--remove_distractor: expected 2 bowls, found joints {joints}")
    target = None
    try:
        goal = env.env.parsed_problem["goal_state"]
        toks = [str(t) for g in goal for t in g if "bowl" in str(t)]
        target = toks[0] if toks else None
    except Exception:  # noqa: BLE001
        pass
    cands = [j for j in joints if not (target and j.startswith(target + "_"))]
    if len(cands) != 1:
        cands = sorted(joints, key=lambda j: -float(sim.data.get_joint_qpos(j)[2]))[:1]
    j = cands[0]
    before = np.array(sim.data.get_joint_qpos(j)[:3], dtype=float)
    q = np.array(sim.data.get_joint_qpos(j), dtype=float)
    q[:3] = [2.5, 2.5, 0.1]  # on the floor, far outside the workspace and the camera view
    sim.data.set_joint_qpos(j, q)
    try:
        sim.data.set_joint_qvel(j, np.zeros(6))
    except Exception:  # noqa: BLE001
        pass
    sim.forward()
    return j, target, before


class _FakeEnv:
    """Point-mass stand-in: success when eef within 2 cm of goal."""

    def __init__(self):
        self.rng = np.random.default_rng(0)

    def seed(self, s):
        self.rng = np.random.default_rng(s)

    def reset(self):
        self.eef = self.rng.uniform(-0.1, 0.1, 3)
        self.goal = self.rng.uniform(0.15, 0.25, 3)
        return self._obs()

    def set_init_state(self, state):
        self.eef = np.array(state[:3], np.float64)
        self.goal = np.array(state[3:6], np.float64)
        return self._obs()

    def step(self, a):
        self.eef += 0.01 * np.clip(a[:3], -1, 1) + self.rng.normal(0, 0.001, 3)
        done = bool(np.linalg.norm(self.eef - self.goal) < 0.02)
        return self._obs(), float(done), done, {}

    def _obs(self):
        e = getattr(self, "eef", np.zeros(3))
        return {
            "robot0_eef_pos": e.copy(),
            "robot0_eef_quat": np.array([1.0, 0, 0, 0]),
            "robot0_gripper_qpos": np.zeros(2),
            "bowl_1_pos": getattr(self, "goal", np.zeros(3)).copy(),
            "goal_pos": getattr(self, "goal", np.zeros(3)).copy(),
            IMAGE_KEY: np.zeros((8, 8, 3), np.uint8),
        }

    def close(self):
        pass


def _worker(remote, task_id, img_size, fake, remove_distractor=False):
    env = _FakeEnv() if fake else _make_libero_env(task_id, img_size)
    reported = False
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                state, seed = data
                if seed is not None:
                    env.seed(int(seed))
                obs = env.reset()  # LIBERO samples a new random layout here
                if state is not None:  # fixed benchmark scene (evaluation / fixed-scene training)
                    obs = env.set_init_state(state)
                if remove_distractor and not fake:
                    j, target, before = _remove_distractor_bowl(env)
                    if not reported:
                        print(f"[remove_distractor] task {task_id}: target={target}, moved {j} from "
                              f"({before[0]:+.3f},{before[1]:+.3f},{before[2]:.3f}) off the table", flush=True)
                        reported = True
                for _ in range(NUM_SETTLE):
                    obs, _, _, _ = env.step(SETTLE_ACTION)
                remote.send(obs)
            elif cmd == "step":
                obs, _, done, _ = env.step(data)
                remote.send((obs, bool(done)))
            elif cmd == "close":
                break
    finally:
        env.close()
        remote.close()


class SimPool:
    def __init__(self, task_id, n_envs, img_size=256, fake=False, remove_distractor=False):
        ctx = mp.get_context("spawn")  # spawn: safe with EGL / MuJoCo
        self.remotes, self.procs = [], []
        for _ in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, task_id, img_size, fake, remove_distractor), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
        self.n = n_envs
        if fake:
            rng = np.random.default_rng(123)
            self.init_states = [
                np.concatenate([rng.uniform(-0.1, 0.1, 3), rng.uniform(0.15, 0.25, 3)]) for _ in range(50)
            ]
            self.instruction = "fake task"
        else:
            from libero.libero import benchmark

            suite = benchmark.get_benchmark_dict()["libero_spatial"]()
            self.init_states = suite.get_task_init_states(task_id)
            self.instruction = suite.get_task(task_id).language

    def reset(self, ids, state_ids, seeds):
        for i, s, sd in zip(ids, state_ids, seeds):
            # s < 0 -> freshly randomised scene (no set_init_state)
            self.remotes[i].send(("reset", (self.init_states[s] if s >= 0 else None, sd)))
        return [self.remotes[i].recv() for i in ids]

    def step(self, ids, actions):
        for i, a in zip(ids, actions):
            self.remotes[i].send(("step", a))
        res = [self.remotes[i].recv() for i in ids]
        return [r[0] for r in res], np.array([r[1] for r in res])

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)


# --------------------------------------------------------------------------------------
# 3. Residual vector env
# --------------------------------------------------------------------------------------
def object_keys(obs):
    return sorted(k for k in obs if k.endswith("_pos") and not k.startswith("robot0") and k != "goal_pos")


class ResidualVecEnv:
    """Vector env seen by PPO. Action = residual u (n_envs, res_dims), unbounded;
    applied as alpha * tanh(u) on the first `res_dims` action dims (default 6 = leave
    the gripper to Octo).

    job_fn(env_idx) -> (state_id, seed) or None. Training samples random train-split
    states forever; evaluation hands out a fixed list of (state, seed) jobs.

    Features:
      actor : a_base(7) | chunk-index one-hot(4) | eef pos, quat, gripper(9) | t/220 (1)
              [+ object positions if priv_actor]
      critic: actor features + object positions (asymmetric critic; discarded at test time)
    """

    def __init__(self, sims, octo, job_fn, alpha=0.1, res_dims=6, priv_actor=False, exec_horizon=CHUNK,
                 obj_noise=0.0, obj_dropout=0.0, seed=0):
        self.sims, self.octo, self.job_fn = sims, octo, job_fn
        # object-centric actor (priv_actor): optional pose noise (metres) and per-object dropout, actor side only
        self.obj_noise, self.obj_dropout = float(obj_noise), float(obj_dropout)
        self.feat_rng = np.random.default_rng(seed + 12345)
        assert 1 <= exec_horizon <= CHUNK
        self.exec_h = exec_horizon  # re-query Octo after this many executed actions (4 = whole chunk, as in training)
        self.alpha, self.res_dims, self.priv_actor = alpha, res_dims, priv_actor
        n = sims.n
        self.n = n
        self.obs = [None] * n
        self.chunks = np.zeros((n, CHUNK, ACT_DIM), np.float32)
        self.k = np.full(n, CHUNK)
        self.t = np.zeros(n, int)
        self.active = np.zeros(n, bool)
        self.state_id = np.full(n, -1)
        self.seed = [None] * n
        self.obj_keys = None
        self._reset_envs(list(range(n)))
        self._refill()

    # ---- internals ----
    def _reset_envs(self, ids):
        go, states, seeds = [], [], []
        for i in ids:
            job = self.job_fn(i)
            if job is None:
                self.active[i] = False
                continue
            go.append(i)
            states.append(job[0])
            seeds.append(job[1])
        if not go:
            return
        obs = self.sims.reset(go, states, seeds)
        self.octo.reset(go, seeds)
        for i, o, s, sd in zip(go, obs, states, seeds):
            self.obs[i], self.state_id[i], self.seed[i] = o, s, sd
            self.t[i], self.k[i], self.active[i] = 0, CHUNK, True
        if self.obj_keys is None:
            self.obj_keys = object_keys(obs[0])

    def _refill(self):
        ids = [i for i in range(self.n) if self.active[i] and self.k[i] >= self.exec_h]
        if ids:
            self.chunks[ids] = self.octo.query_batch([self.obs[i] for i in ids], ids)
            self.k[ids] = 0

    def _feat(self, i):
        o = self.obs[i]
        if o is None or not self.active[i]:
            return None, None
        onehot = np.eye(CHUNK)[min(self.k[i], CHUNK - 1)]
        robot = np.concatenate([np.asarray(o[k], np.float64).ravel() for k in ROBOT_KEYS])
        priv = np.concatenate([np.asarray(o[k], np.float64).ravel() for k in self.obj_keys]) if self.obj_keys else np.zeros(0)
        base = np.concatenate([self.chunks[i, min(self.k[i], CHUNK - 1)], onehot, robot, [self.t[i] / MAX_STEPS]])
        critic = np.concatenate([base, priv])  # critic always gets clean object positions
        if not self.priv_actor:
            return base.astype(np.float32), critic.astype(np.float32)
        p_act = priv.copy()
        if self.obj_noise > 0:
            p_act += self.feat_rng.normal(0.0, self.obj_noise, p_act.shape)
        if self.obj_dropout > 0 and p_act.size:
            drop = self.feat_rng.random(p_act.size // 3) < self.obj_dropout  # every *_pos key is 3-D
            p_act[np.repeat(drop, 3)] = 0.0
        return np.concatenate([base, p_act]).astype(np.float32), critic.astype(np.float32)

    # ---- public ----
    def features(self):
        fa, fc = zip(*[self._feat(i) for i in range(self.n)])
        da = next(x for x in fa if x is not None).shape[0]
        dc = next(x for x in fc if x is not None).shape[0]
        A = np.stack([x if x is not None else np.zeros(da, np.float32) for x in fa])
        C = np.stack([x if x is not None else np.zeros(dc, np.float32) for x in fc])
        return A, C

    def base_actions(self):
        return self.chunks[np.arange(self.n), np.minimum(self.k, CHUNK - 1)].copy()

    def compose(self, u):
        a = self.base_actions()
        a[:, : self.res_dims] += self.alpha * np.tanh(u[:, : self.res_dims])
        return np.clip(a, -1.0, 1.0)

    def step(self, u):
        """Returns reward (n,), done (n,), list of finished-episode dicts, frames dict."""
        a = self.compose(u)
        ids = [i for i in range(self.n) if self.active[i]]
        reward = np.zeros(self.n, np.float32)
        done = np.zeros(self.n, bool)
        finished = []
        if not ids:
            return reward, done, finished
        obs, succ = self.sims.step(ids, a[ids])
        for j, i in enumerate(ids):
            self.obs[i] = obs[j]
            self.k[i] += 1
            self.t[i] += 1
            if succ[j]:
                reward[i] = 1.0
            if succ[j] or self.t[i] >= MAX_STEPS:
                done[i] = True
                finished.append(dict(env=i, state_id=int(self.state_id[i]), seed=self.seed[i],
                                     success=bool(succ[j]), length=int(self.t[i])))
        self._reset_envs([i for i in range(self.n) if done[i]])
        self._refill()
        return reward, done, finished

    def frame(self, i):
        o = self.obs[i]
        return None if o is None else np.ascontiguousarray(o[IMAGE_KEY][::-1, ::-1])

    def close(self):
        if hasattr(self.octo, "close"):
            self.octo.close()
        self.sims.close()
