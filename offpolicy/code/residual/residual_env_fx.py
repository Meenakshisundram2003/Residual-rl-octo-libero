"""[FX VARIANT, task 4] Copy of residual_env.py with an optional PRIVILEGED fixture state (--fixture_state):
  + top-drawer slide position (joint wooden_cabinet_1_top_level, qpos, m) + cabinet base position (body
  wooden_cabinet_1_base, xyz, m) appended to "state" (109 -> 113). Octo, the paper's ResFiT (images, "no privileged
  object state", Sec. IV-A) and our task-9/7 runs do NOT see this. With --fixture_state off this file behaves exactly
  like residual_env.py. [OURS] Everything below is otherwise unchanged from residual_env.py.

ResidualLiberoEnv: one LIBERO task + frozen Octo base policy (via the policy server) + a residual action.
Runs in the "libero" conda env (Python 3.8). Replaces ResFiT's env stack for our setup:
  resfit/dexmg/environments/dexmg.py              (robosuite env -> here: LIBERO OffScreenRenderEnv, as eval/libero_client.py)
  resfit/rl_finetuning/wrappers/residual_env_wrapper.py  (BasePolicyVecEnvWrapper: base action in obs, base + residual)
Reference repo: amazon-far/residual-offpolicy-rl @ 66262b06a0caf159fb001504949b7b48ccda5f64 (CC BY-NC 4.0).

Per episode (mirrors eval/libero_client.py:90-113 exactly so the zero-residual mode reproduces the baseline harness):
  env.reset(); env.set_init_state(init_states[init_idx]); 10 settle steps of [0,0,0,0,0,0,-1]; server "reset";
  query Octo once per 4-action chunk on the rot180 agentview image; execute chunk[k] (+ residual) every step;
  reward 1 on success (LIBERO done = _check_success(), bddl_base_domain.py:807) else 0;
  terminated = success, truncated = 220 policy steps without success (dexmg.py:315-318 semantics).
Action (normalized [-1,1] space of ResFiT's ActionScaler, residual_env_wrapper.py:130-145):
  base_n = scale(a_base);  combined_n = base_n + mask * residual      (residual already = action_scale*tanh(.) from the actor)
  a_env  = unscale(combined_n)  (unscale clamps combined_n to [-1,1] first, normalization.py:128-132)
  a_env[6] = a_base[6]  [OURS: gripper is Octo's command, residual only on arm dims 0-5]
  a_env  = clip(a_env, -1, 1)  [OURS: env action_spec; identical to the OSC controller's own input clip,
                                robosuite/controllers/base_controller.py:120]
  info["scaled_action"] = combined_n (UNclamped, exactly what residual_env_wrapper.py:145 stores in the buffer)
  zero_residual=True bypasses all of this and executes Octo's env action bit-for-bit (as libero_client.py:107-109).
Observation returned (dict of float32 arrays) [OURS, low-dim]:
  state       = robot0_proprio-state (39) ++ object-state (70)  (raw; the learner standardizes it)
  task_onehot = one-hot(task_id, 10)
  base_action = Octo env action for the NEXT step (7), base_naction = scale(base_action);
  both zero on the terminal observation (residual_env_wrapper.py:180-192 zero-pads final_obs base actions).

Modes:
  --smoke : run zero-residual episodes on --init_states, write results.json in the baseline format (Phase-1 tests)
  --serve : worker for the learner (Phase 3): connects to --learner_port and executes reset/step commands
"""
import argparse
import datetime
import json
import os
import sys
import time
from multiprocessing.connection import Client

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "resfit_port"))  # our copy of the repo's package tree (resfit/...)
sys.path.insert(0, HERE)

SETTLE_ACTION = np.array([0, 0, 0, 0, 0, 0, -1.0])  # libero_client.py:41 (no motion, gripper open)
DEFAULT_STATS = "/scratch/mganapa3/octo_runs/libero_spatial_octo_small/dataset_statistics.json"
ARM_MASK = np.array([1, 1, 1, 1, 1, 1, 0], dtype=np.float32)  # [OURS] residual on arm dims 0-5 only
STATE_KEYS = ("robot0_proprio-state", "object-state")  # [OURS] low-dim observation
FIXTURE_JOINT = "wooden_cabinet_1_top_level"  # [OURS, FX] top-drawer slide joint, range [-0.16, 0.01] m
FIXTURE_BODY = "wooden_cabinet_1_base"  # [OURS, FX] cabinet base body
N_FIXTURE = 4  # slide position + base xyz


def fixture_state(sim):
    """[OURS, FX] (top-drawer slide qpos, cabinet base x, y, z) read from the MuJoCo state (privileged)."""
    m, d = sim.model, sim.data
    adr = m.jnt_qposadr[m.joint(FIXTURE_JOINT).id]
    return np.concatenate([[d.qpos[adr]], np.asarray(d.body(FIXTURE_BODY).xpos)]).astype(np.float64)


def _log(msg):
    """[FX] timestamped, flushed startup log line (worker stdout is a file, i.e. block-buffered otherwise)."""
    print(f"[worker {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def connect(port, authkey, timeout=600.0):
    """Same retry loop as libero_client.py:52-60."""
    deadline = time.time() + timeout
    while True:
        try:
            return Client(("localhost", port), authkey=authkey.encode())
        except ConnectionRefusedError:
            if time.time() > deadline:
                raise
            time.sleep(2)


def to_policy_image(img):
    """libero_client.py:44-49 with image_transform="rot180" (the baseline setting)."""
    return np.ascontiguousarray(img[::-1, ::-1])


def build_action_scaler(stats_json=DEFAULT_STATS, action_scale=0.1, min_range_per_dim=0.1):
    """ResFiT ActionScaler (verbatim copy, resfit_port/resfit/rl_finetuning/utils/normalization.py), built the way
    train_residual_td3.py:246-251 builds it: from dataset action min/max, action_scale = agent.actor.action_scale,
    min_range_per_dim = offline_data.min_action_range. Stats = Octo's dataset_statistics.json (the base policy's training
    data). [OURS] gripper dim uses the env convention [-1, 1] because the stored gripper stats are in Octo's 0/1 convention."""
    import torch
    from resfit.rl_finetuning.utils.normalization import ActionScaler

    torch.set_num_threads(1)
    st = json.load(open(stats_json))["action"]
    amin, amax = list(map(float, st["min"])), list(map(float, st["max"]))
    amin[6], amax[6] = -1.0, 1.0
    return ActionScaler.from_dataset_stats({"min": amin, "max": amax}, action_scale=action_scale,
                                           min_range_per_dim=min_range_per_dim, device="cpu")


class ResidualLiberoEnv:
    def __init__(self, task_id, octo_port, authkey=None, task_suite="libero_spatial", max_steps=220, num_settle_steps=10,
                 resolution=256, seed=0, action_scale=0.1, min_action_range=0.1, stats_json=DEFAULT_STATS,
                 zero_residual=False, exec_horizon=None, connect_timeout=600.0, fixture_state=False):
        authkey = authkey or os.environ.get("OCTO_LIBERO_AUTHKEY", "octo-libero")
        self.task_id, self.max_steps, self.num_settle_steps = task_id, max_steps, num_settle_steps
        self.zero_residual, self.task_suite, self.resolution, self.seed = zero_residual, task_suite, resolution, seed
        self.fixture_state = bool(fixture_state)  # [OURS, FX]
        # Same order of operations as libero_client.py:64-87: connect + info, suite, np seed, env, env.seed, init states.
        _log(f"connecting to Octo server on port {octo_port}")
        self.octo = connect(octo_port, authkey, connect_timeout)
        self.server_info = self._rpc({"cmd": "info"})
        _log("Octo server connected (info received); creating LIBERO env")
        self.exec_horizon = exec_horizon or self.server_info["action_horizon"]
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.suite = benchmark.get_benchmark_dict()[task_suite]()
        np.random.seed(seed)
        self.task = self.suite.get_task(task_id)
        self.language = self.task.language
        bddl = os.path.join(get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file)
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
        self.env.seed(seed)
        self.init_states = self.suite.get_task_init_states(task_id)
        self.task_onehot = np.eye(self.suite.n_tasks, dtype=np.float32)[task_id]
        self.scaler = build_action_scaler(stats_json, action_scale, min_action_range)
        self.action_dim = 7
        self.done = True
        _log(f"LIBERO env + action scaler ready (task {task_id}, fixture_state={self.fixture_state})")

    # ---------------------------------------------------------------- helpers
    def _rpc(self, msg):
        self.octo.send(msg)
        return self.octo.recv()

    def _scale(self, a):
        import torch
        return self.scaler.scale(torch.as_tensor(np.asarray(a, dtype=np.float32))).numpy()

    def _unscale(self, a_n):
        import torch
        return self.scaler.unscale(torch.as_tensor(np.asarray(a_n, dtype=np.float32))).numpy().astype(np.float64)

    def _query(self, obs):
        out = self._rpc({"cmd": "act", "image": to_policy_image(obs["agentview_image"]), "instruction": self.language})
        self.chunk = np.asarray(out["env"][: self.exec_horizon])  # libero_client.py:105 (whole chunk by default)
        self.k = 0
        self.n_queries += 1

    def _make_obs(self, obs, base_action):
        parts = [np.asarray(obs[k], dtype=np.float64).ravel() for k in STATE_KEYS]
        if self.fixture_state:  # [OURS, FX] privileged fixture state, read at the same time as obs
            parts.append(fixture_state(self.env.env.sim))
        state = np.concatenate(parts).astype(np.float32)
        if base_action is None:  # terminal observation: zero base action (residual_env_wrapper.py:185-190)
            base, base_n = np.zeros(7, np.float32), np.zeros(7, np.float32)
        else:
            base = np.asarray(base_action, dtype=np.float32)
            base_n = self._scale(base_action).astype(np.float32)
        return {"state": state, "task_onehot": self.task_onehot, "base_action": base, "base_naction": base_n}

    @property
    def obs_dims(self):
        return {"state": 39 + 70 + (N_FIXTURE if self.fixture_state else 0), "task_onehot": int(self.suite.n_tasks),
                "base_action": 7, "fixture_state": self.fixture_state}

    # ---------------------------------------------------------------- gym-style API
    def reset(self, init_idx):
        """libero_client.py:91-96: reset, set the init state, settle, reset the server's history, first chunk."""
        self.env.reset()
        obs = self.env.set_init_state(self.init_states[init_idx])
        for _ in range(self.num_settle_steps):
            obs, _, _, _ = self.env.step(SETTLE_ACTION)
        self._rpc({"cmd": "reset"})
        self.init_idx, self.steps, self.done, self.n_queries = int(init_idx), 0, False, 0
        self._query(obs)
        self.last_raw_obs = obs
        return self._make_obs(obs, self.chunk[self.k])

    def step(self, residual=None):
        assert not self.done, "episode finished: call reset()"
        a_base = np.asarray(self.chunk[self.k], dtype=np.float64)  # libero_client.py:107
        if self.zero_residual:
            assert residual is None or not np.any(residual), "zero_residual mode got a non-zero residual"
            a_env = a_base.copy()  # bit-exact baseline action
            combined_n = self._scale(a_base)
        else:
            res = np.zeros(7, np.float32) if residual is None else np.asarray(residual, np.float32).reshape(7)
            combined_n = self._scale(a_base) + ARM_MASK * res  # residual_env_wrapper.py:136
            a_env = self._unscale(combined_n)  # residual_env_wrapper.py:139 (clamps to [-1,1] inside)
            a_env[6] = a_base[6]  # [OURS] gripper = Octo's
            a_env = np.clip(a_env, -1.0, 1.0)  # [OURS] env action_spec (= controller clip)
        obs, _, done, _ = self.env.step(a_env)  # libero_client.py:109
        self.steps += 1
        self.k += 1
        success = bool(done)  # libero_client.py:111-113
        terminated = success
        truncated = (not success) and self.steps >= self.max_steps  # libero_client.py:98
        self.done = terminated or truncated
        if not self.done and self.k >= len(self.chunk):  # queue empty -> re-query (libero_client.py:102-106)
            self._query(obs)
        self.last_raw_obs = obs
        info = {"scaled_action": combined_n.astype(np.float32), "executed_action": a_env, "base_action": a_base,
                "success": success, "steps": self.steps, "init_idx": self.init_idx}
        next_obs = self._make_obs(obs, None if self.done else self.chunk[self.k])
        return next_obs, float(success), terminated, truncated, info

    def close(self):
        try:
            self.octo.send({"cmd": "close"})
            self.octo.recv()
        except (OSError, EOFError):
            pass
        self.env.close()


# ==================================================================== --smoke
def run_smoke(a):
    env = ResidualLiberoEnv(a.task_id, a.octo_port, task_suite=a.task_suite, max_steps=a.max_steps,
                            num_settle_steps=a.num_settle_steps, seed=a.seed, action_scale=a.action_scale,
                            fixture_state=a.fixture_state,
                            zero_residual=(a.residual_mode == "exact"))
    started, t0 = datetime.datetime.now().isoformat(), time.time()
    episodes, n_steps, max_dev = [], 0, 0.0
    for idx in parse_indices(a.init_states):
        obs = env.reset(idx)
        assert obs["state"].shape == (env.obs_dims["state"],), obs["state"].shape
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(None if a.residual_mode == "exact" else np.zeros(7, np.float32))
            # deviation of what the controller actually receives (after its own clip to [-1,1]) from Octo's action
            dev = float(np.max(np.abs(np.clip(info["executed_action"], -1, 1) - np.clip(info["base_action"], -1, 1))))
            max_dev = max(max_dev, dev)
            done = term or trunc
        n_steps += env.steps
        episodes.append({"trial": idx, "success": info["success"], "steps": info["steps"]})
        print(f"[smoke w{a.worker_id}] task {a.task_id} scene {idx}: {'SUCCESS' if info['success'] else 'fail'} in "
              f"{info['steps']} steps ({time.time() - t0:.0f}s, max action dev so far {max_dev:.2e})", flush=True)
    from results_io import make_results
    wall = time.time() - t0
    res = make_results(task_suite=a.task_suite, seed=a.seed, server_info=env.server_info, task_id=a.task_id,
                       language=env.language, episodes=episodes, max_steps=a.max_steps,
                       num_settle_steps=a.num_settle_steps, started=started, wall_time_s=wall,
                       extra={"residual": {"mode": "zero_residual_" + a.residual_mode, "action_scale": a.action_scale,
                                           "max_abs_action_deviation_after_controller_clip": max_dev,
                                           "policy_steps": n_steps, "policy_steps_per_s": n_steps / wall,
                                           "server": env.server_info.get("server", "eval/policy_server.py")}})
    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[smoke w{a.worker_id}] {res['overall_successes']}/{res['overall_trials']} -> {a.out}", flush=True)


# ==================================================================== --serve
def run_serve(a):
    """Worker loop for the learner (residual/vec_env.py). Messages (pickled dicts, numpy arrays / lists only):
         {"cmd":"reset","init_idx":i}                          -> {"obs": obs}
         {"cmd":"step","residual":[7 floats],"next_init_idx":j|None}
             -> {"obs","reward","terminated","truncated","info"} ; if the episode ended and next_init_idx is given the
                env is reset right away (gymnasium SAME_STEP autoreset, as dexmg.py:667-673): "obs" is then the reset
                observation and "final_obs" the terminal one.
         {"cmd":"close"}
    """
    env = ResidualLiberoEnv(a.task_id, a.octo_port, task_suite=a.task_suite, max_steps=a.max_steps,
                            num_settle_steps=a.num_settle_steps, seed=a.seed, action_scale=a.action_scale,
                            fixture_state=a.fixture_state,
                            zero_residual=False)
    _log(f"worker {a.worker_id}: connecting to learner on port {a.learner_port}")
    learner = connect(a.learner_port, os.environ.get("RESFIT_AUTHKEY", "resfit-learner"))
    _log(f"worker {a.worker_id}: learner connected (handshake done); sending hello")
    learner.send({"hello": a.worker_id, "task_id": a.task_id, "language": env.language, "obs_dims": env.obs_dims,
                  "server_info": {k: v for k, v in env.server_info.items() if k != "action_stats"}})
    while True:
        try:
            msg = learner.recv()
        except EOFError:
            break
        cmd = msg["cmd"]
        if cmd == "reset":
            learner.send({"obs": env.reset(msg["init_idx"])})
        elif cmd == "step":
            obs, r, term, trunc, info = env.step(np.asarray(msg["residual"], dtype=np.float32))
            out = {"obs": obs, "reward": r, "terminated": term, "truncated": trunc, "info": info}
            if (term or trunc) and msg.get("next_init_idx") is not None:
                out["final_obs"] = obs
                out["obs"] = env.reset(msg["next_init_idx"])
            learner.send(out)
        elif cmd == "close":
            learner.send({"ok": True})
            break
    env.close()


def parse_indices(s):
    out = []
    for part in str(s).split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task_id", type=int, required=True, help="0-based LIBERO-Spatial task index")
    p.add_argument("--task_suite", default="libero_spatial")
    p.add_argument("--octo_port", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=220)
    p.add_argument("--num_settle_steps", type=int, default=10)
    p.add_argument("--action_scale", type=float, default=0.1, help="ResFiT agent.actor.action_scale (residual_td3.py:97)")
    p.add_argument("--worker_id", type=int, default=0)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--serve", action="store_true")
    p.add_argument("--residual_mode", choices=["exact", "scaled"], default="scaled",
                   help="smoke: exact = zero-residual pass-through; scaled = a_res=0 through the scaler/clip path")
    p.add_argument("--init_states", default="0-49")
    p.add_argument("--out", default=None)
    p.add_argument("--learner_port", type=int, default=None)
    p.add_argument("--fixture_state", action="store_true", help="[FX] append privileged drawer/cabinet state (+4)")
    a = p.parse_args()
    if a.smoke:
        run_smoke(a)
    else:
        run_serve(a)


if __name__ == "__main__":
    main()
