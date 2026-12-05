"""LIBERO evaluation client (libero env): runs episodes in the simulator and queries eval/policy_server.py for actions.

Per task: env with 256x256 cameras, trial k uses the suite's k-th provided init state (set_init_state), then
--num_settle_steps no-op steps (zero motion, gripper open) so objects settle, then up to --max_steps policy steps.
Each policy query returns an action chunk; the first --exec_horizon actions are executed before re-querying
(default: the whole chunk). Success = env reports done (LIBERO task predicate satisfied).

Usage: python libero_client.py --out_dir DIR [--num_trials 50] [--exec_horizon N] [--port 5555] [--seed 0]
"""
import argparse
import datetime
import json
import os
import time
from multiprocessing.connection import Client

import imageio
import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

parser = argparse.ArgumentParser()
parser.add_argument("--task_suite", default="libero_spatial")
parser.add_argument("--tasks", default="all", help="comma-separated task ids, or 'all'")
parser.add_argument("--num_trials", type=int, default=50, help="trials per task (uses init states 0..N-1)")
parser.add_argument("--max_steps", type=int, default=220, help="max policy steps per episode (after settling)")
parser.add_argument("--num_settle_steps", type=int, default=10)
parser.add_argument("--exec_horizon", type=int, default=None, help="actions executed per chunk before re-query (default: whole chunk)")
parser.add_argument("--resolution", type=int, default=256)
parser.add_argument("--image_transform", default="rot180", choices=["rot180", "flipud", "none"],
                    help="raw robosuite render -> training (RLDS) orientation; rot180 verified in SETUP_LOG Step 8")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--videos_per_task", type=int, default=2)
parser.add_argument("--out_dir", required=True)
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--authkey", default=os.environ.get("OCTO_LIBERO_AUTHKEY", "octo-libero"))
parser.add_argument("--connect_timeout", type=float, default=600, help="seconds to wait for the server")
args = parser.parse_args()

SETTLE_ACTION = np.array([0, 0, 0, 0, 0, 0, -1.0])  # no motion, gripper open (LIBERO: -1 = open)


def to_policy_image(img: np.ndarray) -> np.ndarray:
    if args.image_transform == "rot180":
        img = img[::-1, ::-1]
    elif args.image_transform == "flipud":
        img = img[::-1]
    return np.ascontiguousarray(img)


def connect():
    deadline = time.time() + args.connect_timeout
    while True:
        try:
            return Client(("localhost", args.port), authkey=args.authkey.encode())
        except ConnectionRefusedError:
            if time.time() > deadline:
                raise
            time.sleep(5)


os.makedirs(os.path.join(args.out_dir, "videos"), exist_ok=True)
conn = connect()
conn.send({"cmd": "info"})
server_info = conn.recv()
exec_horizon = args.exec_horizon or server_info["action_horizon"]
print(f"[client] server: {server_info['checkpoint_dir']} step={server_info['step']} window={server_info['window_size']} "
      f"action_horizon={server_info['action_horizon']} | exec_horizon={exec_horizon} (flag {'set' if args.exec_horizon else 'default=whole chunk'})", flush=True)

suite = benchmark.get_benchmark_dict()[args.task_suite]()
task_ids = list(range(suite.n_tasks)) if args.tasks == "all" else [int(t) for t in args.tasks.split(",")]
np.random.seed(args.seed)
results = dict(
    task_suite=args.task_suite, seed=args.seed, checkpoint_dir=server_info["checkpoint_dir"], checkpoint_step=server_info["step"],
    window_size=server_info["window_size"], action_horizon=server_info["action_horizon"], exec_horizon=exec_horizon,
    num_trials_per_task=args.num_trials, max_steps=args.max_steps, num_settle_steps=args.num_settle_steps,
    resolution=args.resolution, image_transform=args.image_transform, started=datetime.datetime.now().isoformat(), tasks={},
)
all_env_actions, all_raw_actions = [], []
t_start = time.time()
for task_id in task_ids:
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=args.resolution, camera_widths=args.resolution)
    env.seed(args.seed)
    init_states = suite.get_task_init_states(task_id)
    assert args.num_trials <= len(init_states), f"only {len(init_states)} init states"
    episodes = []
    for trial in range(args.num_trials):
        env.reset()
        obs = env.set_init_state(init_states[trial])
        for _ in range(args.num_settle_steps):
            obs, _, _, _ = env.step(SETTLE_ACTION)
        conn.send({"cmd": "reset"})
        conn.recv()
        frames, success, steps, queue = [], False, 0, []
        while steps < args.max_steps:
            img = to_policy_image(obs["agentview_image"])
            if trial < args.videos_per_task:
                frames.append(img)
            if not queue:
                conn.send({"cmd": "act", "image": img, "instruction": task.language})
                out = conn.recv()
                queue = list(out["env"][:exec_horizon])
                all_raw_actions.append(out["raw"][:exec_horizon])
            action = queue.pop(0)
            all_env_actions.append(action)
            obs, reward, done, info = env.step(action)
            steps += 1
            if done:
                success = True
                break
        if trial < args.videos_per_task:
            frames.append(to_policy_image(obs["agentview_image"]))
            path = os.path.join(args.out_dir, "videos", f"task{task_id:02d}_trial{trial:02d}_{'success' if success else 'fail'}.mp4")
            imageio.mimsave(path, frames, fps=20)
        episodes.append(dict(trial=trial, success=success, steps=steps))
        print(f"[client] task {task_id} trial {trial}: {'SUCCESS' if success else 'fail'} in {steps} steps "
              f"({time.time() - t_start:.0f}s elapsed)", flush=True)
    env.close()
    n_succ = sum(e["success"] for e in episodes)
    results["tasks"][str(task_id)] = dict(language=task.language, successes=n_succ, trials=len(episodes),
                                          success_rate=n_succ / len(episodes), episodes=episodes)
    print(f"[client] === task {task_id} ({task.language}): {n_succ}/{len(episodes)}", flush=True)
    json.dump(results, open(os.path.join(args.out_dir, "results.json"), "w"), indent=1)  # partial results after each task

total_s = sum(t["successes"] for t in results["tasks"].values())
total_n = sum(t["trials"] for t in results["tasks"].values())
env_a, raw_a = np.array(all_env_actions), np.concatenate(all_raw_actions)
results.update(
    overall_success_rate=total_s / total_n, overall_successes=total_s, overall_trials=total_n,
    wall_time_s=time.time() - t_start, finished=datetime.datetime.now().isoformat(),
    executed_action_stats=dict(min=env_a.min(0).tolist(), max=env_a.max(0).tolist(), mean=env_a.mean(0).tolist(),
                               std=env_a.std(0).tolist(), gripper_close_fraction=float((env_a[:, 6] > 0).mean())),
    raw_policy_gripper_stats=dict(min=float(raw_a[:, 6].min()), max=float(raw_a[:, 6].max()), mean=float(raw_a[:, 6].mean())),
)
json.dump(results, open(os.path.join(args.out_dir, "results.json"), "w"), indent=1)
print(f"[client] OVERALL {total_s}/{total_n} = {100 * total_s / total_n:.1f}%  -> {args.out_dir}/results.json", flush=True)
conn.send({"cmd": "close"})
conn.recv()
