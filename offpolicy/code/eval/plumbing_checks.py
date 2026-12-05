"""Plumbing checks in the LIBERO env (libero env): (a) image orientation vs a training frame, (b) gripper sign.

(a) Renders the libero_spatial task whose instruction matches --rlds_frame's episode, at 256x256, and writes a
    side-by-side PNG: [RLDS training frame | raw render | rot180(raw) | flipud(raw)].
(b) Commands gripper +1 then -1 for N steps each and prints the finger opening, to confirm LIBERO's sign convention.
Usage: python plumbing_checks.py --rlds_frame PNG --instruction "..." --out PNG
"""
import argparse
import os

import numpy as np
from PIL import Image

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

parser = argparse.ArgumentParser()
parser.add_argument("--rlds_frame", required=True)
parser.add_argument("--instruction", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task_id = [i for i in range(suite.n_tasks) if suite.get_task(i).language == args.instruction][0]
task = suite.get_task(task_id)
print(f"task {task_id}: {task.language}")
env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                         camera_heights=256, camera_widths=256)
env.seed(0)
env.reset()
obs = env.set_init_state(suite.get_task_init_states(task_id)[0])
for _ in range(10):
    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))

raw = obs["agentview_image"]
rlds = np.asarray(Image.open(args.rlds_frame).convert("RGB"))
panels = [rlds, raw, raw[::-1, ::-1], raw[::-1]]
Image.fromarray(np.concatenate(panels, axis=1)).save(args.out)
print("saved", args.out, "panels: [RLDS | raw render | rot180(raw) | flipud(raw)]")
for name, p in zip(["raw", "rot180", "flipud"], panels[1:]):
    print(f"  mean |RLDS - {name}| = {np.abs(rlds.astype(float) - p.astype(float)).mean():.1f}")

print("\n(b) gripper sign: robot0_gripper_qpos[0] - qpos[1] = finger opening")
def opening(o):
    q = o["robot0_gripper_qpos"]
    return float(q[0] - q[1])
print(f"  start (after 10 steps of -1): opening {opening(obs):.4f}")
for g in [+1.0, -1.0]:
    for _ in range(15):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, g]))
    print(f"  after 15 steps of gripper {g:+.0f}: opening {opening(obs):.4f}")
env.close()
