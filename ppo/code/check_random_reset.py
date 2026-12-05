"""Quick check (login node is fine, no rendering): does LIBERO's env.reset() give a new random layout each time?
    python check_random_reset.py --task_id 9
Prints object positions after 3 resets; they should differ."""
import argparse, os
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv

p = argparse.ArgumentParser(); p.add_argument("--task_id", type=int, default=9); a = p.parse_args()
suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(a.task_id)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
env = ControlEnv(bddl_file_name=bddl, has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
print("task", a.task_id, ":", task.language)
rows = []
for k in range(3):
    obs = env.reset()
    keys = sorted(x for x in obs if x.endswith("_pos") and not x.startswith("robot0"))
    rows.append(np.concatenate([obs[x] for x in keys]))
    print(f"reset {k}:", "  ".join(f"{x[:-4]}=({obs[x][0]:+.3f},{obs[x][1]:+.3f})" for x in keys[:4]))
d = np.abs(rows[1] - rows[0]).max(), np.abs(rows[2] - rows[0]).max()
print(f"max position change between resets: {d[0]:.3f} m, {d[1]:.3f} m ->",
      "RANDOM layouts: OK" if min(d) > 0.005 else "NOT random (layouts identical)")
env.close()
