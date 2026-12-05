"""Exit 0 if a LIBERO offscreen (EGL) render works with the current MUJOCO_EGL_DEVICE_ID, else non-zero.
Used by run_with_server.sh to find the EGL device that belongs to this job's GPU on multi-GPU nodes."""
import os

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_spatial"]()
task = suite.get_task(0)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
env.reset()
obs, _, _, _ = env.step(np.zeros(7))
img = obs["agentview_image"]
assert img.std() > 0, "rendered image is blank"
env.close()
print(f"EGL OK (MUJOCO_EGL_DEVICE_ID={os.environ.get('MUJOCO_EGL_DEVICE_ID', 'unset')})")
