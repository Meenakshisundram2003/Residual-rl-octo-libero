# Sim vs rendering determinism probe [OURS, test tool]: run twice in separate processes (libero env), then compare the
# saved sim states and agentview images. Result 2026-11-21: sim state diff 0.0 over 60 steps; images differ by <=1 level
# in a few pixels on 7/60 steps (EGL rendering is not bit-reproducible).  usage: python render_determinism_probe.py out.npz
import os, sys, numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
out = sys.argv[1]
s = benchmark.get_benchmark_dict()["libero_spatial"](); t = s.get_task(9)
np.random.seed(0)
env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file), camera_heights=256, camera_widths=256)
env.seed(0); env.reset(); obs = env.set_init_state(s.get_task_init_states(9)[0])
rng = np.random.RandomState(123); acts = np.clip(rng.randn(60, 7) * 0.3, -1, 1); acts[:, 6] = -1
imgs, states = [], []
for a in acts:
    obs, _, _, _ = env.step(a); imgs.append(obs["agentview_image"].copy()); states.append(env.env.sim.get_state().flatten().copy())
np.savez(out, imgs=np.stack(imgs), states=np.stack(states))
