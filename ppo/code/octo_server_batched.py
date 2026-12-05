"""Frozen-Octo server for residual RL (runs in the OCTO env).

Same protocol as octo_libero/eval/policy_server.py (multiprocessing.connection, pickled dicts, ONE client),
plus a batched command so N parallel simulators cost one GPU call instead of N:

    {"cmd": "info"}                                             -> policy info
    {"cmd": "reset"}                                            -> {"ok": True}
    {"cmd": "act", "image": uint8 HxWx3, "instruction": str}    -> {"raw": (H,7), "env": (H,7)}    (unchanged)
    {"cmd": "act_batch", "images": [B x HxWx3], "instruction": str} -> {"raw": (B,H,7), "env": (B,H,7)}
    {"cmd": "close"}                                            -> server exits

Images must already be in training orientation (rot180 of the raw render), exactly like libero_client.py sends.
"env" actions use LIBERO's gripper convention (-1 open, +1 close), exactly like the original server.

Usage (octo env):
  PYTHONPATH=/scratch/$USER/octo_libero python octo_server_batched.py \
      --checkpoint_dir /scratch/$USER/octo_runs/libero_spatial_octo_small --step 50000 --port 5555 --pad_to 16
"""
import argparse
import os
import time
from multiprocessing.connection import Listener

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint_dir", required=True)
parser.add_argument("--step", type=int, default=None)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--pad_to", type=int, default=16, help="pad batches to this size so JAX compiles only once")
parser.add_argument("--authkey", default=os.environ.get("OCTO_LIBERO_AUTHKEY", "octo-libero"))
args = parser.parse_args()

import tensorflow as tf  # noqa: E402

tf.config.set_visible_devices([], "GPU")
import jax  # noqa: E402
import numpy as np  # noqa: E402

from octo_libero_policy.policy import OctoLiberoPolicy, octo_gripper_to_env  # noqa: E402

policy = OctoLiberoPolicy(args.checkpoint_dir, step=args.step, seed=args.seed)
info = policy.info()
assert policy.window_size == 1, "act_batch assumes window_size=1 (no observation history), as in the baseline"
model = policy.model
task_cache = {}


def act_batch(images, instruction):
    imgs = np.stack(images).astype(np.uint8)  # (B, H, W, 3)
    B = imgs.shape[0]
    n = max(B, args.pad_to)
    if n > B:
        imgs = np.concatenate([imgs, np.repeat(imgs[:1], n - B, axis=0)])
    mask = np.ones((n, 1), dtype=bool)
    obs = {"image_primary": imgs[:, None], "timestep_pad_mask": mask}
    if "timestep" in policy.obs_keys:
        obs["timestep"] = np.zeros((n, 1), dtype=np.int32)
    if policy.wrist_shape is not None:  # trained with wrist=None -> zero image, pad mask False (as in training)
        obs["image_wrist"] = np.zeros((n, 1) + policy.wrist_shape, dtype=np.uint8)
    pad = {"image_primary": mask, "image_wrist": np.zeros_like(mask), "timestep": mask}
    obs["pad_mask_dict"] = {k: v for k, v in pad.items() if k in policy.pad_keys}
    key = (instruction, n)
    if key not in task_cache:
        task_cache[key] = model.create_tasks(texts=[instruction] * n)
    policy.rng, rng = jax.random.split(policy.rng)
    raw = np.asarray(model.sample_actions(obs, task_cache[key], unnormalization_statistics=policy.action_stats,
                                          rng=rng), dtype=np.float64)[:B]
    env = raw.copy()
    env[..., 6] = octo_gripper_to_env(raw[..., 6])
    return {"raw": raw, "env": env}


print(f"[server] loaded {args.checkpoint_dir} step={args.step} window_size={info['window_size']} "
      f"action_horizon={info['action_horizon']} pad_to={args.pad_to}", flush=True)
with Listener(("localhost", args.port), authkey=args.authkey.encode()) as listener:
    print(f"[server] READY on localhost:{args.port}", flush=True)
    with listener.accept() as conn:
        print("[server] client connected", flush=True)
        n_q, n_img, t_q = 0, 0, 0.0
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                print("[server] client disconnected", flush=True)
                break
            cmd = msg.get("cmd")
            t0 = time.time()
            if cmd == "act_batch":
                conn.send(act_batch(msg["images"], msg["instruction"]))
                n_q, n_img, t_q = n_q + 1, n_img + len(msg["images"]), t_q + time.time() - t0
            elif cmd == "act":
                conn.send(policy(msg["image"], msg["instruction"]))
                n_q, n_img, t_q = n_q + 1, n_img + 1, t_q + time.time() - t0
            elif cmd == "reset":
                policy.reset()
                conn.send({"ok": True})
            elif cmd == "info":
                conn.send(info)
            elif cmd == "close":
                conn.send({"ok": True})
                break
            else:
                conn.send({"error": f"unknown cmd {cmd!r}"})
            if n_q and n_q % 2000 == 0 and cmd.startswith("act"):
                print(f"[server] {n_q} queries / {n_img} images, {1000 * t_q / n_q:.1f} ms per query", flush=True)
        print(f"[server] done: {n_q} queries / {n_img} images, {1000 * t_q / max(n_q, 1):.1f} ms per query", flush=True)
