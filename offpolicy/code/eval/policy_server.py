"""Policy server (octo env): serves OctoLiberoPolicy to ONE client over localhost via multiprocessing.connection.

Protocol (pickled dicts):  {"cmd": "info"} -> policy info
                           {"cmd": "reset"} -> {"ok": True}      (call between episodes)
                           {"cmd": "act", "image": uint8 HxWx3, "instruction": str} -> {"raw": (H,7), "env": (H,7)}
                           {"cmd": "close"} -> {"ok": True}, server exits
Usage: PYTHONPATH=/scratch/mganapa3/octo_libero python policy_server.py --checkpoint_dir DIR [--step N] --port 5555
"""
import argparse
import os
import time
from multiprocessing.connection import Listener

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint_dir", required=True, help="Octo checkpoint dir (or hf://...)")
parser.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest)")
parser.add_argument("--unnorm_stats_json", default=None, help="override action statistics (e.g. pretrained-model plumbing test)")
parser.add_argument("--window_size", type=int, default=None, help="override history length (default: trained window from the checkpoint example batch)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--authkey", default=os.environ.get("OCTO_LIBERO_AUTHKEY", "octo-libero"))
args = parser.parse_args()

import tensorflow as tf  # noqa: E402

tf.config.set_visible_devices([], "GPU")
from octo_libero_policy.policy import OctoLiberoPolicy  # noqa: E402

policy = OctoLiberoPolicy(args.checkpoint_dir, step=args.step, unnorm_stats_json=args.unnorm_stats_json,
                          window_size=args.window_size, seed=args.seed)
info = policy.info()
print(f"[server] loaded {args.checkpoint_dir} step={args.step} window_size={info['window_size']} "
      f"action_horizon={info['action_horizon']} obs_keys={info['obs_keys']}", flush=True)

with Listener(("localhost", args.port), authkey=args.authkey.encode()) as listener:
    print(f"[server] READY on localhost:{args.port}", flush=True)
    with listener.accept() as conn:
        print(f"[server] client connected from {listener.last_accepted}", flush=True)
        n_act, t_act = 0, 0.0
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                print("[server] client disconnected", flush=True)
                break
            cmd = msg.get("cmd")
            if cmd == "act":
                t0 = time.time()
                conn.send(policy(msg["image"], msg["instruction"]))
                n_act, t_act = n_act + 1, t_act + time.time() - t0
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
        print(f"[server] served {n_act} action queries, mean {1000 * t_act / max(n_act, 1):.1f} ms/query", flush=True)
