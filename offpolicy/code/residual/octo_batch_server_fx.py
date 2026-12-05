"""[FX copy, used by train_residual_fx.sbatch] octo_batch_server.py with listen backlog 128 instead of Python's default 1
(simultaneous worker connects could otherwise be silently dropped by the kernel). Otherwise unchanged.

Multi-client, batched Octo policy server (octo env).  [OURS]

Same wire protocol as eval/policy_server.py (pickled dicts over multiprocessing.connection, policy_server.py:3-6), but it
accepts MANY clients (e.g. 8 training + 5 eval LIBERO workers) and answers concurrent "act" requests with ONE batched
model.sample_actions call. Per-request semantics are those of OctoLiberoPolicy.__call__ (octo_libero_policy/policy.py:79-90):
each client has its own observation history and step counter t (the model's obs include "timestep", which depends on t);
we swap them into the shared OctoLiberoPolicy and reuse its own _observation() to build every row of the batch, then use
octo_gripper_to_env for the gripper. The batch is always padded to --max_batch rows (sample_actions is jax.jit-ed, so a
fixed shape means a single compilation); padded rows are discarded.

Commands:  {"cmd": "info"} -> policy info (+ server fields)       {"cmd": "reset"} -> {"ok": True}  (this client only)
           {"cmd": "act", "image": uint8 HxWx3, "instruction": str} -> {"raw": (H,7), "env": (H,7)}
           {"cmd": "seed", "seed": int} -> {"ok": True}  (re-seeds the shared JAX RNG)
           {"cmd": "stats"} -> timing counters      {"cmd": "close"} -> {"ok": True} (this client disconnects)
           {"cmd": "shutdown"} -> {"ok": True}, server exits
Note: the RNG is shared across clients, so with >1 client the samples a given episode receives depend on batching order
(statistically identical to the single-client server, not bit-identical).

Usage: PYTHONPATH=/scratch/mganapa3/octo_libero python octo_batch_server.py --checkpoint_dir DIR --step 50000 --port P
"""
import argparse
import os
import threading
import time
from collections import deque
from multiprocessing.connection import Listener, wait

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint_dir", required=True)
parser.add_argument("--step", type=int, default=None)
parser.add_argument("--unnorm_stats_json", default=None)
parser.add_argument("--window_size", type=int, default=None)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--authkey", default=os.environ.get("OCTO_LIBERO_AUTHKEY", "octo-libero"))
parser.add_argument("--max_batch", type=int, default=16, help="fixed (padded) batch size; >= number of clients")
parser.add_argument("--gather_ms", type=float, default=4.0,
                    help="after the first act request, wait up to this long for other clients' requests")
parser.add_argument("--mem_fraction", default="0.25", help="XLA_PYTHON_CLIENT_MEM_FRACTION if not already set")
args = parser.parse_args()
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", args.mem_fraction)

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

tf.config.set_visible_devices([], "GPU")  # as policy_server.py:26
import jax  # noqa: E402

from octo_libero_policy.policy import OctoLiberoPolicy, octo_gripper_to_env  # noqa: E402

policy = OctoLiberoPolicy(args.checkpoint_dir, step=args.step, unnorm_stats_json=args.unnorm_stats_json,
                          window_size=args.window_size, seed=args.seed)
info = policy.info()
info.update(server="octo_batch_server", max_batch=args.max_batch)
print(f"[server] loaded {args.checkpoint_dir} step={args.step} window_size={info['window_size']} "
      f"action_horizon={info['action_horizon']} obs_keys={info['obs_keys']} max_batch={args.max_batch} "
      f"XLA_PYTHON_CLIENT_MEM_FRACTION={os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION')}", flush=True)


class ClientState:
    def __init__(self):
        self.history = deque(maxlen=policy.window_size)  # = OctoLiberoPolicy.reset()
        self.t = 0


lock = threading.Lock()
clients = {}  # conn -> ClientState
task_cache = {}
stats = dict(n_queries=0, n_batches=0, t_batches=0.0, max_rows=0)
stop = threading.Event()


def accept_loop(listener):
    while not stop.is_set():
        try:
            c = listener.accept()
        except OSError:
            break
        except Exception as e:  # e.g. AuthenticationError from a client with a wrong key: keep serving the others
            print(f"[server] rejected a connection: {type(e).__name__}: {e}", flush=True)  # (session-2 bug fix)
            continue
        with lock:
            clients[c] = ClientState()
        print(f"[server] client connected from {listener.last_accepted} ({len(clients)} connected)", flush=True)


def drop(c):
    with lock:
        clients.pop(c, None)
    try:
        c.close()
    except OSError:
        pass


def build_row(c, image):
    assert image.dtype == np.uint8 and image.ndim == 3, (image.dtype, image.shape)  # policy.py:81
    st = clients[c]
    st.history.append(image)  # policy.py:82
    policy.history, policy.t = st.history, st.t
    obs = policy._observation()  # policy.py:65-77, unchanged
    st.t += 1  # policy.py:89
    return obs


def run_batch(reqs):
    """reqs: list of (conn, image, instruction), len <= max_batch."""
    t0 = time.time()
    rows = [build_row(c, img) for c, img, _ in reqs]
    instrs = [ins for _, _, ins in reqs]
    pad = args.max_batch - len(rows)
    rows += [rows[0]] * pad
    instrs += [instrs[0]] * pad
    obs = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs, axis=0), *rows)
    key_t = tuple(instrs)
    if key_t not in task_cache:
        task_cache[key_t] = policy.model.create_tasks(texts=list(instrs))
    policy.rng, key = jax.random.split(policy.rng)  # policy.py:83
    actions = policy.model.sample_actions(obs, task_cache[key_t], unnormalization_statistics=policy.action_stats, rng=key)
    actions = np.asarray(actions, dtype=np.float64)
    for i, (c, _, _) in enumerate(reqs):
        raw = actions[i].copy()  # policy.py:86
        env = raw.copy()
        env[:, 6] = octo_gripper_to_env(raw[:, 6])  # policy.py:87-88
        try:
            c.send({"raw": raw, "env": env})
        except (OSError, EOFError):
            drop(c)
    stats["n_queries"] += len(reqs)
    stats["n_batches"] += 1
    stats["t_batches"] += time.time() - t0
    stats["max_rows"] = max(stats["max_rows"], len(reqs))


def handle(c, acts):
    """Process one message from c; act requests are queued into acts."""
    try:
        msg = c.recv()
    except (EOFError, OSError):
        print("[server] client disconnected", flush=True)
        drop(c)
        return
    cmd = msg.get("cmd")
    if cmd == "act":
        acts.append((c, msg["image"], msg["instruction"]))
        return
    if cmd == "reset":
        clients[c] = ClientState()
        reply = {"ok": True}
    elif cmd == "info":
        reply = info
    elif cmd == "seed":
        policy.rng = jax.random.PRNGKey(int(msg["seed"]))
        reply = {"ok": True}
        print(f"[server] RNG re-seeded with {msg['seed']}", flush=True)
    elif cmd == "stats":
        reply = dict(stats, mean_ms_per_batch=1000 * stats["t_batches"] / max(stats["n_batches"], 1),
                     mean_rows_per_batch=stats["n_queries"] / max(stats["n_batches"], 1), n_clients=len(clients))
    elif cmd == "close":
        c.send({"ok": True})
        drop(c)
        return
    elif cmd == "shutdown":
        c.send({"ok": True})
        stop.set()
        return
    else:
        reply = {"error": f"unknown cmd {cmd!r}"}
    c.send(reply)


listener = Listener(("localhost", args.port), backlog=128, authkey=args.authkey.encode())  # [FX fix 4]
threading.Thread(target=accept_loop, args=(listener,), daemon=True).start()
print(f"[server] READY on localhost:{args.port}", flush=True)
while not stop.is_set():
    with lock:
        conns = list(clients)
    if not conns:
        time.sleep(0.02)
        continue
    acts = []
    for c in wait(conns, timeout=0.2):
        handle(c, acts)
    if acts:  # gather window: give the other clients a moment to send their requests too
        deadline = time.time() + args.gather_ms / 1000.0
        while len(acts) < args.max_batch and time.time() < deadline:
            with lock:
                pending = [c for c in clients if c not in {a[0] for a in acts}]
            if not pending:
                break
            for c in wait(pending, timeout=max(deadline - time.time(), 0)):
                handle(c, acts)
        for i in range(0, len(acts), args.max_batch):
            run_batch(acts[i:i + args.max_batch])
print(f"[server] served {stats['n_queries']} action queries in {stats['n_batches']} batches, "
      f"mean {1000 * stats['t_batches'] / max(stats['n_batches'], 1):.1f} ms/batch, "
      f"{stats['n_queries'] / max(stats['n_batches'], 1):.2f} rows/batch", flush=True)
listener.close()
