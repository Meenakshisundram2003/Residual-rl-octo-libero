"""Counterfactual replay: re-execute SAVED action sequences open-loop, in the original scene and in the same scene
with the distractor bowl removed, and write 2x2 comparison videos.

    rows    : original scene | distractor bowl removed
    columns : baseline actions (Octo) | residual actions (Octo + residual)

Pairs = (state, seed) where the saved baseline episode FAILED and the saved residual episode SUCCEEDED.
The 'original scene' replay is a determinism check: it must reproduce the saved outcome (fail / success).

    python replay_actions.py --task_id 4 --baseline_dir actions/task04_baseline --residual_dir actions/task04_residual \
        --out videos/replay_task04 --max_pairs 4
"""
import argparse
import glob
import os
import re

import imageio
import numpy as np
from libero.libero import benchmark

from residual_env import IMAGE_KEY, NUM_SETTLE, SETTLE_ACTION, _make_libero_env, _remove_distractor_bowl

p = argparse.ArgumentParser()
p.add_argument("--task_id", type=int, required=True)
p.add_argument("--baseline_dir", required=True)
p.add_argument("--residual_dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--max_pairs", type=int, default=4)
p.add_argument("--pairs", default=None, help="optional explicit list, e.g. 3:0,18:2 (state:seed)")
p.add_argument("--octo_port", default=None, help="ignored (lets run_with_server.sh launch this script)")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
init_states = benchmark.get_benchmark_dict()["libero_spatial"]().get_task_init_states(a.task_id)


def index(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*.npz")):
        m = re.search(r"state(\d+)_seed(\d+)_(success|fail)\.npz$", f)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = (f, m.group(3) == "success")
    return out


B, R = index(a.baseline_dir), index(a.residual_dir)
if a.pairs:
    keys = [tuple(int(x) for x in t.split(":")) for t in a.pairs.split(",")]
else:
    keys = [k for k in sorted(set(B) & set(R)) if not B[k][1] and R[k][1]][: a.max_pairs]
print(f"{len(B)} baseline / {len(R)} residual saved episodes; replaying {len(keys)} pairs: {keys}", flush=True)
if not keys:
    raise SystemExit("no (baseline fail, residual success) pairs found - save more episodes or pass --pairs")

env = _make_libero_env(a.task_id, 256)


def run(npz, remove):
    d = np.load(npz)
    s, sd = int(d["state_id"]), int(d["seed"])
    env.seed(sd)
    env.reset()
    obs = env.set_init_state(init_states[s])
    if remove:
        _remove_distractor_bowl(env)
    for _ in range(NUM_SETTLE):
        obs, _, _, _ = env.step(SETTLE_ACTION)
    frames, done = [np.ascontiguousarray(obs[IMAGE_KEY][::-1, ::-1])], False
    for act in d["actions"]:
        obs, _, done, _ = env.step(act)
        frames.append(np.ascontiguousarray(obs[IMAGE_KEY][::-1, ::-1]))
        if done:
            break
    return frames, bool(done)


try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None


def label(fr, text, ok):
    if Image is None:
        return fr
    im = Image.fromarray(fr); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, im.width, 18], fill=(0, 110, 0) if ok else (150, 0, 0))
    dr.text((5, 3), text, fill=(255, 255, 255))
    return np.asarray(im)


summary = []
for (s, sd) in keys:
    res = {}
    for who, idx in (("Baseline", B), ("Residual", R)):
        for remove in (False, True):
            res[(who, remove)] = run(idx[(s, sd)][0], remove)
    repro = (res[("Baseline", False)][1] is B[(s, sd)][1]) and (res[("Residual", False)][1] is R[(s, sd)][1])
    L = max(len(v[0]) for v in res.values())
    for k in res:
        f, ok = res[k]
        res[k] = (f + [f[-1]] * (L - len(f)), ok)
    gap_v = np.full((256, 16, 3), 255, np.uint8); gap_h = np.full((16, 528, 3), 255, np.uint8)
    out = []
    for t in range(L):
        row = []
        for remove, scene in ((False, "original scene"), (True, "bowl removed")):
            cells = []
            for who in ("Baseline", "Residual"):
                fr, ok = res[(who, remove)]
                cells.append(label(fr[t], f"{who} actions, {scene}: {'SUCCESS' if ok else 'FAIL'}", ok))
            row.append(np.concatenate([cells[0], gap_v, cells[1]], 1))
        out.append(np.concatenate([row[0], gap_h, row[1]], 0))
    path = os.path.join(a.out, f"replay_state{s:02d}_seed{sd}.mp4")
    imageio.mimsave(path, out, fps=20)
    line = (f"state {s:2d} seed {sd}: original scene -> baseline {'SUCCESS' if res[('Baseline', False)][1] else 'FAIL'}, "
            f"residual {'SUCCESS' if res[('Residual', False)][1] else 'FAIL'} | bowl removed -> baseline "
            f"{'SUCCESS' if res[('Baseline', True)][1] else 'FAIL'}, residual {'SUCCESS' if res[('Residual', True)][1] else 'FAIL'}"
            f" | determinism check: {'REPRODUCED' if repro else 'NOT reproduced (interpret with care)'}")
    print(line, flush=True); summary.append(line)
open(os.path.join(a.out, "replay_summary.txt"), "w").write("\n".join(summary) + "\n")
env.close()
print(f"-> {a.out}/", flush=True)
