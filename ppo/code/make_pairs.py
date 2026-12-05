"""Side-by-side clips for genuine pairs from any two evaluation runs (same scenes and seeds):
baseline FAILED and residual SUCCEEDED on the same (scene, seed). Live policy runs, not replays.

    python make_pairs.py --base results/task04_baseline_heldout_nodistractor.csv \
        --res results/task04_res_task04_a0.1_s0_heldout_nodistractor.csv \
        --base_vid videos/task04_baseline_heldout_nodistractor \
        --res_vid videos/task04_res_task04_a0.1_s0_heldout_nodistractor \
        --label "bowl removed" --out videos/pairs_task04_nodistractor
"""
import argparse
import csv
import os

import imageio
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--base", required=True); p.add_argument("--res", required=True)
p.add_argument("--base_vid", required=True); p.add_argument("--res_vid", required=True)
p.add_argument("--out", required=True); p.add_argument("--label", default="")
p.add_argument("--max", type=int, default=8)
a = p.parse_args()
load = lambda f: {(int(r["state_id"]), int(r["seed"])): int(r["success"]) for r in csv.DictReader(open(f))}  # noqa: E731
B, R = load(a.base), load(a.res)
cands = [k for k in sorted(set(B) & set(R)) if B[k] == 0 and R[k] == 1]
pairs = []
for s, sd in cands:
    fb = os.path.join(a.base_vid, f"state{s:02d}_seed{sd}_fail.mp4")
    fr = os.path.join(a.res_vid, f"state{s:02d}_seed{sd}_success.mp4")
    if os.path.exists(fb) and os.path.exists(fr):
        pairs.append((s, sd, fb, fr))
print(f"{len(cands)} (scene, seed) pairs with baseline FAIL -> residual SUCCESS; {len(pairs)} of them have both videos")
if not pairs:
    raise SystemExit("no pairs with videos - re-run the evaluations with more videos (VIDEOS=...)")
os.makedirs(a.out, exist_ok=True)
try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None


def label(fr, text, ok):
    if Image is None:
        return fr
    im = Image.fromarray(np.ascontiguousarray(fr[..., :3])); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 18], fill=(0, 110, 0) if ok else (150, 0, 0)); d.text((5, 3), text, fill=(255, 255, 255))
    return np.asarray(im)


suffix = f", {a.label}" if a.label else ""
for s, sd, fb, fr in pairs[: a.max]:
    A = imageio.mimread(fb, memtest=False); Bv = imageio.mimread(fr, memtest=False)
    L = max(len(A), len(Bv)); A += [A[-1]] * (L - len(A)); Bv += [Bv[-1]] * (L - len(Bv))
    gap = np.full((A[0].shape[0], 16, 3), 255, np.uint8)
    frames = [np.concatenate([label(x, f"Baseline (Octo){suffix}: FAIL", False), gap,
                              label(y, f"Octo + residual{suffix}: SUCCESS", True)], 1) for x, y in zip(A, Bv)]
    out = os.path.join(a.out, f"state{s:02d}_seed{sd}_side_by_side.mp4")
    imageio.mimsave(out, frames, fps=20)
    print("wrote", out)
