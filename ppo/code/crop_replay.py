"""Cut the 'bowl removed' parts out of the 2x2 replay videos (no simulation, runs on the login node).

    python crop_replay.py videos/replay_task04

For every replay_stateXX_seedY.mp4 writes:
    ..._bowl_removed_side_by_side.mp4   bottom row: baseline actions | residual actions, bowl removed
    ..._bowl_removed_residual.mp4       bottom-right panel only: residual actions, bowl removed
Each panel keeps its label bar (scene + outcome), so the modified scene stays visible in the clip."""
import glob
import os
import sys

import imageio

d = sys.argv[1] if len(sys.argv) > 1 else "videos/replay_task04"
files = sorted(f for f in glob.glob(os.path.join(d, "replay_state*_seed*.mp4")) if "bowl_removed" not in f)
if not files:
    raise SystemExit(f"no replay videos in {d}")
for f in files:
    fr = imageio.mimread(f, memtest=False)
    h, w = fr[0].shape[:2]                      # 528 x 528: 256 + 16 gap + 256
    top = (h - 16) // 2
    bottom = [x[top + 16:, :, :3] for x in fr]  # bottom row (bowl removed)
    right = [x[top + 16:, top + 16:, :3] for x in fr]
    base = f[:-4]
    imageio.mimsave(base + "_bowl_removed_side_by_side.mp4", bottom, fps=20, macro_block_size=8)
    imageio.mimsave(base + "_bowl_removed_residual.mp4", right, fps=20, macro_block_size=8)
    print("wrote", os.path.basename(base) + "_bowl_removed_{side_by_side,residual}.mp4")
s = os.path.join(d, "replay_summary.txt")
if os.path.exists(s):
    print("\nOutcomes (use a clip only if its 'bowl removed -> residual' says SUCCESS):")
    print(open(s).read())
