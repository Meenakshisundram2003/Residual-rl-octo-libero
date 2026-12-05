"""[OURS] Side-by-side clips: "Octo alone" (zero residual) | "Octo + residual", same held-out scene and seed (resfit env).

Same pipeline as eval_residual(.py/_fx.py): LiberoVecEnv workers (recording subclass, see worker/), batched Octo server re-seeded
per arm and seed, deterministic residual (Learner.act_eval); zero residual = plain Octo through the same path.
Seed rule (no looking at videos): per scene, candidate seeds = seeds 0..9 whose OFFICIAL 10-seed outcome (baseline AND residual)
equals the scene's majority, lowest first, then the other seeds 0..9 lowest first (marked official_match false). Both arms are
rolled out; the first seed whose RENDERED outcome equals the majority is kept. Replays are not deterministic, so every attempt
is logged in the manifest. If no seed matches, no mp4 is written (status "no_match").
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time

RES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RES)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

FFMPEG = "/scratch/mganapa3/envs/octo/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
FONT = "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"
EXPECTED = {(9, 14): (False, True), (9, 49): (False, True), (9, 6): (False, False), (4, 38): (False, True), (4, 40): (False, True),
            (4, 18): (False, False), (7, 3): (False, True), (7, 36): (True, False)}  # (baseline, residual), given by the user
CONTROL_HZ, STRIDE, FPS, HOLD_S = 20, 2, 10, 1.5  # every 2nd control step at 10 fps = real time


def official(task):
    """-> {scene: {"base": [10 flags], "res": [10 flags]}} from eval_final_10seeds (read only)."""
    out = {}
    for key, sub in (("res", "heldout"), ("base", "baseline_zero/heldout")):
        for s in range(10):
            p = os.path.join(RES, f"eval_final_10seeds/task{task}/{sub}/seed{s}/results.json")
            for e in json.load(open(p))["tasks"][str(task)]["episodes"]:
                out.setdefault(int(e["trial"]), {"base": [None] * 10, "res": [None] * 10})[key][s] = bool(e["success"])
    return out


def half_frames(npz):
    d = np.load(npz)
    return d["frames"], bool(d["success"]), int(d["steps"])


def compose(left, right, out_path):
    """left/right = (frames, success, steps). Writes an H.264 mp4 (<500 KB; crf raised until it fits)."""
    W, H, BAR, GAP = 256, 256, 24, 4
    font, small = ImageFont.truetype(FONT, 15), ImageFont.truetype(FONT, 13)
    idx = lambda f: sorted(set(list(range(0, len(f), STRIDE)) + [len(f) - 1]))
    iL, iR = idx(left[0]), idx(right[0])
    n = max(len(iL), len(iR)) + int(HOLD_S * FPS)

    def draw_half(canvas, x, name, arm, i_list, t):
        f, ok, steps = arm
        k = i_list[min(t, len(i_list) - 1)]
        img, dr = Image.fromarray(f[k]), ImageDraw.Draw(canvas)
        canvas.paste(img, (x, BAR))
        dr.rectangle([x, 0, x + W - 1, BAR - 1], fill=(30, 30, 30))
        dr.text((x + W // 2, BAR // 2), name, fill="white", font=font, anchor="mm")
        if t >= len(i_list) - 1:
            col, msg = ((0, 140, 60), f"SUCCESS  (step {steps})") if ok else ((190, 30, 30), f"FAIL  ({steps} steps)")
        else:
            col, msg = (60, 60, 60), f"step {k}"
        dr.rectangle([x, BAR + H, x + W - 1, 2 * BAR + H - 1], fill=col)
        dr.text((x + W // 2, BAR + H + BAR // 2), msg, fill="white", font=small, anchor="mm")

    raw = []
    for t in range(n):
        c = Image.new("RGB", (2 * W + GAP, H + 2 * BAR), "white")
        draw_half(c, 0, "Octo alone", left, iL, t)
        draw_half(c, W + GAP, "Octo + residual", right, iR, t)
        raw.append(np.asarray(c, np.uint8).tobytes())
    for crf in (24, 28, 32, 36):
        tmp = out_path + ".tmp.mp4"
        p = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * W + GAP}x{H + 2 * BAR}",
                            "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp], input=b"".join(raw), capture_output=True)
        assert p.returncode == 0, p.stderr.decode()
        if os.path.getsize(tmp) <= 500_000 or crf == 36:
            os.replace(tmp, out_path)
            return {"frames": n, "seconds": round(n / FPS, 1), "crf": crf, "kb": round(os.path.getsize(out_path) / 1000, 1)}


def write_manifest(out_dir, task, part):
    json.dump(part, open(os.path.join(out_dir, f"manifest_task{task}.json"), "w"), indent=1)
    lock = os.path.join(out_dir, ".manifest_lock")
    for _ in range(200):  # the three jobs may finish together
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            time.sleep(0.5)
    try:
        parts = [json.load(open(os.path.join(out_dir, f"manifest_task{t}.json"))) for t in (9, 7, 4)
                 if os.path.exists(os.path.join(out_dir, f"manifest_task{t}.json"))]
        m = {"note": "Octo alone = zero residual through the evaluation pipeline. Held-out scenes; seed rule in clip_tools/record_clips.py. "
                     "Rendered outcome must equal the 10-seed majority; n_tries = rendered attempts. Task 4 uses privileged drawer/cabinet "
                     "state (fx); ALL residuals use simulator object poses that Octo does not see.",
             "clips": [c for p in parts for c in p["clips"]]}
        tmp = os.path.join(out_dir, "manifest.json.tmp")
        json.dump(m, open(tmp, "w"), indent=1)
        os.replace(tmp, os.path.join(out_dir, "manifest.json"))
    finally:
        if os.path.isdir(lock):
            os.rmdir(lock)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--octo_port", type=int, required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--scenes", required=True, help="comma separated held-out scenes")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--fx", action="store_true", help="task 4: fx env / evaluator, 123-d privileged state")
    p.add_argument("--max_tries", type=int, default=10)
    a = p.parse_args()
    sys.path.insert(0, RES)
    if a.fx:
        import eval_residual_fx as er
        import vec_env_fx as ve
    else:
        import eval_residual as er
        import vec_env as ve
    ve.HERE = os.path.join(RES, "clip_tools", "worker")  # recording workers; log_dir is always given explicitly below
    scenes = [int(s) for s in a.scenes.split(",")]
    split = json.load(open(os.path.join(RES, "split.json")))["tasks"][str(a.task_id)]
    assert all(s in split["heldout"] for s in scenes), f"{scenes} not all held-out"
    off = official(a.task_id)
    maj = {}
    for s in scenes:
        maj[s] = (sum(off[s]["base"]) > 5, sum(off[s]["res"]) > 5)
        assert sum(off[s]["base"]) != 5 and sum(off[s]["res"]) != 5, f"scene {s}: tie, no majority"
        exp = EXPECTED.get((a.task_id, s))
        assert exp is None or exp == maj[s], f"scene {s}: majority {maj[s]} != expected {exp}"
    cand = {}
    for s in scenes:
        ok = [k for k in range(10) if (off[s]["base"][k], off[s]["res"][k]) == maj[s]]
        cand[s] = [(k, True) for k in ok] + [(k, False) for k in range(10) if k not in ok]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr, cfg, d = er.load_learner(a.ckpt, len(scenes), dev)
    assert d["split"]["heldout"] == split["heldout"] and d["split"]["train"] == split["train"], "checkpoint split != split.json"
    if a.fx:
        oc = d["obs_config"]
        assert oc["fixture_state"] and oc["state_dim"] == 123, oc
    scale = cfg.agent.actor.action_scale
    tmp_root = os.path.join(a.out_dir, f"tmp_task{a.task_id}")
    shutil.rmtree(tmp_root, ignore_errors=True)
    os.makedirs(a.out_dir, exist_ok=True)

    def rollout(arm, seed, todo):
        """One vec env for the scenes of this round -> {scene: (frames npz, success, steps)}, as the evaluation does per seed."""
        ve.seed_octo_server(a.octo_port, seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        fdir = os.path.join(tmp_root, f"{arm}_seed{seed}")
        os.environ["RESFIT_CLIP_DIR"] = fdir
        kw = {"fixture_state": True} if a.fx else {}
        env = ve.LiberoVecEnv(a.task_id, len(todo), a.octo_port, todo, seed=seed, autoreset=False, action_scale=scale,
                              log_dir=os.path.join(a.out_dir, "logs", "workers"), name=f"t{a.task_id}_{arm}_s{seed}", **kw)
        fn = lr.act_eval if arm == "residual" else (lambda o: torch.zeros(len(o["state"]), 7))
        eps = {e["trial"]: e for e in env.evaluate(todo, fn)}
        env.close()
        return {s: (os.path.join(fdir, f"scene{s}.npz"), eps[s]["success"], eps[s]["steps"]) for s in todo}

    entries = {s: {"task": a.task_id, "scene": s, "majority_outcome": {"baseline": maj[s][0], "residual": maj[s][1]},
                   "official_10seed_success_count": {"baseline": sum(off[s]["base"]), "residual": sum(off[s]["res"])},
                   "attempts": [], "status": "no_match"} for s in scenes}
    tries, done = {s: 0 for s in scenes}, set()
    for _ in range(a.max_tries):
        todo = [s for s in scenes if s not in done and tries[s] < len(cand[s])]
        if not todo:
            break
        groups = {}
        for s in todo:
            groups.setdefault(cand[s][tries[s]], []).append(s)
        for (seed, match), grp in sorted(groups.items()):
            t0 = time.time()
            base, res = rollout("baseline", seed, grp), rollout("residual", seed, grp)
            for s in grp:
                tries[s] += 1
                got = (base[s][1], res[s][1])
                ok = got == maj[s]
                entries[s]["attempts"].append({"seed": seed, "official_match": match, "rendered_baseline": got[0], "rendered_residual": got[1],
                                               "baseline_steps": base[s][2], "residual_steps": res[s][2], "kept": ok})
                print(f"[clip] task {a.task_id} scene {s} seed {seed} (try {tries[s]}): rendered base {got[0]} / res {got[1]}, "
                      f"majority {maj[s]} -> {'KEEP' if ok else 'next seed'} ({time.time() - t0:.0f}s)", flush=True)
                if ok:
                    done.add(s)
                    L, R = half_frames(base[s][0]), half_frames(res[s][0])
                    assert (L[1], R[1]) == got and (L[2], R[2]) == (base[s][2], res[s][2]), "recorded frames disagree with the episode results"
                    name = f"task{a.task_id}_scene{s}.mp4"
                    enc = compose(L, R, os.path.join(a.out_dir, name))
                    entries[s].update(status="ok", file=name, seed=seed, n_tries=tries[s], baseline_success=got[0], residual_success=got[1],
                                      baseline_steps=base[s][2], residual_steps=res[s][2], video=enc, fps=FPS, size="516x304")
                    print(f"[clip] wrote {name} {enc}", flush=True)
        shutil.rmtree(tmp_root, ignore_errors=True)
    for s in scenes:
        entries[s].setdefault("n_tries", tries[s])
    meta = {"created": datetime.datetime.now().isoformat(), "ckpt": os.path.abspath(a.ckpt), "global_step": d["global_step"], "fx": a.fx,
            "clips": [dict(entries[s], ckpt=os.path.abspath(a.ckpt), privileged_fixture_state=a.fx) for s in scenes]}
    write_manifest(a.out_dir, a.task_id, meta)
    print("[clip] manifest written; statuses:", {s: entries[s]["status"] for s in scenes})


if __name__ == "__main__":
    main()
