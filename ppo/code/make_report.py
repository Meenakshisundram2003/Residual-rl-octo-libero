"""Collect everything for one task into a report folder (+ zip): results, comparison summary, plots, videos.

    python make_report.py --task 4 --run res_task04_a0.1_s0
    -> report_task04/  and  report_task04.zip

Uses whatever exists (missing pieces are skipped with a note):
  results/task04_baseline_heldout.csv, results/task04_<run>_heldout.csv        (final held-out comparison)
  results/midpoint/task04_baseline_heldout.csv, results/midpoint/task04_res_u*_heldout.csv  (midpoint)
  results/task04_baseline_train.csv, results/task04_<run>_train.csv            (training-scene comparison)
  runs/<run>/train_log.csv, runs/<run>/episodes.csv                           (learning curve)
  videos/task04_baseline_heldout/, videos/task04_<run>_heldout/                 (before/after pairs)
"""
import argparse
import csv
import glob
import math
import os
import re
import shutil

import numpy as np

BASE_C, RES_C = "#2a78d6", "#eb6834"  # validated categorical pair (blue = baseline, orange = residual)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

p = argparse.ArgumentParser()
p.add_argument("--task", type=int, required=True)
p.add_argument("--run", required=True, help="run folder name under runs/, e.g. res_task04_a0.1_s0")
p.add_argument("--out", default=None)
p.add_argument("--max_side_by_side", type=int, default=8)
p.add_argument("--split", default="heldout", choices=["heldout", "all"],
               help="heldout = 15 held-out scenes (fixed-scene runs); all = all 50 benchmark scenes (random-scene runs)")
a = p.parse_args()
T = f"{a.task:02d}"
SP = a.split
SCN = "held-out scenes" if SP == "heldout" else "all 50 benchmark scenes"
OUT = a.out or (f"report_task{T}" if SP == "heldout" else f"report_task{T}_{a.run}")
os.makedirs(OUT, exist_ok=True)
notes, md = [], []


def load(path):
    if not os.path.exists(path):
        return None
    return {(int(r["state_id"]), int(r["seed"])): int(r["success"]) for r in csv.DictReader(open(path))}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def compare(base, res, label):
    keys = sorted(set(base) & set(res))
    b = np.array([base[k] for k in keys]); r = np.array([res[k] for k in keys])
    states = sorted({k[0] for k in keys})
    by = {s: [(base[k], res[k]) for k in keys if k[0] == s] for s in states}
    rng = np.random.default_rng(0); g = []
    for _ in range(10000):
        pick = rng.choice(states, len(states))
        pr = [x for s in pick for x in by[s]]
        g.append(np.mean([x[1] for x in pr]) - np.mean([x[0] for x in pr]))
    lo, hi = np.percentile(g, [2.5, 97.5])
    row = dict(label=label, n=len(keys), n_states=len(states), base_k=int(b.sum()), res_k=int(r.sum()),
               base=b.mean(), res=r.mean(), gain=r.mean() - b.mean(), lo=lo, hi=hi,
               per_state={s: (sum(x[0] for x in by[s]), sum(x[1] for x in by[s]), len(by[s])) for s in states})
    return row


# ------------------------------------------------------------------ comparisons
rows = []
bh = load(f"results/task{T}_baseline_{SP}.csv")
rh = load(f"results/task{T}_{a.run}_{SP}.csv")
final = None
if bh and rh:
    final = compare(bh, rh, ("Held-out scenes" if SP == "heldout" else "All 50 benchmark scenes") + ", final checkpoint")
    rows.append(final)
else:
    notes.append(f"final CSVs not found: results/task{T}_baseline_{SP}.csv / results/task{T}_{a.run}_{SP}.csv")
mb = load(f"results/midpoint/task{T}_baseline_heldout.csv") if SP == "heldout" else None
for f in (sorted(glob.glob(f"results/midpoint/task{T}_res_u*_heldout.csv")) if SP == "heldout" else []):
    mr = load(f)
    if mb and mr:
        u = re.search(r"_u(\d+)_", f).group(1)
        rows.append(compare(mb, mr, f"Held-out scenes, midpoint (update {int(u)})"))
# diagnostics: results/task04_baseline_heldout_<tag>.csv + results/task04_<run>_heldout_<tag>.csv
for f in (sorted(glob.glob(f"results/task{T}_baseline_heldout_*.csv")) if SP == "heldout" else []):
    tag = os.path.basename(f)[len(f"task{T}_baseline_heldout_"):-4]
    dr = load(f"results/task{T}_{a.run}_heldout_{tag}.csv")
    if dr:
        rows.append(compare(load(f), dr, f"Diagnostic ({tag}), held-out scenes, final"))
bt = load(f"results/task{T}_baseline_train.csv") if SP == "heldout" else None
rt = load(f"results/task{T}_{a.run}_train.csv") if SP == "heldout" else None
if bt and rt:
    rows.append(compare(bt, rt, "Training scenes (seen during RL), final"))

md.append(f"# Task {a.task}: residual RL on frozen Octo, results\n")
md.append(f"Run: `{a.run}`\n")
md.append("| Comparison | Trials | Baseline | Residual | Gain (pts) | 95% CI (bootstrap over scenes) |")
md.append("|---|---|---|---|---|---|")
for r in rows:
    md.append(f"| {r['label']} | {r['n']} ({r['n_states']} scenes) | {r['base_k']}/{r['n']} = {100*r['base']:.1f}% | "
              f"{r['res_k']}/{r['n']} = {100*r['res']:.1f}% | {100*r['gain']:+.1f} | [{100*r['lo']:+.1f}, {100*r['hi']:+.1f}] |")
if final:
    md.append(f"\n## Per scene ({SCN}, final checkpoint), successes out of trials\n")
    md.append("| Scene | Baseline | Residual | Change |\n|---|---|---|---|")
    with open(os.path.join(OUT, f"per_state_{SP}_final.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["state_id", "baseline_successes", "residual_successes", "trials"])
        for s, (bk, rk, n) in final["per_state"].items():
            md.append(f"| {s} | {bk}/{n} | {rk}/{n} | {rk-bk:+d} |"); w.writerow([s, bk, rk, n])
    up = sum(1 for v in final["per_state"].values() if v[1] > v[0])
    dn = sum(1 for v in final["per_state"].values() if v[1] < v[0])
    md.append(f"\nImproved in {up} scenes, worse in {dn}, unchanged in {len(final['per_state'])-up-dn}.")

# ------------------------------------------------------------------ copy raw files
os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
for f in (glob.glob(f"results/task{T}_*.csv") + glob.glob(f"results/midpoint/task{T}_*.csv") +
          [f"runs/{a.run}/train_log.csv", f"runs/{a.run}/episodes.csv", f"runs/{a.run}/args.json"]):
    if os.path.exists(f):
        shutil.copy(f, os.path.join(OUT, "data", f.replace("/", "__")))

# ------------------------------------------------------------------ plots
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "#fcfcfb",
                         "axes.facecolor": "#fcfcfb"})

    # (1) learning curve
    ep = f"runs/{a.run}/episodes.csv"; tl = f"runs/{a.run}/train_log.csv"
    if os.path.exists(ep):
        succ = np.array([int(r[3]) for r in csv.reader(open(ep))])
        B = 500
        nb = len(succ) // B
        x = (np.arange(nb) + 1) * B
        y = succ[: nb * B].reshape(nb, B).mean(1) * 100
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.plot(x, y, color=RES_C, lw=2, label="Residual, training episodes (with exploration noise)"
                + ("" if SP == "heldout" else ", random layouts"))
        if bt:
            v = 100 * np.mean(list(bt.values()))
            ax.axhline(v, color=BASE_C, lw=2, ls=(0, (4, 3)), label=f"Baseline on training scenes ({v:.1f}%)")
        if bh:
            v = 100 * np.mean(list(bh.values()))
            ax.axhline(v, color=BASE_C, lw=2, ls=(0, (1, 2)), label=f"Baseline on {SCN} ({v:.1f}%)")
        # held-out evaluation points at the episode count of their update
        if os.path.exists(tl):
            log = [r for r in csv.DictReader(open(tl))]
            ep_at = {int(r["update"]): int(r["episodes"]) for r in log}
            pts = []
            for r in rows:
                m = re.search(r"update (\d+)", r["label"])
                if m and int(m.group(1)) in ep_at:
                    pts.append((ep_at[int(m.group(1))], 100 * r["res"]))
                elif r is final and log:
                    pts.append((int(log[-1]["episodes"]), 100 * r["res"]))
            if pts:
                px, py = zip(*sorted(pts))
                ax.plot(px, py, "o", ms=9, color=RES_C, mec="#fcfcfb", mew=2, label=f"Residual on {SCN} (eval)")
                for xx, yy in zip(px, py):
                    ax.annotate(f"{yy:.1f}%", (xx, yy), textcoords="offset points", xytext=(0, 9),
                                ha="center", va="bottom", color=INK, fontsize=10)
        ax.set_xlabel("Training episodes"); ax.set_ylabel("Success rate (%)")
        ax.set_ylim(0, 100)
        ax.set_title(f"Task {a.task}: learning curve", color=INK, loc="left", fontsize=13)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        fig.savefig(os.path.join(OUT, "fig1_learning_curve.png")); plt.close(fig)

    # (2) held-out summary bars with 95% CI
    hrows = [r for r in rows if r["label"].startswith("Held-out") or r["label"].startswith("All 50")]
    if hrows:
        hrows = sorted(hrows, key=lambda r: ("final" in r["label"], r["label"]))
        labels = ["Baseline"] + [("Final" if "final" in r["label"] else r["label"].split("(")[1].rstrip(")").capitalize())
                                 for r in hrows]
        ref = hrows[-1]
        vals = [100 * ref["base"]] + [100 * r["res"] for r in hrows]
        ks = [(ref["base_k"], ref["n"])] + [(r["res_k"], r["n"]) for r in hrows]
        cis = [wilson(k, n) for k, n in ks]
        err = np.array([[v - 100 * lo for v, (lo, hi) in zip(vals, cis)], [100 * hi - v for v, (lo, hi) in zip(vals, cis)]])
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        cols = [BASE_C] + [RES_C] * len(hrows)
        bars = ax.bar(range(len(vals)), vals, color=cols, width=0.6, yerr=err, capsize=4,
                      error_kw=dict(ecolor=INK2, lw=1.2))
        for i, (v, (k, n)) in enumerate(zip(vals, ks)):
            ax.text(i, 2, f"{v:.1f}%\n({k}/{n})", ha="center", va="bottom", color="#ffffff", fontsize=10)
        ax.set_xticks(range(len(vals)), ["Baseline\n(frozen Octo)"] + [f"Residual\n{l.lower()}" for l in labels[1:]])
        ax.set_ylim(0, 100); ax.set_ylabel(f"Success rate on {SCN} (%)")
        ax.set_title(f"Task {a.task}: success on {SCN} (95% CI)", color=INK, loc="left", fontsize=13)
        ax.grid(axis="x", visible=False)
        fig.savefig(os.path.join(OUT, "fig2_heldout_summary.png")); plt.close(fig)

    # (3) per-scene paired bars
    if final:
        items = sorted(final["per_state"].items(), key=lambda kv: kv[1][0])
        xs = np.arange(len(items)); wdt = 0.38
        fig, ax = plt.subplots(figsize=(max(9, 0.3 * len(items)), 4.2))
        n = items[0][1][2]
        ax.bar(xs - wdt / 2 - 0.01, [v[0] for _, v in items], wdt, color=BASE_C, label="Baseline (frozen Octo)")
        ax.bar(xs + wdt / 2 + 0.01, [v[1] for _, v in items], wdt, color=RES_C, label="Residual (final)")
        ax.set_xticks(xs, [str(s) for s, _ in items], fontsize=9 if len(items) <= 20 else 7)
        ax.set_xlabel(f"Scene (init state id, {SCN}), sorted by baseline success")
        ax.set_ylabel(f"Successes out of {n}"); ax.set_ylim(0, n + 0.5)
        ax.set_title(f"Task {a.task}: per-scene results ({SCN})", color=INK, loc="left", fontsize=13)
        ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9)
        ax.grid(axis="x", visible=False)
        fig.savefig(os.path.join(OUT, "fig3_per_scene.png")); plt.close(fig)
    md.append("\n## Figures\n- `fig1_learning_curve.png`\n- `fig2_heldout_summary.png`\n- `fig3_per_scene.png`")
except ImportError as e:
    notes.append(f"plots skipped ({e}); try running with the octo env's python")

# ------------------------------------------------------------------ videos: before/after pairs
vb, vr = f"videos/task{T}_baseline_{SP}", f"videos/task{T}_{a.run}_{SP}"
pairs = []
if final and os.path.isdir(vb) and os.path.isdir(vr):
    for (s, sd) in sorted(set(bh) & set(rh)):
        if bh[(s, sd)] == 0 and rh[(s, sd)] == 1:
            fb = os.path.join(vb, f"state{s:02d}_seed{sd}_fail.mp4")
            fr = os.path.join(vr, f"state{s:02d}_seed{sd}_success.mp4")
            if os.path.exists(fb) and os.path.exists(fr):
                pairs.append((s, sd, fb, fr))
    pd = os.path.join(OUT, "video_pairs"); os.makedirs(pd, exist_ok=True)
    for s, sd, fb, fr in pairs:
        shutil.copy(fb, os.path.join(pd, f"state{s:02d}_seed{sd}_A_baseline_fail.mp4"))
        shutil.copy(fr, os.path.join(pd, f"state{s:02d}_seed{sd}_B_residual_success.mp4"))
    md.append(f"\n## Before/after video pairs (baseline failed, residual succeeded; same scene and seed): {len(pairs)}\n")
    md.extend(f"- scene {s}, seed {sd}" for s, sd, _, _ in pairs)
    try:
        import imageio
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            Image = None
        sd_dir = os.path.join(OUT, "side_by_side"); os.makedirs(sd_dir, exist_ok=True)

        def label(fr, text):
            if Image is None:
                return fr
            im = Image.fromarray(fr); d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 18], fill=(0, 0, 0)); d.text((5, 3), text, fill=(255, 255, 255))
            return np.asarray(im)

        for s, sd, fb, fr in pairs[: a.max_side_by_side]:
            A = imageio.mimread(fb, memtest=False); Bf = imageio.mimread(fr, memtest=False)
            L = max(len(A), len(Bf))
            A += [A[-1]] * (L - len(A)); Bf += [Bf[-1]] * (L - len(Bf))
            gap = np.full((A[0].shape[0], 16, 3), 255, np.uint8)  # 256+16+256 = 528, divisible by 16
            frames = [np.concatenate([label(x[..., :3], "Baseline (Octo): FAIL"), gap,
                                      label(y[..., :3], "Octo + residual: SUCCESS")], 1) for x, y in zip(A, Bf)]
            imageio.mimsave(os.path.join(sd_dir, f"state{s:02d}_seed{sd}_side_by_side.mp4"), frames, fps=20)
        md.append(f"\nSide-by-side clips (first {min(len(pairs), a.max_side_by_side)}): `side_by_side/`")
    except Exception as e:  # noqa: BLE001
        notes.append(f"side-by-side videos skipped ({e})")
else:
    notes.append(f"no matching baseline/residual video folders ({vb}, {vr}); see make_pairs.py")
# include side-by-side clips made separately with make_pairs.py (videos/pairs_task{T}_<run>*)
for d in sorted(glob.glob(f"videos/pairs_task{T}_{a.run}*")):
    dst = os.path.join(OUT, "side_by_side_" + os.path.basename(d))
    shutil.copytree(d, dst, dirs_exist_ok=True)
    md.append(f"\nSide-by-side clips from `{d}` copied to `{os.path.basename(dst)}/`")

if notes:
    md.append("\n## Notes\n" + "\n".join(f"- {n}" for n in notes))
open(os.path.join(OUT, "summary.md"), "w").write("\n".join(md) + "\n")
shutil.make_archive(OUT, "zip", ".", OUT)
print("\n".join(md))
print(f"\n-> {OUT}/  and  {OUT}.zip  ({len(pairs)} video pairs)")
