#!/usr/bin/env python3
"""Reproduce the off-policy side of the Team 7 report from saved evaluation files.

Regenerates, on CPU only (needs numpy + matplotlib; no simulator, no Octo, no GPU, no Slurm):
  * Table III   (head-to-head on the 15 held-out starts: Octo, PPO, off-policy, 95% bootstrap CIs)
  * Fig. 2(b)   (off-policy training curves with the held-out check every 10k steps)
  * Fig. 3      (per-start successes out of 10, sorted by Octo's success)
  * Fig. 4      (head-to-head bars; every bar is computed from files, none typed in)

Inputs
  --root      the off-policy results folder (octo_libero/residual on Sol), containing
                eval_final_10seeds/task{4,7,9}/baseline.json
                eval_final_10seeds/task{4,7,9}/heldout/seed{0..9}/results.json
                runs/{task4_fx_seed0,task7_seed0,task9_seed0}/{train_log.csv,eval_log.csv}
  --ppo-dir   the PPO results package (Team7_PPO_artifacts), containing
                code/split.json and results/task{04,07,09}/results__*_all.csv
  --out       where to write tables and figures (created if missing)

Method (same as the PPO package's scripts/common.py): the 95% CI of a gain is a percentile bootstrap over
start positions (10,000 resamples, numpy default_rng seed 0). Each start has the same number of runs, so the
mean over episodes equals the mean over per-start rates.

Run:  python reproduce_offpolicy.py --root <residual dir> --ppo-dir <Team7_PPO_artifacts> --out out/
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ORDER = [4, 9, 7]
NAME = {4: "top drawer", 9: "wooden cabinet", 7: "stove"}
# PPO run used in the report for each task (task 7 final config: alpha 0.05 + residual penalty 0.005)
PPO_RUN = {4: "res_task04_a0.1_s0_rand", 9: "res_task09_a0.1_s0_rand", 7: "res_task07_a0.05_s0_rand_pen"}
# off-policy run folder per task (task 4 is the "FX" variant whose state also includes the drawer slide)
RUN_DIR = {4: "task4_fx_seed0", 7: "task7_seed0", 9: "task9_seed0"}
BASE_C, PPO_C, OFF_C = "#2a78d6", "#eb6834", "#8c1d40"


# ----------------------------------------------------------------------------- loading
def load_offpolicy(eval_dir, t):
    """start index -> list of 0/1 over the 10 evaluation runs, from eval_final_10seeds/task{t}/heldout/seed*/results.json."""
    files = sorted((eval_dir / f"task{t}" / "heldout").glob("seed*/results.json"),
                   key=lambda p: int(p.parent.name[4:]))
    if not files:
        sys.exit(f"no results.json found under {eval_dir}/task{t}/heldout/seed*/")
    out = {}
    for f in files:
        for e in json.load(open(f))["tasks"][str(t)]["episodes"]:
            out.setdefault(int(e["trial"]), []).append(int(bool(e["success"])))
    return out


def load_octo_matched(eval_dir, t):
    """Octo (zero residual) on the held-out starts, from the same evaluation harness as the off-policy runs.
    Returns (start -> success rate, number of runs)."""
    b = json.load(open(eval_dir / f"task{t}" / "baseline.json"))["tasks"][str(t)]["heldout"]
    return {int(k): float(v) for k, v in b["per_scene_rate"].items()}, len(b["per_seed_successes"])


def load_ppo(ppo_dir, t, baseline=False):
    """start index -> list of 0/1, restricted to the held-out starts listed in code/split.json."""
    name = f"results__task{t:02d}_baseline_all.csv" if baseline else f"results__task{t:02d}_{PPO_RUN[t]}_all.csv"
    held = set(json.load(open(ppo_dir / "code" / "split.json"))["tasks"][str(t)]["heldout"])
    out = {}
    for r in csv.DictReader(open(ppo_dir / "results" / f"task{t:02d}" / name)):
        if int(r["state_id"]) in held:
            out.setdefault(int(r["state_id"]), []).append(int(r["success"]))
    return out


def rates(d):
    return {s: float(np.mean(v)) for s, v in d.items()}


# ----------------------------------------------------------------------------- statistics
def compare(a, b, n_boot=10000, seed=0):
    """a, b: start -> rate. Mean of each (%), gain b - a, and 95% percentile bootstrap CI over starts."""
    sts = sorted(set(a) & set(b))
    av, bv = np.array([a[s] for s in sts]), np.array([b[s] for s in sts])
    rng = np.random.default_rng(seed)
    g = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.choice(np.arange(len(sts)), len(sts))
        g[i] = bv[idx].mean() - av[idx].mean()
    lo, hi = np.percentile(g, [2.5, 97.5]) * 100
    return dict(n=len(sts), a=av.mean() * 100, b=bv.mean() * 100, gain=(bv.mean() - av.mean()) * 100, lo=lo, hi=hi)


# ----------------------------------------------------------------------------- table
def build_table(data):
    rows = []
    for t in ORDER:
        d = data[t]
        off_vs_octo = compare(d["octo"], d["off"])
        ppo_vs_octo = compare(d["ppo_octo"], d["ppo"])      # PPO gain over the PPO package's own matched Octo
        off_vs_ppo = compare(d["ppo"], d["off"])
        rows.append((t, d, off_vs_octo, ppo_vs_octo, off_vs_ppo))
    return rows


def write_table(rows, out):
    hdr = ["task", "n_starts", "octo_matched_offpolicy_eval", "off_policy", "off_policy_gain", "off_gain_lo", "off_gain_hi",
           "octo_matched_ppo_eval", "ppo", "ppo_gain", "ppo_gain_lo", "ppo_gain_hi",
           "off_minus_ppo", "off_minus_ppo_lo", "off_minus_ppo_hi"]
    lines = ["| Task | Octo (off-policy eval) | PPO | Off-policy | Off-policy gain over Octo | PPO gain over its own Octo | Off-policy - PPO |",
             "|---|---|---|---|---|---|---|"]
    with open(out / "table3_head2head.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for t, d, o, p, h in rows:
            w.writerow([t, o["n"], f"{o['a']:.1f}", f"{o['b']:.1f}", f"{o['gain']:+.1f}", f"{o['lo']:+.1f}", f"{o['hi']:+.1f}",
                        f"{p['a']:.1f}", f"{p['b']:.1f}", f"{p['gain']:+.1f}", f"{p['lo']:+.1f}", f"{p['hi']:+.1f}",
                        f"{h['gain']:+.1f}", f"{h['lo']:+.1f}", f"{h['hi']:+.1f}"])
            lines.append(f"| {t}: {NAME[t]} | {o['a']:.1f} | {p['b']:.1f} | {o['b']:.1f} | "
                         f"{o['gain']:+.1f} [{o['lo']:+.1f}, {o['hi']:+.1f}] | "
                         f"{p['gain']:+.1f} [{p['lo']:+.1f}, {p['hi']:+.1f}] (Octo {p['a']:.1f}) | "
                         f"{h['gain']:+.1f} [{h['lo']:+.1f}, {h['hi']:+.1f}] |")
    (out / "table3_head2head.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------- figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white"})
    return plt


def fig2b(data, runs_dir, out):
    plt = style()
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
    for ax, t in zip(axs, ORDER):
        rd = runs_dir / RUN_DIR[t]
        tr = list(csv.DictReader(open(rd / "train_log.csv")))
        ev = list(csv.DictReader(open(rd / "eval_log.csv")))
        ax.plot([float(r["global_step"]) / 1000 for r in tr], [float(r["train_success_last50"]) * 100 for r in tr],
                color=OFF_C, lw=1.8, label="training success (last 50 episodes, with noise)")
        ax.plot([float(r["global_step"]) / 1000 for r in ev], [float(r["heldout_success"]) * 100 for r in ev],
                color="#222", lw=1.0, marker="o", ms=3.5, label="held-out check (15 starts, 1 episode each)")
        ax.axhline(np.mean(list(data[t]["octo"].values())) * 100, color=BASE_C, ls="--", lw=1.6,
                   label="Octo baseline (held-out, 10 seeds)")
        ax.set_title(f"Task {t}: {NAME[t]}", fontsize=11, fontweight="bold", loc="left")
        ax.set_xlim(0, 300); ax.set_ylim(0, 105); ax.set_xlabel("Training steps (thousands)")
        ax.yaxis.grid(True, color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
    axs[0].set_ylabel("Success (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(out / "offpolicy_curves_regenerated.png", dpi=220, bbox_inches="tight")


def fig3(data, out):
    plt = style()
    fig, axs = plt.subplots(3, 1, figsize=(10.5, 5.4))
    for ax, t in zip(axs, ORDER):
        d = data[t]
        octo = {s: round(r * 10) for s, r in d["octo"].items()}
        off = {s: sum(v) for s, v in d["off"].items()}
        ppo = {s: round(r * 10) for s, r in d["ppo"].items()}
        starts = sorted(octo, key=lambda s: (octo[s], off[s], s))     # sorted by Octo, then off-policy, then start id
        x = np.arange(len(starts)); w = 0.27
        for k, (vals, col) in enumerate([(octo, BASE_C), (ppo, PPO_C), (off, OFF_C)]):
            ax.bar(x + (k - 1) * w, [vals[s] for s in starts], w, color=col)
        ax.set_xticks(x); ax.set_xticklabels(starts, fontsize=8)
        ax.set_ylim(0, 11.5); ax.set_yticks([0, 5, 10]); ax.set_ylabel("Successes\nout of 10", fontsize=9)
        ax.yaxis.grid(True, color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
        ax.set_title(f"Task {t}: {NAME[t]}", fontsize=11, fontweight="bold", loc="left")
    axs[-1].set_xlabel("Start position (sorted by baseline success)")
    from matplotlib.patches import Patch
    fig.legend([Patch(color=c) for c in (BASE_C, PPO_C, OFF_C)],
               ["Octo baseline", "PPO residual (ResiP-style)", "Off-policy residual (ResFiT-style)"],
               loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "per_start_3way_regenerated.png", dpi=200, bbox_inches="tight")


def fig4(rows, out):
    plt = style()
    labels = [f"Task {t}\n{NAME[t]}" for t, *_ in rows]
    series = [("Octo baseline", [o["a"] for _, _, o, _, _ in rows], BASE_C),
              ("PPO residual", [p["b"] for _, _, _, p, _ in rows], PPO_C),
              ("Off-policy residual", [o["b"] for _, _, o, _, _ in rows], OFF_C)]
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    x = np.arange(len(rows)); w = 0.26
    for i, (lab, vals, col) in enumerate(series):
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=col, label=lab)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("Success (%)", fontsize=9)
    ax.yaxis.grid(True, color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
    fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.55, 1.06))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"head2head_regenerated.{ext}", dpi=300, bbox_inches="tight")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="off-policy results folder (octo_libero/residual)")
    ap.add_argument("--ppo-dir", required=True, type=Path, help="PPO results package (Team7_PPO_artifacts)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--eval-dir", type=Path, help="default: <root>/eval_final_10seeds")
    ap.add_argument("--runs-dir", type=Path, help="default: <root>/runs")
    a = ap.parse_args()
    eval_dir = a.eval_dir or a.root / "eval_final_10seeds"
    runs_dir = a.runs_dir or a.root / "runs"
    a.out.mkdir(parents=True, exist_ok=True)

    data = {}
    for t in ORDER:
        off = load_offpolicy(eval_dir, t)
        octo, n_octo = load_octo_matched(eval_dir, t)
        ppo, ppo_octo = rates(load_ppo(a.ppo_dir, t)), rates(load_ppo(a.ppo_dir, t, baseline=True))
        runs = {len(v) for v in off.values()}
        if runs != {10} or n_octo != 10:
            print(f"WARNING task {t}: runs per start in off-policy eval {runs}, in Octo baseline {n_octo} (expected 10)")
        if not (set(off) == set(octo) == set(ppo)):
            print(f"WARNING task {t}: held-out start sets differ (off-policy {len(off)}, Octo {len(octo)}, PPO {len(ppo)})")
        # "off" keeps the 0/1 lists (Fig. 3 counts successes); "off_r" is the per-start rate that compare() takes
        data[t] = dict(off=off, off_r=rates(off), octo=octo, ppo=ppo, ppo_octo=ppo_octo)

    rows = []
    for t in ORDER:
        d = data[t]
        rows.append((t, d, compare(d["octo"], d["off_r"]), compare(d["ppo_octo"], d["ppo"]), compare(d["ppo"], d["off_r"])))

    print("Table III, 15 held-out starts per task, 10 runs each (%); gains with 95% bootstrap CI over starts\n")
    write_table(rows, a.out)

    print("\nLogged off-policy training time, summed over resume segments (elapsed_min restarts when a job resumes from a checkpoint;")
    print("Slurm totals incl. start-up are slightly higher):")
    for t in ORDER:
        rows_ = list(csv.DictReader(open(runs_dir / RUN_DIR[t] / "train_log.csv")))
        total, prev, segs = 0.0, None, 1
        for r in rows_:
            e = float(r["elapsed_min"])
            if prev is not None and e < prev:      # clock restarted: a new job resumed here
                total += prev; segs += 1
            prev = e
        total += prev
        print(f"  task {t}: {total / 60:.1f} h over {segs} segment(s), final step {int(float(rows_[-1]['global_step']))}")

    fig2b(data, runs_dir, a.out)
    fig3(data, a.out)
    fig4(rows, a.out)
    print(f"\nWrote table3_head2head.{{md,csv}}, offpolicy_curves_regenerated.png, per_start_3way_regenerated.png, "
          f"head2head_regenerated.{{pdf,png}} to {a.out}")


if __name__ == "__main__":
    main()
