from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

ARMS = dict(A="A: constant eta* = 1e-4 (GFP)", B="B: eta = 0 (no guidance, FQL structure)",
            C="C: logdecay 1e-1 to eta*, tau 5e4")
PAPER = "Paper, 1e6 steps (context only): GFP actor 75.7 ± 7.6, VaBC 5.8 ± 1.3, FQL 43.1 ± 10.5"


def load(save_dir, seeds=(0, 1), steps=300_000):
    from eta_quick import plan
    from gfp_eta.config import run_name

    runs = {}
    for arm, seed, rc, ec in plan(("A", "B", "C"), seeds, steps, save_dir):
        p = pathlib.Path(save_dir) / run_name(rc, ec) / "log.json"
        if p.exists():
            runs[(arm, seed)] = json.loads(p.read_text())
    return runs


def sep(n):
    return "|" + "|".join(["-" * 3] * n) + "|"


def table(runs):
    lines = ["| arm | seed | actor | VaBC | evals (actor) |", sep(5)]
    per = {}
    for arm in "ABC":
        seeds = sorted(s for a, s in runs if a == arm)
        for s in seeds:
            f = runs[(arm, s)]["final"]
            evs = [round(e["actor"]["normalized_score"], 1) for e in runs[(arm, s)]["evals"]]
            per[(arm, s)] = (f.get("actor_final"), f.get("vabc_final"))
            lines.append(f"| {arm} | {s} | {f.get('actor_final'):.1f} | {f.get('vabc_final'):.1f} | {evs} |")
        if seeds:
            a = [per[(arm, s)][0] for s in seeds]
            v = [per[(arm, s)][1] for s in seeds]
            lines.append(f"| **{arm}** | mean | **{np.mean(a):.1f}** | **{np.mean(v):.1f}** | |")
    return "\n".join(lines), per


def diffs(per):
    lines = ["| seed | C - A actor | C - A VaBC | B - A actor | B - A VaBC |", sep(5)]
    for s in sorted({s for _, s in per}):
        row = [str(s)]
        for arm in "CB":
            for k in (0, 1):
                if (arm, s) in per and ("A", s) in per:
                    row.append(f"{per[(arm, s)][k] - per[('A', s)][k]:+.1f}")
                else:
                    row.append("n/a")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def plot(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = dict(A="tab:blue", B="tab:gray", C="tab:red")
    for (arm, s), log in sorted(runs.items()):
        rows = log["train_metrics"]
        st = np.array([r["step"] for r in rows])
        ls = "solid" if s == 0 else "dashed"
        for ax, key in zip(axes, ("eta/eta", "actor/sharpness", "actor/ess")):
            y = np.array([r.get(key, np.nan) for r in rows], dtype=float)
            if key == "eta/eta":
                y = np.where(y > 0, y, np.nan)
            ax.plot(st, y, color=colors[arm], ls=ls, lw=1.2, label=f"{arm} seed {s}")
    axes[0].set_yscale("log")
    axes[0].set_title("eta(t)  (B: eta = 0, not drawn on a log axis)")
    axes[1].set_title("sharpness E|2g - 1|")
    axes[2].set_title("ESS fraction")
    for ax in axes:
        ax.set_xlabel("gradient step")
        ax.axvline(240_000, c="k", lw=0.5, ls="dotted")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(save_dir="output/eta_quick"):
    runs = load(save_dir)
    tab, per = table(runs)
    dif = diffs(per)
    plot(runs, pathlib.Path(save_dir) / "eta_sharpness_ess.png")
    seeds = sorted({s for _, s in per})
    sane = all(("A", s) in per and ("B", s) in per and per[("A", s)][0] > per[("B", s)][0] for s in seeds)
    c_wins = all(("A", s) in per and ("C", s) in per and per[("C", s)][0] > per[("A", s)][0] for s in seeds)
    text = "\n\n".join([
        "# eta quick test: cube-double-noisy-singletask-task2-v0, 3e5 steps",
        "Score = mean success (%) of the evaluations at 240k, 270k and 300k steps, 100 episodes each.",
        "Arms: " + "; ".join(ARMS.values()),
        tab,
        "Differences per seed:\n\n" + dif,
        f"Sanity check, A > B (actor) on every seed: **{sane}**. C > A (actor) on every seed: **{c_wins}**.",
        PAPER,
        "![eta, sharpness, ESS](eta_sharpness_ess.png)",
    ])
    (pathlib.Path(save_dir) / "report.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
