"""Report figure for the K-sample baseline of g_eta (K=1 is GFP, K=2 averages two actor samples).

Reads the 12 runs in this folder (6 seeds x K in {1, 2}) and writes
report/figures/k_baseline_report.pdf:
  (a) success at the three evaluations, mean and 95% t-interval over seeds, seeds as dots;
  (b) final score (mean of the three evaluations) per seed, paired;
  (c) win rate of the filter over training (fraction of the batch with g_eta > 0.5).
Run: .venv/bin/python output/baseline_k_fast/report_figure.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

root = pathlib.Path(__file__).resolve().parent
out = root.parent.parent / "report" / "figures" / "k_baseline_report.pdf"
EVALS = (120_000, 135_000, 150_000)

runs = {1: {}, 2: {}}
for p in sorted(root.glob("*/log.json")):
    k = 2 if "__K2__" in p.parent.name else 1
    seed = int(p.parent.name.rsplit("seed", 1)[1])
    runs[k][seed] = json.loads(p.read_text())
seeds = sorted(runs[1])
assert seeds == sorted(runs[2]) and len(seeds) == 6, {k: sorted(v) for k, v in runs.items()}


def scores(k):
    return np.array([[{e["step"]: e["actor"]["normalized_score"] for e in runs[k][s]["evals"]}[st] for st in EVALS]
                     for s in seeds])


def curve(k, key):
    steps = [r["step"] for r in runs[k][seeds[0]]["train_metrics"] if key in r]
    vals = np.array([[r[key] for r in runs[k][s]["train_metrics"] if key in r] for s in seeds])
    return np.array(steps), vals


def ci(a):
    return stats.t.ppf(0.975, len(a) - 1) * a.std(0, ddof=1) / np.sqrt(len(a))


INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {1: "#9a9a9a", 2: "#257de0"}
LAB = {1: "$K=1$ (GFP)", 2: "$K=2$"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
})
fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.05), gridspec_kw=dict(width_ratios=[1.25, 0.8, 1.25]))
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=2.5, width=0.6)

# (a) success at each evaluation
ax = axes[0]
x = np.arange(len(EVALS))
w = 0.36
rng = np.random.default_rng(0)
for j, k in enumerate((1, 2)):
    a = scores(k)
    m, h = a.mean(0), ci(a)
    pos = x + (j - 0.5) * (w + 0.03)
    ax.bar(pos, m, w, color=COL[k], label=LAB[k], zorder=2)
    ax.errorbar(pos, m, yerr=[np.minimum(h, m), np.minimum(h, 100 - m)], fmt="none", ecolor=INK, elinewidth=0.8,
                capsize=2, zorder=4)
    for i in range(len(EVALS)):
        ax.scatter(pos[i] + rng.uniform(-0.08, 0.08, len(seeds)), a[:, i], s=6, color="white", edgecolor=INK,
                   linewidth=0.5, zorder=3)
ax.set_xticks(x, [f"{s // 1000}k" for s in EVALS])
ax.set_xlabel("gradient steps")
ax.set_ylabel("success rate (%)")
ax.set_ylim(0, 105)
ax.legend(frameon=False, loc="upper left", fontsize=7, handlelength=1.0, borderaxespad=0.1)
ax.set_title("(a) success during training", fontsize=8, loc="left", color=INK)

# (b) final score per seed, paired
ax = axes[1]
f1, f2 = scores(1).mean(1), scores(2).mean(1)
for a, b in zip(f1, f2):
    ax.plot([0, 1], [a, b], color="#bdbdbd", lw=0.8, zorder=2)
ax.scatter(np.zeros(len(f1)), f1, s=16, color=COL[1], edgecolor="white", linewidth=0.8, zorder=3)
ax.scatter(np.ones(len(f2)), f2, s=16, color=COL[2], edgecolor="white", linewidth=0.8, zorder=3)
d = f2 - f1
ax.text(0.5, 100, f"+{d.mean():.1f} points\n{(d > 0).sum()}/{len(d)} seeds", ha="center", va="top", fontsize=7,
        color=INK)
ax.set_xticks([0, 1], ["$K=1$", "$K=2$"])
ax.set_xlim(-0.35, 1.35)
ax.set_ylim(0, 105)
ax.set_ylabel("final success (%)")
ax.set_title("(b) final score per seed", fontsize=8, loc="left", color=INK)

# (c) win rate of the filter over training
ax = axes[2]
for k in (1, 2):
    st, v = curve(k, "actor/winrate")
    ax.fill_between(st / 1000, v.min(0), v.max(0), color=COL[k], alpha=0.2, lw=0, zorder=1)
    ax.plot(st / 1000, v.mean(0), color=COL[k], lw=1.5, zorder=2)
    ax.text(st[-1] / 1000 + 3, v.mean(0)[-1], f"$K={k}$", color=INK, fontsize=7, va="center")
ax.set_xlabel("gradient steps (k)")
ax.set_ylabel("dataset actions kept")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlim(0, 168)
ax.set_title("(c) win rate of the filter", fontsize=8, loc="left", color=INK)

fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(out)
print("wrote", out)
print("final", f1.mean().round(1), f2.mean().round(1), "diff", d.mean().round(1), "+-", ci(d).round(1))
