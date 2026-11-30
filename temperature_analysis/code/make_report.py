#!/usr/bin/env python3
"""Plots-first PDF report of the temperature experiment, from its run logs.

    python temperature_analysis/code/make_report.py [runs_dir] [report.pdf]

Defaults: the 8 runs in temperature_analysis/report/data/runs, written to
temperature_analysis/report/temperature_report.pdf. Needs no GPU.
"""
import pathlib, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from gfp_eta import analysis, plotting as P, variable_viz as V, exp_schedules as X
from gfp_eta.config import published_scores
P.style()
RUNS = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "report" / "data" / "runs")
OUT = sys.argv[2] if len(sys.argv) > 2 else str(HERE.parent / "report" / "temperature_report.pdf")
TASK = "D4RL/pen/human-v2"
logs = analysis.load_logs(RUNS)
runs, evals, metrics = analysis.runs_frame(logs), analysis.evals_frame(logs), analysis.metrics_frame(logs)
PUB = published_scores(TASK)
SHORT = {"const 1e-06": "baseline: η*", "5 eta* exp(-t/tau), tau=200000 x|cos wt|, w=0.00314": "(a) 5η*·exp(−t/τ)·|cos ωt|",
         "5 eta* exp(-t/tau), tau=200000": "(b) 5η*·exp(−t/τ)", "log-decay 0.1->1e-06, tau=100000": "(c) log-decay 0.1 → η*"}
for df in (runs, evals, metrics):
    df["eta_tag"] = df["eta_tag"].map(lambda t: SHORT.get(t, t))
ORDER = list(SHORT.values())
COL = {ORDER[0]: P.INK, ORDER[1]: P.CATEGORICAL[7], ORDER[2]: P.CATEGORICAL[6], ORDER[3]: P.CATEGORICAL[2]}

def page(pdf, fig, title):
    fig.suptitle(title, fontsize=11, y=1.0, fontweight="bold"); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

# late-training average: mean of the evaluations at 600k..1M (robustness view)
late = (evals[evals.step >= 600_000].groupby(["eta_tag", "seed", "policy"]).score.mean().unstack("policy").reset_index())

with PdfPages(OUT) as pdf:
    # 1 -- summary table
    fig, ax = plt.subplots(figsize=(14, 3.6)); ax.axis("off")
    rows = []
    for t in ORDER:
        r = runs[runs.eta_tag == t]; l = late[late.eta_tag == t]
        rows.append([t, len(r), " / ".join(f"{v:.1f}" for v in r.sort_values("seed").actor_final), f"{r.actor_final.mean():.1f}",
                     " / ".join(f"{v:.1f}" for v in r.sort_values("seed").vabc_final), f"{r.vabc_final.mean():.1f}",
                     f"{l.actor.mean():.1f}", f"{l.vabc.mean():.1f}"])
    rows.append(["paper (8 seeds, η*)", 8, "", f"{PUB['GFP actor (paper)'][0]:.1f} ± {PUB['GFP actor (paper)'][1]:.1f}", "",
                 f"{PUB['GFP VaBC (paper)'][0]:.1f} ± {PUB['GFP VaBC (paper)'][1]:.1f}", "", ""])
    tb = ax.table(cellText=rows, colLabels=["η(t)", "seeds", "actor\nseed 0 / 1", "actor\nmean", "VaBC\nseed 0 / 1", "VaBC\nmean",
                                             "actor, mean of\nevals 600k–1M", "VaBC, mean of\nevals 600k–1M"],
                  colWidths=[.24, .06, .12, .09, .12, .09, .14, .14], loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 2.0)
    page(pdf, fig, "Exp. 1 — pen-human, 10⁶ steps, authors' protocol except η(t). Baseline ≈ paper; (a) highest, (c) lowest — 2 seeds")
    # 2 -- schedules
    cfgs = X.schedule_configs(1e-6)
    fig = X.plot_schedules(cfgs, 1_000_000, 1e-6)
    fig.suptitle("Schedules: (a), (b) stay in the binary regime; only (c) starts soft", fontsize=11, y=1.07, fontweight="bold")
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    # 3 -- final scores
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, pol, key in ((axes[0], "actor", "GFP actor (paper)"), (axes[1], "vabc", "GFP VaBC (paper)")):
        for i, t in enumerate(ORDER):
            r = runs[runs.eta_tag == t]
            ax.scatter(r[f"{pol}_final"], [i] * len(r), s=45, color=COL[t], alpha=0.75)
            ax.plot([r[f"{pol}_final"].mean()] * 2, [i - .3, i + .3], color=COL[t], lw=3)
        m, s = PUB[key][:2]
        ax.axvspan(m - s, m + s, color=P.INK, alpha=.07, lw=0); ax.axvline(m, color=P.INK_MUTED, ls="--", lw=1)
        ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER)
        P.finish(ax, title=f"{'actor π_θ' if pol=='actor' else 'VaBC π_ω'}  (dots = seeds, bar = mean, band = paper ± std)",
                 xlabel="normalised score", legend=False)
    fig.tight_layout(); page(pdf, fig, "Final score: all within the paper's seed band; (a) best VaBC, (c) worst actor")
    # 4 -- paired differences
    fig = X.paired_differences(runs, TASK, PUB)
    page(pdf, fig, "Same seed vs baseline: (a) above on both seeds and both policies; (c) actor below on both")
    # 5 -- late-training average
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, pol in zip(axes, ("actor", "vabc")):
        for i, t in enumerate(ORDER):
            l = late[late.eta_tag == t]
            ax.scatter(l[pol], [i] * len(l), s=45, color=COL[t], alpha=.75)
            ax.plot([l[pol].mean()] * 2, [i - .3, i + .3], color=COL[t], lw=3)
        ax.set_yticks(range(len(ORDER))); ax.set_yticklabels(ORDER)
        P.finish(ax, title=f"{pol}: mean of the 5 evals at 600k–1M steps", xlabel="normalised score", legend=False)
    fig.tight_layout(); page(pdf, fig, "Average of the last 5 evaluations (less noisy, not the paper's metric): same ranking, (a) first")
    # 6 -- learning curves
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), sharey=True)
    for ax, pol in zip(axes, ("actor", "vabc")):
        for t in ORDER:
            d = evals[(evals.eta_tag == t) & (evals.policy == pol)]
            g = d.groupby("step").score
            ax.plot(g.mean().index, g.mean().values, color=COL[t], lw=1.8, label=t)
            ax.fill_between(g.min().index, g.min().values, g.max().values, color=COL[t], alpha=.12, lw=0)
        ax.axhline(PUB["GFP actor (paper)" if pol == "actor" else "GFP VaBC (paper)"][0], color=P.INK_MUTED, ls="--", lw=1)
        P.finish(ax, title=f"{pol}  (line = mean of 2 seeds, band = seed range, dashed = paper)", xlabel="training step",
                 ylabel="normalised score", legend=False)
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout(); page(pdf, fig, "Learning curves: evaluation noise (~±10) is larger than the gaps between schedules")
    # 7 -- the filter over training
    cols = [("eta/eta", "η used", True), ("actor/sharpness", "sharpness E|2g−1|", False),
            ("actor/ess", "n_eff: fraction of batch VaBC trains on", False), ("actor/winrate", "win rate P(ΔQ>0)", False),
            ("actor/guidance_above_01", "P(g > 0.01)", False), ("actor/guidance_above_75", "P(g > 0.75)", False),
            ("critic/q_mean", "critic Q (mean)", False), ("actor/distill_loss", "actor ↔ VaBC distillation loss", False)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.6)); axes = axes.ravel()
    for ax, (c, ttl, logy) in zip(axes, cols):
        for t in ORDER:
            d = metrics[metrics.eta_tag == t]
            if c not in d: continue
            g = d.groupby("step")[c].mean().rolling(10, min_periods=1).mean()
            ax.plot(g.index, g.values, color=COL[t], lw=1.3, label=t)
        if logy: ax.set_yscale("log")
        elif "guidance" in c or c in ("actor/sharpness", "actor/ess", "actor/winrate"): ax.set_ylim(-.02, 1.02)
        P.finish(ax, title=ttl, xlabel="step", legend=False)
    axes[0].legend(fontsize=6.5)
    fig.tight_layout(); page(pdf, fig, "Filter: binary for baseline/(a)/(b) throughout; VaBC trains on ~15% of each batch; critic identical")
    # 8 -- early phase zoom
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (c, ttl, logy) in zip(axes, [cols[0], cols[1], cols[2]]):
        for t in ORDER:
            d = metrics[(metrics.eta_tag == t) & (metrics.step <= 200_000)]
            g = d.groupby("step")[c].mean()
            ax.plot(g.index, g.values, color=COL[t], lw=1.4, label=t)
        if logy: ax.set_yscale("log")
        P.finish(ax, title=ttl, xlabel="step", legend=False)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); page(pdf, fig, "First 200k steps: (c) filters softly, then converges to the binary regime by ~150k")
print("wrote", OUT)
print(runs.groupby("eta_tag")[["actor_final", "vabc_final"]].agg(["mean", "std"]).round(1))
print(late.groupby("eta_tag")[["actor", "vabc"]].mean().round(1))
