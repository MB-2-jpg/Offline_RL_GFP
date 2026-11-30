#!/usr/bin/env python3
"""Plots-first PDF report of the latent flow matching experiment, from its results.

    python latent_flow_matching/code/make_report.py [data_dir] [report.pdf]

Defaults: latent_flow_matching/results/data -> latent_flow_matching/results/latent_report.pdf.
Needs no GPU.
"""
import pathlib
import sys, json, ast, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from gfp_eta import plotting as P
P.style()
D = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "results" / "data")
OUT = sys.argv[2] if len(sys.argv) > 2 else str(HERE.parent / "results" / "latent_report.pdf")
log = json.load(open(f"{D}/runs/cube-double-play-singletask-task2-v0__fig4_paper__const_eta0.01__seed0/log.json"))
scores = pd.read_csv(f"{D}/tables/exp2_scores.csv"); off = pd.read_csv(f"{D}/tables/exp2_off_support.csv")
PUB = {"actor": (53.3, 8.9), "vabc": (1.8, 1.0), "rebrac": (16.2, 5.0)}

def page(pdf, fig, title, y=1.0):
    fig.suptitle(title, fontsize=11, fontweight="bold", y=y); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
def image_page(pdf, path, title, w=14):
    im = mpimg.imread(path); h = w * im.shape[0] / im.shape[1]
    fig, ax = plt.subplots(figsize=(w, h)); ax.imshow(im); ax.axis("off"); page(pdf, fig, title)

with PdfPages(OUT) as pdf:
    # 1 summary
    fig, ax = plt.subplots(figsize=(13, 3.4)); ax.axis("off")
    def fmt(e):
        try: return " / ".join(f"{v:.1f}" for v in ast.literal_eval(e))
        except Exception: return e
    rows = [[r.policy, f"{r.score:.1f}", fmt(r.evals)] for r in scores.itertuples()]
    tb = ax.table(cellText=rows, colLabels=["policy", "success rate (%)", "evaluations (100 episodes each) / paper ± std"],
                  colWidths=[.45, .15, .4], loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.8)
    page(pdf, fig, "Exp. 2 — cube-double-play task 2, seed 0. Pretraining ≈ authors; latent flow 2.7% vs VaBC 1.0% (within noise)")
    # 2 pretraining learning curve
    ev = pd.DataFrame([dict(step=e["step"], actor=e["actor"]["normalized_score"], vabc=e["vabc"]["normalized_score"]) for e in log["evals"]])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(ev.step, ev.actor, "o-", color=P.ROLE["actor"], lw=2, label="GFP actor (here)")
    ax.plot(ev.step, ev.vabc, "s-", color=P.ROLE["vabc"], lw=2, label="GFP VaBC (here)")
    for k, c in (("actor", P.ROLE["actor"]), ("vabc", P.ROLE["vabc"])):
        m, s = PUB[k]; ax.axhspan(m - s, m + s, color=c, alpha=.1, lw=0); ax.axhline(m, color=c, ls="--", lw=1, label=f"{k} (paper, 8 seeds)")
    ax.axvspan(8e5, 1e6, color=P.INK, alpha=.04, lw=0)
    P.finish(ax, title="final = mean of the evals at 80/90/100% (shaded)", xlabel="training step", ylabel="success rate (%)", legend=False)
    ax.legend(fontsize=8, loc="center right")
    page(pdf, fig, "Pretraining reproduces the authors: actor rises late (0% at 100k → 57% at 1M), VaBC stays ≈ 0")
    # 3 filter during pretraining
    tm = pd.DataFrame(log["train_metrics"])
    cols = [("actor/sharpness", "sharpness (0 soft, 1 binary)"), ("actor/ess", "n_eff: batch fraction VaBC trains on"),
            ("actor/winrate", "win rate P(ΔQ>0)"), ("critic/q_mean", "critic Q")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    for ax, (c, t) in zip(axes, cols):
        if c in tm:
            ax.plot(tm.step, tm[c].rolling(5, min_periods=1).mean(), color=P.INK, lw=1.4)
        if c != "critic/q_mean": ax.set_ylim(-.02, 1.02)
        P.finish(ax, title=t, xlabel="step", legend=False)
    fig.tight_layout(); page(pdf, fig, "Filter at η* = 0.01: soft (sharpness ≈ 0.25), VaBC imitates ≈ 87% of each batch", y=1.08)
    # 4 dataset evidence
    image_page(pdf, f"{D}/figures/exp2_bimodal_states.png", "The data: at 5.4% of revisited states, two groups of actions with an empty middle (Gaussian: 1.1%)")
    # 5 VAE tests
    image_page(pdf, f"{D}/figures/exp2_vae_tests.png", "VAE: reconstruction excellent (R² 0.98) but the ±x1 prior did NOT separate good/bad (label acc. 0.69 vs 0.65 by chance)")
    # 6 scores
    fig, ax = plt.subplots(figsize=(10, 3.6))
    pol = scores.iloc[:4]
    colors = [P.ROLE["actor"], P.ROLE["vabc"], P.CATEGORICAL[2], P.CATEGORICAL[6]]
    for i, (r, c) in enumerate(zip(pol.itertuples(), colors)):
        e = ast.literal_eval(r.evals); ax.barh(i, r.score, color=c, alpha=.8, height=.6)
        ax.scatter(e, [i] * len(e), color=P.INK, s=14, zorder=3); ax.text(r.score + .6, i, f"{r.score:.1f}", va="center", fontsize=8)
    for k, c in (("actor", P.ROLE["actor"]), ("vabc", P.ROLE["vabc"])):
        ax.axvline(PUB[k][0], color=c, ls="--", lw=1)
    ax.set_yticks(range(4)); ax.set_yticklabels(["GFP actor", "GFP VaBC (raw flow)", "latent flow (new)", "prior mode +x1 (new)"])
    P.finish(ax, title="bars = mean, dots = the 3 evaluations, dashed = paper", xlabel="success rate (%)", legend=False)
    page(pdf, fig, "Scores: latent flow 2.7% ≈ VaBC 1.0%; prior-mode decoding 0%; the actor alone solves the task")
    # 7 bias metric
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.barh(range(len(off)), off.policy_rate * 100, color=[P.ROLE["vabc"], P.CATEGORICAL[2], P.CATEGORICAL[6], P.ROLE["actor"]], alpha=.8)
    ax.axvline(off.data_rate.iloc[0] * 100, color=P.INK, ls="--", lw=1.2, label="the dataset's own action")
    ax.set_yticks(range(len(off))); ax.set_yticklabels(off.policy)
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    P.finish(ax, title="share of sampled actions off the demonstrated support, at bimodal states", xlabel="%", legend=False); ax.legend(fontsize=8)
    page(pdf, fig, "Off-support: every policy ≤ the data's own rate — no policy lands mostly between the groups")
    # 8 samples
    image_page(pdf, f"{D}/figures/exp2_samples_at_bimodal_states.png", "At bimodal states all policies pick ONE group (or the dense region): mode dropping, not averaging")
print("wrote", OUT)
