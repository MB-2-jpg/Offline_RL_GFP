r"""The authors' Fig. 4, rebuilt from run logs, and the variable temperatures on it.

Paper, Sec. 4.2: "performance scores across temperature values eta for our GFP
method (Actor pi_theta and VaBC pi_omega) compared to baselines (FQL, ReBRAC)"
and "probability that the guidance term g_eta is above different thresholds
delta as a function of temperature".

* `fig4_replica`      -- that figure, from the constant-eta runs. The FQL and
                         ReBRAC lines are the authors' own published scores
                         (`upstream/results/per_task`), as in the paper.
* `variable_on_fig4`  -- each variable temperature placed on the same axes at
                         its geometric-mean eta: is it above the constant curve
                         at the same average temperature?
* `ranking`           -- every run of one task, ranked, both policies.
* `eta_traces`        -- what each variable temperature actually did.
* `summary_table`     -- the numbers behind all of it.

Scores are OGBench success rates (%) averaged over the evaluations at 80, 90
and 100% of training (the authors' `is_final` protocol), then over seeds.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plotting as P
from .analysis import short_name
from .config import FIG4_DELTAS, paper_eta, published_scores

DELTA_COLS = {d: f"mean_actor/guidance_above_{int(round(d * 100)):02d}" for d in FIG4_DELTAS}
REF_STYLE = {  # the authors' published baselines, drawn as reference lines
    "FQL (paper)": dict(color=P.ROLE["fql"], ls="--"),
    "ReBRAC (paper)": dict(color=P.CATEGORICAL[2], ls=":"),
}
VAR_MARKER = {"anneal": "v", "oscillate": "D", "spread": "s",
              "target_ess": "P", "target_sharpness": "X",
              "relative_mass": "o", "policy_gap": "*", "policy_dispersion": "h"}


def _agg(df, col):
    return df.groupby("eta")[col].agg(["mean", "std", "count"]).reset_index()


def _published_lines(ax, task, labels=("FQL (paper)", "ReBRAC (paper)")):
    pub = published_scores(task)
    for lbl in labels:
        if lbl in pub:
            ax.axhline(pub[lbl][0], lw=1.3, label=lbl, **REF_STYLE[lbl])
    return pub


def _mark_published_eta(ax, task, pub=None):
    eta0 = paper_eta(task)
    if not eta0:
        return
    ax.axvline(eta0, color=P.GRID, lw=1.2, zorder=0)
    ax.text(eta0, 1.01, r"published $\eta^*$", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=7, color=P.INK_MUTED)
    if pub and "GFP actor (paper)" in pub:
        ax.scatter([eta0], [pub["GFP actor (paper)"][0]], marker="*", s=130,
                   color=P.ROLE["actor"], edgecolor=P.INK, lw=0.6, zorder=6,
                   label=r"GFP actor, paper (at $\eta^*$, $10^6$ steps)")


def _score_curve(ax, sub, col, color, label):
    a = _agg(sub, col)
    ax.plot(a["eta"], a["mean"], "o-", color=color, lw=2, ms=5, label=label)
    if (a["count"] > 1).any():
        sd = a["std"].fillna(0)
        ax.fill_between(a["eta"], a["mean"] - sd, a["mean"] + sd, color=color,
                        alpha=0.15, lw=0)


def fig4_replica(runs: pd.DataFrame, tasks):
    """Fig. 4: per task, (score vs eta) and (P(g > delta) vs eta)."""
    const = runs[(runs.eta_mode == "constant") & (runs.eta > 0)]
    fig, axes = plt.subplots(1, 2 * len(tasks), figsize=(5.0 * len(tasks) * 2, 3.9),
                             squeeze=False)
    delta_colors = {d: P.ETA_CMAP(0.25 + 0.75 * i / (len(FIG4_DELTAS) - 1))
                    for i, d in enumerate(FIG4_DELTAS)}
    for j, task in enumerate(tasks):
        sub = const[const.dataset == task]
        ax = axes[0][2 * j]
        if not sub.empty:
            _score_curve(ax, sub, "actor_final", P.ROLE["actor"], r"GFP actor $\pi_\theta$")
            if "vabc_final" in sub:
                _score_curve(ax, sub, "vabc_final", P.ROLE["vabc"], r"GFP VaBC $\pi_\omega$")
        pub = _published_lines(ax, task)
        _mark_published_eta(ax, task, pub)
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        P.finish(ax, title=f"({'ac'[j] if j < 2 else j}) {short_name(task)}: score",
                 xlabel=r"temperature $\eta$", ylabel="success rate (%)",
                 legend=False)
        ax.legend(fontsize=7, loc="best")

        ax = axes[0][2 * j + 1]
        for d, col in DELTA_COLS.items():
            if col in sub:
                a = _agg(sub, col)
                ax.plot(a["eta"], a["mean"], "o-", ms=4, lw=1.7,
                        color=delta_colors[d], label=rf"$\delta={d:.2f}$")
        _mark_published_eta(ax, task)
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        P.finish(ax, title=f"({'bd'[j] if j < 2 else j}) {short_name(task)}: "
                 r"$P(g_\eta>\delta)$", xlabel=r"temperature $\eta$",
                 ylabel=r"probability $g_\eta>\delta$", legend=False)
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig


def variable_on_fig4(runs: pd.DataFrame, tasks, policy="actor"):
    """Variable temperatures at their geometric-mean eta, on the constant curve."""
    col = f"{policy}_final"
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 4.2),
                             squeeze=False)
    for j, task in enumerate(tasks):
        ax = axes[0][j]
        sub = runs[runs.dataset == task]
        const = sub[(sub.eta_mode == "constant") & (sub.eta > 0)]
        if not const.empty:
            a = _agg(const, col)
            ax.plot(a["eta"], a["mean"], "-", color=P.INK_MUTED, lw=1.8,
                    label=r"constant $\eta$", zorder=1)
            ax.scatter(a["eta"], a["mean"], s=22, color=P.INK_MUTED, zorder=2)
        var = sub[sub.eta_mode != "constant"]
        if not var.empty and "geomean_eta" in var:
            g = (var.groupby(["eta_tag", "eta_mode"])
                 .agg(x=("geomean_eta", "mean"), y=(col, "mean"),
                      sd=(col, "std"), n=(col, "size")).reset_index())
            for r in g.itertuples():
                ax.errorbar(r.x, r.y, yerr=(r.sd if r.n > 1 else None), fmt="none",
                            ecolor=P.ROLE.get(r.eta_mode, P.INK), lw=1, zorder=3)
                c = P.ROLE.get(r.eta_mode, P.INK)
                reverse = r.eta_mode == "anneal" and r.eta_tag.startswith("anneal 1e-05")
                ax.scatter(r.x, r.y, s=60, marker=VAR_MARKER.get(r.eta_mode, "o"),
                           facecolor="white" if reverse else c,
                           edgecolor=c if reverse else "white",
                           lw=1.4 if reverse else 0.8, zorder=4, label=r.eta_tag)
        _published_lines(ax, task)
        _mark_published_eta(ax, task)
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        P.finish(ax, title=f"{short_name(task)}: {policy} score",
                 xlabel=r"$\eta$ (variable runs: geometric mean over training)",
                 ylabel="success rate (%)" if j == 0 else "", legend=False)
        ax.legend(fontsize=6.5, loc="best", ncol=2)
    fig.tight_layout()
    return fig


def ranking(runs: pd.DataFrame, task):
    """Every run of one task, ranked by the actor's score; both policies."""
    sub = runs[runs.dataset == task]
    g = (sub.groupby(["eta_tag", "eta_mode"])
         .agg(actor=("actor_final", "mean"), vabc=("vabc_final", "mean"),
              n=("actor_final", "size")).reset_index().sort_values("actor"))
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(g) + 1.4))
    y = np.arange(len(g))
    lo, hi = g[["actor", "vabc"]].min(axis=1), g[["actor", "vabc"]].max(axis=1)
    ax.hlines(y, lo, hi, color=P.GRID, lw=2)
    ax.scatter(g.actor, y, s=34, color=P.ROLE["actor"], zorder=3, label=r"actor $\pi_\theta$")
    ax.scatter(g.vabc, y, s=34, color=P.ROLE["vabc"], zorder=3, label=r"VaBC $\pi_\omega$")
    pub = published_scores(task)
    for lbl, st in REF_STYLE.items():
        if lbl in pub:
            ax.axvline(pub[lbl][0], lw=1.2, label=lbl, **st)
    ax.set_yticks(y)
    ax.set_yticklabels(g.eta_tag, fontsize=7.5)
    for t, m in zip(ax.get_yticklabels(), g.eta_mode):
        t.set_color(P.INK if m != "constant" else P.INK_MUTED)
    P.finish(ax, title=f"{short_name(task)}: all temperatures (variable in dark ink)",
             xlabel="success rate (%)", legend=False)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return fig


def eta_traces(metrics: pd.DataFrame, task):
    """eta(t), sharpness(t) and P(g > 0.75)(t) for each variable temperature."""
    sub = metrics[(metrics.dataset == task) & (metrics.eta_mode != "constant")]
    eta0 = paper_eta(task)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for tag, d in sub.groupby("eta_tag"):
        d = d.groupby("step").mean(numeric_only=True).reset_index()
        mode = sub[sub.eta_tag == tag].eta_mode.iloc[0]
        c = P.ROLE.get(mode, P.INK)
        ls = "--" if tag.startswith("anneal 1e-05") else "-"
        axes[0].plot(d.step, d["eta/eta"], color=c, ls=ls, lw=1.4, label=tag)
        if "actor/sharpness" in d:
            axes[1].plot(d.step, d["actor/sharpness"], color=c, ls=ls, lw=1.4)
        if "actor/guidance_above_75" in d:
            axes[2].plot(d.step, d["actor/guidance_above_75"], color=c, ls=ls, lw=1.4)
    if eta0:
        axes[0].axhline(eta0, color=P.INK_MUTED, ls=":", lw=1)
    axes[0].set_yscale("log")
    P.finish(axes[0], title=rf"{short_name(task)}: $\eta$ used", xlabel="step",
             ylabel=r"$\eta$", legend=False)
    axes[0].legend(fontsize=6.5)
    P.finish(axes[1], title=r"sharpness $E|2g-1|$", xlabel="step", legend=False)
    P.finish(axes[2], title=r"$P(g_\eta>0.75)$", xlabel="step", legend=False)
    fig.tight_layout()
    return fig


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per task and temperature: scores (mean, sd, n), regime, and the deltas."""
    cols = dict(actor=("actor_final", "mean"), actor_sd=("actor_final", "std"),
                vabc=("vabc_final", "mean"), vabc_sd=("vabc_final", "std"),
                n_seeds=("actor_final", "size"), geomean_eta=("geomean_eta", "mean"))
    for c, out in (("mean_actor/sharpness", "sharpness"), ("mean_actor/ess", "n_eff"),
                   (DELTA_COLS[0.75], "P(g>0.75)"), (DELTA_COLS[0.01], "P(g>0.01)")):
        if c in runs:
            cols[out] = (c, "mean")
    t = runs.groupby(["dataset", "eta_mode", "eta_tag"]).agg(**cols).reset_index()
    t.insert(0, "task", t.dataset.map(short_name))
    const = t[t.eta_mode == "constant"]
    best = const.groupby("dataset").actor.max()
    star = {}
    for ds in t.dataset.unique():
        e0 = paper_eta(ds)
        row = runs[(runs.dataset == ds) & (runs.eta_mode == "constant")
                   & np.isclose(runs.eta, e0 or -1, rtol=1e-6, atol=0)]
        star[ds] = row.actor_final.mean() if len(row) else np.nan
    t["vs_best_constant"] = t.actor - t.dataset.map(best)
    t["vs_published_eta"] = t.actor - t.dataset.map(star)
    return t.drop(columns="dataset").sort_values(["task", "eta_mode", "actor"],
                                                 ascending=[True, True, False])
