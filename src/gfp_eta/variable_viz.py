r"""Figures for variable-temperature runs, with no constant-eta runs needed.

The constant-eta reference is the authors' own published result: GFP at their
tuned eta* (actor and VaBC), FQL and ReBRAC, 8 seeds at 1e6 steps
(`upstream/results/per_task`). Every figure takes one task.

* `scores`           final score per schedule, both policies, against those references
* `learning_curves`  score over training, per schedule
* `eta_traces`       what each schedule did: eta(t), and the filter it produced --
                     sharpness, the fraction of the batch VaBC trains on, and the
                     authors' P(g > delta) diagnostic over time
* `on_eta_axis`      each schedule at its geometric-mean eta, on the axes of Fig. 4
* `summary_table`    the numbers
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plotting as P
from .analysis import short_name
from .config import FIG4_DELTAS, paper_eta, published_scores

DELTA_COLS = {d: f"actor/guidance_above_{int(round(d * 100)):02d}" for d in FIG4_DELTAS}
REFS = (  # (label in published_scores, colour, linestyle)
    ("GFP actor (paper)", P.ROLE["actor"], "-"),
    ("GFP VaBC (paper)", P.ROLE["vabc"], "-"),
    ("FQL (paper)", P.ROLE["fql"], "--"),
    ("ReBRAC (paper)", P.CATEGORICAL[2], ":"),
)
MARKER = {"constant": "o", "ramp": "^", "anneal": "v", "oscillate": "D", "spread": "s", "target_ess": "P",
          "target_sharpness": "X", "relative_mass": "o", "policy_gap": "*",
          "policy_dispersion": "h"}


def _style(tag, mode):
    """Colour by family; the reversed anneal (a control) dashed and hollow;
    the constant-eta baseline in black; the ramp variants told apart."""
    if mode == "constant":
        return P.INK, "-", False
    if mode == "ramp":
        if "cos" in tag:
            return P.CATEGORICAL[7], "-", False
        if tag.startswith("log-decay"):
            return P.CATEGORICAL[2], "-", False
        return P.CATEGORICAL[6], "-", False
    reverse = mode == "anneal" and tag.startswith("anneal 1e-05")
    return P.ROLE.get(mode, P.INK), ("--" if reverse else "-"), reverse


def _select(df, task, include_constant):
    sub = df[df.dataset == task]
    return sub if include_constant else sub[sub.eta_mode != "constant"]


def _unit(task):
    return "success rate (%)" if "singletask" in task else "normalised score"


def _refs(ax, task, vertical=False, with_label=True):
    pub = published_scores(task)
    eta0 = paper_eta(task)
    for lbl, c, ls in REFS:
        if lbl in pub:
            m = pub[lbl][0]
            text = lbl.replace("(paper)", "(paper" + (f", $\\eta^*$={eta0:.0e})" if "GFP" in lbl else ")"))
            kw = dict(color=c, ls=ls, lw=1.2, alpha=0.8, label=text if with_label else None)
            (ax.axvline if vertical else ax.axhline)(m, **kw)
    return pub


def scores(runs: pd.DataFrame, task, include_constant=False):
    """Final score of each schedule (mean, and every seed), both policies."""
    sub = _select(runs, task, include_constant)
    g = (sub.groupby(["eta_tag", "eta_mode"])
         .agg(actor=("actor_final", "mean"), vabc=("vabc_final", "mean"))
         .reset_index().sort_values("actor"))
    fig, ax = plt.subplots(figsize=(8.2, 0.55 * len(g) + 1.9))
    y = np.arange(len(g))
    for i, r in enumerate(g.itertuples()):
        ax.hlines(i, min(r.actor, r.vabc), max(r.actor, r.vabc), color=P.GRID, lw=2.5, zorder=1)
        seeds = sub[sub.eta_tag == r.eta_tag]
        for col, c, dy in (("actor_final", P.ROLE["actor"], -0.12), ("vabc_final", P.ROLE["vabc"], 0.12)):
            if len(seeds) > 1:
                ax.scatter(seeds[col], np.full(len(seeds), i + dy), s=10, color=c, alpha=0.45, zorder=2)
    ax.scatter(g.actor, y - 0.12, s=55, color=P.ROLE["actor"], zorder=3, label=r"actor $\pi_\theta$ (this run)")
    ax.scatter(g.vabc, y + 0.12, s=55, color=P.ROLE["vabc"], marker="s", zorder=3, label=r"VaBC $\pi_\omega$ (this run)")
    _refs(ax, task, vertical=True)
    ax.set_yticks(y)
    ax.set_yticklabels(g.eta_tag, fontsize=8.5)
    ax.set_xlim(left=min(0, ax.get_xlim()[0]))
    P.finish(ax, title=f"{short_name(task)}: final score per temperature schedule",
             xlabel=_unit(task), legend=False)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    return fig


def learning_curves(evals: pd.DataFrame, task, include_constant=False):
    """Score over training for each schedule; mean over seeds."""
    sub = _select(evals, task, include_constant)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), sharey=True)
    for ax, policy, title in ((axes[0], "actor", r"actor $\pi_\theta$"),
                              (axes[1], "vabc", r"VaBC $\pi_\omega$")):
        d = sub[sub.policy == policy]
        for (tag, mode), grp in d.groupby(["eta_tag", "eta_mode"]):
            c, ls, _ = _style(tag, mode)
            m = grp.groupby("step").score.mean()
            ax.plot(m.index, m.values, ls=ls, marker=MARKER.get(mode, "o"), ms=4,
                    color=c, lw=1.6, label=tag)
        _refs(ax, task, with_label=(policy == "vabc"))
        P.finish(ax, title=f"{short_name(task)}: {title}", xlabel="training step",
                 ylabel=_unit(task) if policy == "actor" else "", legend=False)
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    refs = [(h, l) for h, l in zip(h1, l1) if l not in l0]
    axes[1].legend(h0 + [h for h, _ in refs], l0 + [l for _, l in refs], fontsize=7,
                   loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    return fig


def eta_traces(metrics: pd.DataFrame, task, deltas=(0.01, 0.5, 0.75), include_constant=False):
    """eta(t) and the filter it produced, per schedule (mean over seeds)."""
    sub = _select(metrics, task, include_constant)
    eta0 = paper_eta(task)
    panels = [("eta/eta", r"$\eta$ used", True),
              ("actor/sharpness", "sharpness $E|2g-1|$\n0 = no filter, 1 = hard mask", False),
              ("actor/ess", "$n_{\\rm eff}$\nfraction of the batch VaBC trains on", False),
              ("actor/winrate", "win rate $p=P(\\Delta Q>0)$", False)]
    panels += [(DELTA_COLS[d], f"$P(g_\\eta>{d:g})$\nthe authors' Fig. 4 diagnostic", False)
               for d in deltas]
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.3 * nrow), squeeze=False)
    axes = axes.ravel()
    for (tag, mode), grp in sub.groupby(["eta_tag", "eta_mode"]):
        c, ls, _ = _style(tag, mode)
        d = grp.groupby("step").mean(numeric_only=True)
        for ax, (col, _, _) in zip(axes, panels):
            if col in d:
                ax.plot(d.index, d[col], color=c, ls=ls, lw=1.4, label=tag)
    for ax, (col, title, logy) in zip(axes, panels):
        if logy:
            ax.set_yscale("log")
            if eta0:
                ax.axhline(eta0, color=P.INK_MUTED, ls=":", lw=1)
                ax.text(0.01, eta0, r" published $\eta^*$", transform=ax.get_yaxis_transform(),
                        fontsize=7, color=P.INK_MUTED, va="bottom")
        else:
            ax.set_ylim(-0.03, 1.03)
        P.finish(ax, title=title, xlabel="training step", legend=False)
    for ax in axes[len(panels):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    if len(panels) < len(axes):   # the legend gets the spare panel
        axes[len(panels)].legend(handles, labels, loc="center", fontsize=8.5,
                                 title="schedule", frameon=False)
    else:
        axes[0].legend(fontsize=6.5, loc="best")
    fig.suptitle(f"{short_name(task)}: what each temperature schedule did", y=1.01)
    fig.tight_layout()
    return fig


def on_eta_axis(runs: pd.DataFrame, task, include_constant=False):
    """Each schedule at its geometric-mean eta: the axes of the authors' Fig. 4."""
    sub = _select(runs, task, include_constant)
    eta0 = paper_eta(task)
    pub = published_scores(task)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0), sharey=True)
    for ax, policy, pubkey in ((axes[0], "actor", "GFP actor (paper)"),
                               (axes[1], "vabc", "GFP VaBC (paper)")):
        g = (sub.groupby(["eta_tag", "eta_mode"])
             .agg(x=("geomean_eta", "mean"), y=(f"{policy}_final", "mean"),
                  sd=(f"{policy}_final", "std"), n=(f"{policy}_final", "size")).reset_index())
        for r in g.itertuples():
            c, _, hollow = _style(r.eta_tag, r.eta_mode)
            if r.n > 1:
                ax.errorbar(r.x, r.y, yerr=r.sd, fmt="none", ecolor=c, lw=1)
            ax.scatter(r.x, r.y, s=70, marker=MARKER.get(r.eta_mode, "o"),
                       facecolor="white" if hollow else c, edgecolor=c if hollow else "white",
                       lw=1.4 if hollow else 0.8, zorder=3, label=r.eta_tag)
        if pubkey in pub and eta0:
            ax.errorbar(eta0, pub[pubkey][0], yerr=pub[pubkey][1], fmt="*", ms=13,
                        color=P.INK, label=f"paper: constant $\\eta^*$={eta0:.0e} (8 seeds)")
        ax.set_xscale("log")
        P.finish(ax, title=f"{short_name(task)}: {policy}",
                 xlabel=r"$\eta$  (schedules: geometric mean over training)",
                 ylabel=_unit(task) if policy == "actor" else "", legend=False)
    axes[1].legend(fontsize=6.8, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    return fig


def summary_table(runs: pd.DataFrame, task, include_constant=False) -> pd.DataFrame:
    sub = _select(runs, task, include_constant)
    cols = dict(actor=("actor_final", "mean"), actor_sd=("actor_final", "std"),
                vabc=("vabc_final", "mean"), vabc_sd=("vabc_final", "std"),
                seeds=("actor_final", "size"), geomean_eta=("geomean_eta", "mean"))
    for c, out in (("mean_actor/sharpness", "sharpness"), ("mean_actor/ess", "n_eff"),
                   ("mean_actor/guidance_above_75", "P(g>0.75)"),
                   ("mean_actor/winrate", "winrate")):
        if c in sub:
            cols[out] = (c, "mean")
    t = sub.groupby(["eta_mode", "eta_tag"]).agg(**cols).reset_index()
    pub = published_scores(task)
    if "GFP actor (paper)" in pub:
        t["actor_vs_paper"] = t.actor - pub["GFP actor (paper)"][0]
    if "GFP VaBC (paper)" in pub:
        t["vabc_vs_paper"] = t.vabc - pub["GFP VaBC (paper)"][0]
    return t.sort_values("actor", ascending=False)
