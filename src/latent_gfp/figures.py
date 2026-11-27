"""Raw-action GFP against latent-action GFP, schedule by schedule (variable eta)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gfp_eta import plotting as P
from gfp_eta.analysis import short_name
from gfp_eta.variable_viz import _refs

SPACES = (("raw", "raw actions", "o", True), ("latent_vae", "latent box", "s", False))
DY = {"raw": -0.13, "latent_vae": 0.13}   # so equal scores never hide each other


def raw_vs_latent(runs: pd.DataFrame, task):
    """Per schedule: final score with raw actions and in the latent box, both policies."""
    sub = runs[(runs.dataset == task) & (runs.eta_mode != "constant")]
    g = (sub.groupby(["eta_tag", "action_space"])
         .agg(actor=("actor_final", "mean"), vabc=("vabc_final", "mean")).reset_index())
    order = (g[g.action_space == "raw"].sort_values("actor").eta_tag.tolist()
             + sorted(set(g.eta_tag) - set(g[g.action_space == "raw"].eta_tag)))
    y = {t: i for i, t in enumerate(order)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(order) + 2.0), sharey=True)
    for ax, policy, color, title in ((axes[0], "actor", P.ROLE["actor"], r"actor $\pi_\theta$"),
                                     (axes[1], "vabc", P.ROLE["vabc"], r"VaBC $\pi_\omega$")):
        w = g.pivot(index="eta_tag", columns="action_space", values=policy)
        for tag, row in w.iterrows():
            vals = [row.get(s) for s, *_ in SPACES if s in row and pd.notna(row.get(s))]
            if len(vals) == 2:
                ax.plot([row["raw"], row["latent_vae"]],
                        [y[tag] + DY["raw"], y[tag] + DY["latent_vae"]],
                        color=P.GRID, lw=2.5, zorder=1)
        for space, label, marker, filled in SPACES:
            d = g[g.action_space == space]
            ax.scatter(d[policy], [y[t] + DY[space] for t in d.eta_tag], s=60, marker=marker, zorder=3,
                       facecolor=color if filled else "white", edgecolor=color, lw=1.6,
                       label=label)
        _refs(ax, task, vertical=True)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=8.5)
        P.finish(ax, title=f"{short_name(task)}: {title}",
                 xlabel="success rate (%)", legend=False)
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    return fig


def filter_raw_vs_latent(metrics: pd.DataFrame, task,
                         cols=(("actor/sharpness", "sharpness"),
                               ("actor/guidance_above_75", r"$P(g_\eta>0.75)$"),
                               ("actor/winrate", r"win rate $p$"))):
    """Does the same schedule produce the same filter in the latent box?"""
    sub = metrics[(metrics.dataset == task) & (metrics.eta_mode != "constant")]
    tags = sorted(sub.eta_tag.unique())
    fig, axes = plt.subplots(len(cols), len(tags), figsize=(2.9 * len(tags), 2.5 * len(cols)),
                             squeeze=False, sharex=True, sharey=True)
    for j, tag in enumerate(tags):
        for space, label, _, filled in SPACES:
            d = sub[(sub.eta_tag == tag) & (sub.action_space == space)]
            d = d.groupby("step").mean(numeric_only=True)
            for i, (col, _) in enumerate(cols):
                if col in d:
                    axes[i][j].plot(d.index, d[col], color=P.INK if filled else P.CATEGORICAL[2],
                                    ls="-" if filled else "--", lw=1.4, label=label)
        axes[0][j].set_title(tag, fontsize=8.5)
    for i, (_, name) in enumerate(cols):
        axes[i][0].set_ylabel(name)
        for ax in axes[i]:
            ax.set_ylim(-0.03, 1.03)
    for ax in axes[-1]:
        ax.set_xlabel("training step")
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.suptitle(f"{short_name(task)}: the filter each schedule produced, raw vs latent", y=1.01)
    fig.tight_layout()
    return fig


def comparison_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per task and schedule: raw and latent scores side by side, and the difference."""
    sub = runs[runs.eta_mode != "constant"].copy()
    sub["task"] = sub.dataset.map(short_name)
    g = (sub.groupby(["task", "eta_tag", "action_space"])
         .agg(actor=("actor_final", "mean"), vabc=("vabc_final", "mean"),
              n=("actor_final", "size")).reset_index())
    wide = g.pivot_table(index=["task", "eta_tag"], columns="action_space",
                         values=["actor", "vabc", "n"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    for p in ("actor", "vabc"):
        if f"{p}_raw" in wide and f"{p}_latent_vae" in wide:
            wide[f"{p}_latent_minus_raw"] = wide[f"{p}_latent_vae"] - wide[f"{p}_raw"]
    return wide


def vae_table(logs) -> pd.DataFrame:
    """The latent space of each (task, seed): how well it reconstructs, fills the box."""
    rows, seen = [], set()
    for log in logs:
        sp = log.get("action_space") or {}
        if sp.get("kind") != "latent_vae":
            continue
        key = (log["run_config"]["dataset_id"], log["run_config"]["seed"])
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(task=short_name(key[0]), seed=key[1],
                         **{k: sp.get(k) for k in ("latent_dim", "steps", "box",
                                                   "recon_mse_at_mean", "kl_final",
                                                   "frac_coords_outside_box",
                                                   "frac_latent_clipped")}))
    return pd.DataFrame(rows)
