"""Raw-action GFP against latent-action GFP, on the axes of the authors' Fig. 4."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gfp_eta import plotting as P
from gfp_eta.analysis import short_name
from gfp_eta.fig4 import DELTA_COLS, _mark_published_eta, _published_lines


def _curve(ax, sub, col, color, ls, marker, label):
    a = sub.groupby("eta")[col].agg(["mean", "std", "count"]).reset_index()
    if a.empty:
        return
    ax.plot(a["eta"], a["mean"], ls=ls, marker=marker, color=color, lw=1.9, ms=5,
            mfc=color if ls == "-" else "white", label=label)
    if (a["count"] > 1).any():
        sd = a["std"].fillna(0)
        ax.fill_between(a["eta"], a["mean"] - sd, a["mean"] + sd, color=color,
                        alpha=0.10, lw=0)


def raw_vs_latent(runs: pd.DataFrame, tasks):
    """Per task: score vs constant eta, raw (solid) and latent (dashed)."""
    const = runs[(runs.eta_mode == "constant") & (runs.eta > 0)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 4.2), squeeze=False)
    for j, task in enumerate(tasks):
        ax = axes[0][j]
        sub = const[const.dataset == task]
        for space, ls, mk, tag in (("raw", "-", "o", "actions"), ("latent_vae", "--", "s", "latent")):
            s = sub[sub.action_space == space]
            _curve(ax, s, "actor_final", P.ROLE["actor"], ls, mk, rf"actor $\pi_\theta$ ({tag})")
            _curve(ax, s, "vabc_final", P.ROLE["vabc"], ls, mk, rf"VaBC $\pi_\omega$ ({tag})")
        _published_lines(ax, task)
        _mark_published_eta(ax, task)
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        P.finish(ax, title=f"{short_name(task)}: raw vs latent actions",
                 xlabel=r"temperature $\eta$", ylabel="success rate (%)" if j == 0 else "",
                 legend=False)
        ax.legend(fontsize=6.8, loc="best")
    fig.tight_layout()
    return fig


def thresholds_raw_vs_latent(runs: pd.DataFrame, tasks, deltas=(0.01, 0.5, 0.75)):
    """P(g > delta) vs eta: does the filter behave the same in the latent box?"""
    const = runs[(runs.eta_mode == "constant") & (runs.eta > 0)]
    colors = {d: P.ETA_CMAP(0.3 + 0.7 * i / max(len(deltas) - 1, 1)) for i, d in enumerate(deltas)}
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 3.8), squeeze=False)
    for j, task in enumerate(tasks):
        ax = axes[0][j]
        sub = const[const.dataset == task]
        for space, ls, tag in (("raw", "-", "actions"), ("latent_vae", "--", "latent")):
            s = sub[sub.action_space == space]
            for d in deltas:
                col = DELTA_COLS[d]
                if col in s and not s.empty:
                    a = s.groupby("eta")[col].mean()
                    ax.plot(a.index, a.values, ls=ls, marker="o", ms=3.5, lw=1.5,
                            color=colors[d], label=rf"$\delta={d:g}$ ({tag})")
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        P.finish(ax, title=rf"{short_name(task)}: $P(g_\eta>\delta)$",
                 xlabel=r"temperature $\eta$", legend=False)
        ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    return fig


def comparison_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per task and eta: raw and latent scores side by side, and the difference."""
    const = runs[(runs.eta_mode == "constant") & (runs.eta > 0)].copy()
    const["task"] = const.dataset.map(short_name)
    g = (const.groupby(["task", "eta", "action_space"])
         .agg(actor=("actor_final", "mean"), vabc=("vabc_final", "mean"),
              n=("actor_final", "size")).reset_index())
    wide = g.pivot_table(index=["task", "eta"], columns="action_space",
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
