r"""Experiment 1: decaying guidance temperatures against the authors' constant eta*.

    baseline  eta(t) = eta*                                   (the authors)
    (a)       eta(t) = 5 eta* exp(-t/tau) |cos(omega t)|,  omega >> 1/tau
    (b)       eta(t) = 5 eta* exp(-t/tau)
    (c)       eta(t) = eta* (eta0/eta*)^exp(-t/tau_c)         (extra, see below)

A *smaller* eta is a *sharper* filter (g = sigmoid(lam dQ / eta)), so (a) and
(b) start slightly softer than the authors' eta* and end much sharper: little
guidance while Q is still unreliable, more at the end. (c) does the same over
the whole range of the paper's Fig. 2 -- soft (eta0 = 0.1) to eta* -- because on
a task whose eta* is already in the binary-filter regime, (a) and (b) never
leave it.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plotting as P
from .eta import EtaConfig, EtaState, eta_for_step

REGIMES = ((1e-1, 1e2, "soft filtering"), (1e-5, 1e-1, "moderate"),
           (1e-9, 1e-5, "strong (binary) filtering"))   # the paper's Fig. 2


def schedule_configs(eta_star, tau=200_000.0, omega=2 * math.pi / 2000.0,
                     tau_c=100_000.0, eta0_c=1e-1, include_extra=True):
    """The runs of experiment 1, by label (the order of the figures)."""
    cfgs = {
        "baseline: constant eta* (authors)": EtaConfig(mode="constant", eta=eta_star),
        "(a) 5 eta* exp(-t/tau) |cos wt|": EtaConfig(
            mode="ramp", eta=eta_star, ramp_kind="decay", ramp_scale=5.0,
            ramp_tau=tau, ramp_omega=omega),
        "(b) 5 eta* exp(-t/tau)": EtaConfig(
            mode="ramp", eta=eta_star, ramp_kind="decay", ramp_scale=5.0, ramp_tau=tau),
    }
    if include_extra:
        cfgs["(c) log-decay 0.1 -> eta* (extra)"] = EtaConfig(
            mode="ramp", eta=eta_star, ramp_kind="logdecay", ramp_start=eta0_c, ramp_tau=tau_c)
    return cfgs


def trace(cfg, steps):
    """eta at the given training steps, computed by the training code itself."""
    import jax.numpy as jnp

    st = EtaState.create(cfg)
    total = int(max(steps))
    return np.array([float(eta_for_step(cfg, st.replace(step=jnp.asarray(int(t), jnp.int32)), total))
                     for t in steps])


def plot_schedules(cfgs, total_steps, eta_star, zoom_at=300_000, zoom_width=4000):
    """The schedules over the whole run (log scale, with the paper's regimes),
    and zoomed in, where the |cos| oscillation is visible."""
    colors = [P.INK, P.CATEGORICAL[7], P.CATEGORICAL[6], P.CATEGORICAL[2]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    full = np.unique(np.linspace(0, total_steps, 1500).astype(int))
    zoom = np.arange(zoom_at, zoom_at + zoom_width, 4)
    for (label, cfg), c in zip(cfgs.items(), colors):
        if "cos" in label:      # the full-run curve would alias: draw its envelope
            env = trace(cfg.replace(ramp_omega=0.0), full)
            axes[0].fill_between(full, 1e-8, env, color=c, alpha=0.18, lw=0)
            axes[0].plot(full, env, color=c, lw=1.2, ls=":", label=label + "  (envelope)")
        else:
            axes[0].plot(full, trace(cfg, full), color=c, lw=2, label=label)
        axes[1].plot(zoom, trace(cfg, zoom), color=c, lw=1.6)
    for ax in axes:
        ax.set_yscale("log")
        ax.axhline(eta_star, color=P.INK_MUTED, ls="--", lw=1)
        for lo, hi, name in REGIMES:
            ax.axhspan(lo, hi, color=P.INK, alpha=0.035 if "moderate" in name else 0.0, lw=0)
    for lo, hi, name in REGIMES:
        axes[0].text(total_steps * 0.99, math.sqrt(max(lo, 1e-8) * min(hi, 1)), name,
                     ha="right", va="center", fontsize=7.5, color=P.INK_MUTED)
    axes[0].set_ylim(5e-9, 2e-1)
    axes[1].set_ylim(5e-9, 2e-1)
    P.finish(axes[0], title=r"$\eta(t)$ over training (smaller $\eta$ = stronger guidance)",
             xlabel="training step", ylabel=r"$\eta$", legend=False)
    axes[0].legend(fontsize=7, loc="lower left")
    P.finish(axes[1], title=f"zoom: steps {zoom_at:,}-{zoom_at + zoom_width:,}",
             xlabel="training step", legend=False)
    fig.tight_layout()
    return fig


def compare(runs: pd.DataFrame, task, published=None):
    """Each schedule against the baseline trained here (same seeds) and the paper.

    Welch's t-test against the baseline when both arms have >= 2 seeds.
    """
    sub = runs[runs.dataset == task]
    base = sub[sub.eta_mode == "constant"]
    rows = []
    for tag, g in sub.groupby("eta_tag", sort=False):
        row = dict(schedule=tag, seeds=len(g))
        for pol in ("actor", "vabc"):
            x = g[f"{pol}_final"].to_numpy(float)
            row[f"{pol}"] = x.mean()
            row[f"{pol}_sd"] = x.std(ddof=1) if len(x) > 1 else np.nan
            b = base[f"{pol}_final"].to_numpy(float)
            row[f"{pol}_vs_baseline"] = x.mean() - b.mean() if len(b) else np.nan
            if len(x) > 1 and len(b) > 1 and g.eta_mode.iloc[0] != "constant":
                from scipy.stats import ttest_ind

                row[f"{pol}_p_value"] = ttest_ind(x, b, equal_var=False).pvalue
        if published:
            for pol, key in (("actor", "GFP actor (paper)"), ("vabc", "GFP VaBC (paper)")):
                if key in published:
                    row[f"{pol}_vs_paper"] = row[pol] - published[key][0]
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_o"] = [0 if s.startswith("const") else 1 for s in out.schedule]
    return out.sort_values(["_o", "schedule"]).drop(columns="_o")


def paired_differences(runs: pd.DataFrame, task, published=None):
    """Each schedule minus the baseline, seed by seed (same seed = same
    initialisation and data order), for the actor and VaBC. A schedule helps
    only if its points sit above 0 for every seed, by more than the spread."""
    sub = runs[runs.dataset == task]
    base = sub[sub.eta_mode == "constant"].set_index("seed")
    tags = [t for t in sub.eta_tag.unique() if not t.startswith("const")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.7 * len(tags) + 1.8), sharey=True)
    for ax, pol in zip(axes, ("actor", "vabc")):
        for i, tag in enumerate(tags):
            g = sub[sub.eta_tag == tag].set_index("seed")
            common = g.index.intersection(base.index)
            d = (g.loc[common, f"{pol}_final"] - base.loc[common, f"{pol}_final"]).to_numpy(float)
            ax.scatter(d, np.full(len(d), i), s=40, color=P.ROLE["actor" if pol == "actor" else "vabc"],
                       zorder=3)
            if len(d):
                ax.plot([d.mean()] * 2, [i - 0.3, i + 0.3], color=P.INK, lw=2)
        ax.axvline(0, color=P.INK_MUTED, lw=1)
        if published and f"GFP {'actor' if pol == 'actor' else 'VaBC'} (paper)" in published:
            sd = published[f"GFP {'actor' if pol == 'actor' else 'VaBC'} (paper)"][1]
            ax.axvspan(-sd, sd, color=P.INK, alpha=0.06, lw=0, label="± the paper's seed std")
            ax.legend(fontsize=7, loc="lower right")
        ax.set_yticks(range(len(tags)))
        ax.set_yticklabels(tags, fontsize=8)
        P.finish(ax, title=f"{'actor' if pol == 'actor' else 'VaBC'}: schedule minus baseline, per seed",
                 xlabel="score difference (bar = mean)", legend=False)
    fig.tight_layout()
    return fig
