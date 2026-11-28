"""Figures for experiment 2 (latent GFP with a two-mode prior)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from gfp_eta import plotting as P

GOOD, BAD = P.CATEGORICAL[2], P.CATEGORICAL[1]


def modes_gallery(A, labels, titles=None, ncol=4):
    """Actions taken at similar states (one per episode), 2-D PCA, coloured by
    the 2-means group: what "two good actions, bad mean" looks like in the data."""
    n = min(len(A), 2 * ncol)
    fig, axes = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(3.2 * ncol, 3.0 * np.ceil(n / ncol)),
                             squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.axis("off"); continue
        a = A[i] - A[i].mean(0)
        _, _, vt = np.linalg.svd(a, full_matrices=False)
        x = a @ vt[:2].T
        for j, c in ((0, P.CATEGORICAL[0]), (1, P.CATEGORICAL[6])):
            ax.scatter(x[labels[i] == j, 0], x[labels[i] == j, 1], s=26, color=c)
        mids = np.array([x[labels[i] == 0].mean(0), x[labels[i] == 1].mean(0)])
        ax.scatter(*mids.mean(0), marker="x", s=70, color=P.ROLE["paper"], label="mean of the two groups")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", "datalim")
        if titles is not None:
            ax.set_title(titles[i], fontsize=8)
    axes[0][0].legend(fontsize=7, loc="best")
    fig.suptitle("actions of 16 different episodes at similar states (2-D PCA)", y=1.01)
    fig.tight_layout()
    return fig


def vae_figures(history, arrays, x1):
    """Training curve; latent codes along the +x1 axis by label; reconstruction
    error; and what the critic thinks of decoded samples from each prior mode."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    h = {k: [r[k] for r in history] for k in ("step", "recon", "kl")}
    ax = axes[0]
    ax.plot(h["step"], h["recon"], color=P.CATEGORICAL[0], lw=1.8, label="reconstruction")
    ax2 = ax.twinx()
    ax2.plot(h["step"], h["kl"], color=P.INK_MUTED, lw=1.2, ls="--", label="KL to the label's prior")
    ax.set_yscale("log")
    P.finish(ax, title="VAE training", xlabel="step", ylabel="squared error", legend=False)
    ax2.set_ylabel("KL")
    ax.legend(handles=ax.get_lines() + ax2.get_lines(), fontsize=7)

    ax = axes[1]
    y, proj = arrays["y"], arrays["proj"]
    bins = np.linspace(np.percentile(proj, 0.5), np.percentile(proj, 99.5), 60)
    ax.hist(proj[y], bins=bins, color=GOOD, alpha=0.7, label=r"good: $g>\frac{1}{2}$")
    ax.hist(proj[~y], bins=bins, color=BAD, alpha=0.6, label="bad")
    for s in (+1, -1):
        ax.axvline(s * float(jnp.linalg.norm(x1)), color=P.INK_MUTED, ls=":", lw=1)
    P.finish(ax, title=r"latent code along the $x_1$ axis (held out)",
             xlabel=r"$\langle \mu(s,a), x_1/\|x_1\|\rangle$", legend=False)
    ax.legend(fontsize=7)

    ax = axes[2]
    ax.hist(arrays["err"], bins=60, color=P.CATEGORICAL[0], alpha=0.8)
    ax.set_yscale("log")
    P.finish(ax, title="reconstruction error (held out)", xlabel=r"$\|D(s,\mu)-a\|^2$", legend=False)

    ax = axes[3]
    data = [arrays["q_data"], arrays["q_good"], arrays["q_bad"]]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], (P.INK_MUTED, GOOD, BAD)):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["dataset\naction", "decoded from\n$+x_1$ (good) mode",
                        "decoded from\n$-x_1$ (bad) mode"], fontsize=7.5)
    P.finish(ax, title="frozen critic Q of the actions", ylabel="Q(s, a)", legend=False)
    fig.tight_layout()
    return fig


def scores_vs_authors(rows, published, unit="success rate (%)"):
    """Bar chart: every policy evaluated here, against the authors' published
    numbers (dashed lines). rows: list of (label, mean, list_of_evals)."""
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(rows) + 1.8))
    colors = {"actor": P.ROLE["actor"], "VaBC": P.ROLE["vabc"], "latent": GOOD, "prior": P.CATEGORICAL[6]}
    for i, (label, mean, ev) in enumerate(rows):
        c = next((v for k, v in colors.items() if k in label), P.INK)
        ax.barh(i, mean, color=c, alpha=0.8, height=0.6)
        if ev:
            ax.scatter(ev, np.full(len(ev), i), color=P.INK, s=12, zorder=3)
        ax.text(mean + 0.5, i, f"{mean:.1f}", va="center", fontsize=8)
    for lbl, st in (("GFP actor (paper)", dict(color=P.ROLE["actor"], ls="--")),
                    ("GFP VaBC (paper)", dict(color=P.ROLE["vabc"], ls="--")),
                    ("ReBRAC (paper)", dict(color=P.CATEGORICAL[2], ls=":"))):
        if lbl in published:
            ax.axvline(published[lbl][0], lw=1.2, label=f"{lbl}: {published[lbl][0]:.1f}", **st)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    P.finish(ax, title="policies evaluated with the authors' protocol", xlabel=unit, legend=False)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    return fig


def samples_at_bimodal_states(A, obs, policies, n_samples=64, ncol=4, seed=0):
    """At states where the data has two groups of actions: where do each
    policy's samples land? (PCA of the data's actions; samples projected.)"""
    n = min(len(A), ncol)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), squeeze=False)
    colors = [P.ROLE["vabc"], GOOD, P.CATEGORICAL[6], P.ROLE["actor"]]
    for i in range(n):
        ax = axes[0][i]
        mu = A[i].mean(0)
        _, _, vt = np.linalg.svd(A[i] - mu, full_matrices=False)
        proj = lambda a: (a - mu) @ vt[:2].T
        o = jnp.repeat(jnp.asarray(obs[i])[None], n_samples, axis=0)
        for (name, fn), c in zip(policies.items(), colors):
            s = np.asarray(fn(observations=o, seed=jax.random.PRNGKey(seed + i)))
            x = proj(s)
            ax.scatter(x[:, 0], x[:, 1], s=8, alpha=0.5, color=c, label=name)
        x = proj(A[i])
        ax.scatter(x[:, 0], x[:, 1], s=40, color=P.INK, marker="o", facecolor="none", lw=1.3,
                   label="dataset actions (16 episodes)")
        ax.set_xticks([]); ax.set_yticks([])
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.suptitle("where each policy's actions land, at states with two groups of demonstrated actions",
                 y=1.02)
    fig.tight_layout()
    return fig
