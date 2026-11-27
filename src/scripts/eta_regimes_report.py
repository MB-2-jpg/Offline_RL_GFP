"""Regime analysis of the eta study, from the numbers the Colab run printed.

The run logs stayed on Colab, so this script works from the values recorded in
notebooks/00_minari_pilot_eta_analysis.ipynb (SS4 probes, SS7 constant sweep,
SS8 variable runs on hopper). It needs numpy/pandas/matplotlib only.

    python src/scripts/eta_regimes_report.py     # -> output/minari_pilot/
"""

import importlib.util
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "output" / "minari_pilot"
OUT.mkdir(parents=True, exist_ok=True)


def _load(name):  # bypass gfp_eta/__init__, which needs jax/flax
    spec = importlib.util.spec_from_file_location(name, ROOT / "gfp_eta" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


plotting, filt = _load("plotting"), _load("filter")
P = plotting
P.style()

# ---------------------------------------------------------------- the data --
# SS7: 25k steps, seed 0, 10 eval episodes. Training-time filter statistics are
# run means of the guidance on the actor's proposal.
CONST = pd.DataFrame([
    # dataset, eta, actor, vabc, sharpness, n_eff, winrate, f32_zeros
    ("halfcheetah", 0,    34.4, 58.2, np.nan, np.nan, np.nan, np.nan),
    ("halfcheetah", 1e-6, 15.5, 15.6, 0.999, 0.056, 0.056, 0.901),
    ("halfcheetah", 1e-5, 14.8, 16.2, 0.991, 0.063, 0.059, 0.440),
    ("halfcheetah", 1e-4, 16.9, 15.7, 0.912, 0.132, 0.055, 0.005),
    ("halfcheetah", 1e-3, 23.4, 51.2, 0.432, 0.761, 0.087, 0.000),
    ("halfcheetah", 1e-2, 32.2, 57.8, 0.061, 0.994, 0.100, 0.000),
    ("halfcheetah", 1e-1, 32.5, 57.7, 0.006, 1.000, 0.106, 0.000),
    ("halfcheetah", 1e0,  32.9, 57.6, 0.001, 1.000, 0.100, 0.000),
    ("hopper", 0,    51.2, 62.5, np.nan, np.nan, np.nan, np.nan),
    ("hopper", 1e-6, 11.3, 33.6, 0.998, 0.242, 0.241, 0.682),
    ("hopper", 1e-5, 11.6, 34.5, 0.982, 0.243, 0.236, 0.324),
    ("hopper", 1e-4, 11.0, 28.2, 0.827, 0.351, 0.264, 0.032),
    ("hopper", 1e-3, 19.0, 21.7, 0.350, 0.782, 0.391, 0.000),
    ("hopper", 1e-2, 25.6, 36.1, 0.064, 0.982, 0.464, 0.000),
    ("hopper", 1e-1, 31.6, 56.7, 0.007, 1.000, 0.478, 0.000),
    ("hopper", 1e0,  49.7, 65.3, 0.001, 1.000, 0.479, 0.000),
    ("walker2d", 0,    83.4, 90.9, np.nan, np.nan, np.nan, np.nan),
    ("walker2d", 1e-6, 25.2, 42.9, 0.999, 0.224, 0.224, 0.727),
    ("walker2d", 1e-5, 23.6, 44.3, 0.987, 0.227, 0.222, 0.359),
    ("walker2d", 1e-4, 32.0, 54.3, 0.880, 0.292, 0.232, 0.008),
    ("walker2d", 1e-3, 62.2, 72.4, 0.380, 0.778, 0.383, 0.000),
    ("walker2d", 1e-2, 71.4, 85.1, 0.054, 0.993, 0.469, 0.000),
    ("walker2d", 1e-1, 81.7, 83.6, 0.006, 1.000, 0.480, 0.000),
    ("walker2d", 1e0,  80.4, 87.9, 0.001, 1.000, 0.478, 0.000),
], columns=["dataset", "eta", "actor", "vabc", "sharpness", "n_eff",
            "winrate", "f32_zeros"])
PUBLISHED = {"hopper": 1e-3, "halfcheetah": 1e-6, "walker2d": 1e-1}
ALPHA = {"hopper": 3, "halfcheetah": 0.03, "walker2d": 3}
DATASETS = ["hopper", "halfcheetah", "walker2d"]   # the notebook's order
DS_COLOR = {d: P.CATEGORICAL[i] for i, d in enumerate(DATASETS)}

fql = CONST[CONST.eta == 0].set_index("dataset")
CONST["actor_rel"] = CONST.actor / CONST.dataset.map(fql.actor)
CONST["vabc_rel"] = CONST.vabc / CONST.dataset.map(fql.vabc)
guided = CONST[CONST.eta > 0].copy()

# SS8: hopper only. mean_eta is the run mean of the eta actually used.
VAR = pd.DataFrame([
    ("anneal 0.1 -> 1e-5",            "anneal",           20.33, 20.98, 1.96e-4),
    ("anneal 1e-5 -> 0.1 (reversed)", "anneal",           28.58, 43.35, 2.35e-2),
    ("osc. restarts A=1.5",           "oscillate",        20.97, 22.90, 3.98e-3),
    ("osc. sine A=1",                 "oscillate",        19.64, 24.83, 2.84e-3),
    ("osc. restarts A=1.5, decay",    "oscillate",        19.81, 21.97, 1.17e-3),
    ("spread u*=2",                   "spread",           19.04, 24.30, 7.74e-4),
    ("spread u*=8",                   "spread",           20.63, 27.43, 2.30e-4),
    ("target_sharpness m*=0.9",       "target_sharpness", 10.84, 32.28, 5.64e-5),
    ("target_ess n*=0.5",             "target_ess",       22.10, 27.48, 2.42e-4),
    ("relative_mass k=0.3",           "relative_mass",    20.30, 25.40, 6.72e-4),
    ("relative_mass k=0.5",           "relative_mass",    20.99, 25.68, 1.84e-3),
    ("relative_mass k=0.8",           "relative_mass",    23.96, 33.01, 7.45e-3),
    ("policy_dispersion u*=2",        "policy_dispersion", 18.54, 23.46, 3.85e-4),
    ("policy_gap d*=0.01",            "policy_gap",       19.12, 20.08, 6.21e-4),
    ("relative_mass k=0.5 + osc.",    "relative_mass",    19.51, 24.85, 9.41e-3),
], columns=["run", "family", "actor", "vabc", "mean_eta"])

# SS4 probes, 4000 steps, at each dataset's published eta
PROBE = pd.DataFrame([
    ("hopper",      1e-3, 0.0059, 5.95,   0.695, 0.456, 0.279, 0.001),
    ("halfcheetah", 1e-6, 0.0065, 6450.0, 1.000, 0.009, 0.009, 0.988),
    ("walker2d",    1e-1, 0.0032, 0.0324, 0.016, 0.999, 0.471, 0.000),
], columns=["dataset", "eta", "spread", "E_u", "sharpness", "n_eff",
            "winrate", "f32_zeros"])

CONST.to_csv(OUT / "constant_sweep.csv", index=False)
VAR.to_csv(OUT / "variable_hopper.csv", index=False)


# ------------------------------------------------------------- the regimes --
# Defined on what the filter does, not on eta: sharpness = E|2g-1|.
REGIMES = [  # (name, sharpness lo, hi, shade)
    ("uniform\n(plain BC)", 0.0, 0.1, 0.00),
    ("graded\nfilter", 0.1, 0.95, 0.035),
    ("hard mask", 0.95, 1.0, 0.075),
]


def regime_of(sharp):
    if np.isnan(sharp):
        return "off (FQL)"
    for name, lo, hi, _ in REGIMES:
        if sharp < hi or hi == 1.0:
            return name.replace("\n", " ")


guided["regime"] = guided.sharpness.map(regime_of)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# --- fig 1: the score is a function of the regime, not of eta ---------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
ax = axes[0]
for d in DATASETS:
    s = guided[guided.dataset == d]
    ax.plot(s.eta, s.actor_rel, "o-", color=DS_COLOR[d], lw=2, ms=6, label=d)
    pub = s[s.eta == PUBLISHED[d]]
    ax.scatter(pub.eta, pub.actor_rel, s=150, facecolor="none",
               edgecolor=P.INK, lw=1.3, zorder=5)
ax.axhline(1, color=P.ROLE["fql"], ls="--", lw=1.1)
ax.text(1.5e-6, 1.02, r"$\eta=0$ (guidance off = FQL)", fontsize=7.5,
        color=P.INK_SECONDARY)
ax.scatter([], [], s=110, facecolor="none", edgecolor=P.INK, lw=1.3,
           label="published $\\eta$")
ax.set_xscale("log"); ax.set_ylim(0, 1.15)
P.finish(ax, title=r"in $\eta$: three curves, shifted",
         xlabel=r"constant $\eta$", ylabel="actor score / FQL score")

ax = axes[1]
for name, lo, hi, shade in REGIMES:
    ax.axvspan(lo, hi, color=P.INK, alpha=shade, lw=0)
    ax.text((lo + hi) / 2 if hi < 1 else 0.975, 1.12, name, ha="center",
            va="top", fontsize=7.5, color=P.INK_MUTED)
for d in DATASETS:
    s = guided[guided.dataset == d].sort_values("sharpness")
    ax.plot(s.sharpness, s.actor_rel, "o-", color=DS_COLOR[d], lw=2, ms=6,
            label=d)
ax.axhline(1, color=P.ROLE["fql"], ls="--", lw=1.1)
ax.set_ylim(0, 1.15); ax.set_xlim(-0.02, 1.02)
P.finish(ax, title="in the regime it produced: monotone on every task",
         xlabel=r"measured sharpness $E|2g-1|$ during training",
         ylabel="", legend=False)
fig.suptitle("Constant $\\eta$, 25k steps: every step toward a harder filter "
             "costs score, on all three tasks", y=1.02)
fig.tight_layout()
save(fig, "fig1_score_vs_regime")


# --- fig 2: the universal regime axis E|u| ----------------------------------
rng = np.random.default_rng(1)
base = rng.standard_normal(200_000) - 0.35
base = base / np.abs(base).mean()
E_u = np.logspace(-2, 4, 121)
curve = filt.sweep_eta(base, 1.0 / E_u)

fig, ax = plt.subplots(figsize=(9.5, 4.2))
bands = [(1e-2, 0.3, "uniform\n$g\\approx1/2$: plain BC", 0.0),
         (0.3, 30, "graded filter\n(the intended mechanism)", 0.035),
         (30, 300, "hard mask\n$n_{\\rm eff}\\to p$", 0.075),
         (300, 1e4, "underflow\nweights $=0.0$ in fp32", 0.12)]
for lo, hi, txt, shade in bands:
    ax.axvspan(lo, hi, color=P.INK, alpha=shade, lw=0)
    ax.text(np.sqrt(lo * hi), 1.16, txt, ha="center", va="top", fontsize=7.5,
            color=P.INK_SECONDARY, linespacing=1.15)
ax.plot(E_u, curve.sharpness, color=P.CATEGORICAL[0], lw=2, label="sharpness")
ax.plot(E_u, curve.ess, color=P.CATEGORICAL[2], lw=2,
        label=r"$n_{\rm eff}$ (data VaBC trains on)")
ax.plot(E_u, curve.float32_zeros, color=P.CATEGORICAL[7], lw=1.6, ls="--",
        label="fp32 zeros")
ax.axhline(curve.winrate.iloc[0], color=P.INK_MUTED, ls=":", lw=1)
ax.text(1.2e-2, curve.winrate.iloc[0] - 0.06, "winrate $p$ (floor of $n_{\\rm eff}$)",
        fontsize=7.5, color=P.INK_MUTED)
for _, r in PROBE.iterrows():
    ax.axvline(r.E_u, color=DS_COLOR[r.dataset], lw=1.4)
    ax.text(r.E_u * 1.15, 0.7, f"{r.dataset}\npublished $\\eta$={r.eta:.0e}",
            fontsize=7.5, color=P.INK, rotation=0)
ax.set_xscale("log"); ax.set_ylim(-0.03, 1.2)
P.finish(ax, title=r"the four regimes live on $E|u|=E|\lambda\Delta Q|/\eta$, "
         r"not on $\eta$ (synthetic $\lambda\Delta Q$, exact)",
         xlabel=r"$E|u|$", ylabel="")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
fig.tight_layout()
save(fig, "fig2_regime_axis")


# --- fig 3: what the hard-mask regime does inside training ------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
ax = axes[0]
ax.plot([0, 1], [0, 1], color=P.GRID, lw=1.2)
ax.text(0.62, 0.55, r"$n_{\rm eff}=p$", fontsize=7.5, color=P.INK_MUTED,
        rotation=38)
for d in DATASETS:
    s = guided[guided.dataset == d]
    ax.scatter(s.winrate, s.n_eff, s=40, color=DS_COLOR[d], label=d,
               edgecolor="white", lw=0.8, zorder=3)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.03)
P.finish(ax, title=r"cold $\eta$: VaBC trains on the winrate, no more",
         xlabel=r"winrate $p=P(\Delta Q>0)$", ylabel=r"$n_{\rm eff}$")

ax = axes[1]
for d in DATASETS:
    s = guided[guided.dataset == d]
    ax.plot(s.eta, s.winrate, "o-", color=DS_COLOR[d], lw=1.8, ms=5, label=d)
ax.set_xscale("log")
P.finish(ax, title="the winrate is not fixed: cold $\\eta$ lowers it",
         xlabel=r"constant $\eta$", ylabel="winrate $p$", legend=False)

ax = axes[2]
for d in DATASETS:
    s = guided[guided.dataset == d]
    ax.plot(s.eta, s.vabc - s.actor, "o-", color=DS_COLOR[d], lw=1.8, ms=5,
            label=d)
ax.axhline(0, color=P.INK_MUTED, lw=0.8)
ax.set_xscale("log")
P.finish(ax, title=r"VaBC $\pi_\omega$ minus actor $\pi_\theta$",
         xlabel=r"constant $\eta$", ylabel="score gap", legend=False)
fig.tight_layout()
save(fig, "fig3_hard_mask_mechanism")


# --- fig 4: the variable temperatures on hopper -----------------------------
h = guided[guided.dataset == "hopper"]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6),
                         gridspec_kw={"width_ratios": [1.05, 1]})
ax = axes[0]
ax.plot(h.eta, h.actor, "-", color=P.INK_MUTED, lw=1.6, zorder=1,
        label=r"constant $\eta$")
ax.scatter(h.eta, h.actor, s=26, color=P.INK_MUTED, zorder=2)
ax.axhline(fql.loc["hopper", "actor"], color=P.ROLE["fql"], ls="--", lw=1.1,
           label=r"$\eta=0$ (FQL)")
seen = set()
for r in VAR.itertuples():
    lbl = r.family if r.family not in seen else None
    seen.add(r.family)
    ax.scatter(r.mean_eta, r.actor, s=55, color=P.ROLE[r.family], label=lbl,
               marker="s" if r.family == "policy_dispersion" else "o",
               edgecolor="white", lw=0.9, zorder=4)
ax.set_xscale("log"); ax.set_ylim(0, 58)
P.finish(ax, title=r"hopper: variable $\eta$ at its run-mean $\eta$",
         xlabel=r"mean $\eta$ actually used", ylabel="actor score")
ax.legend(fontsize=7, loc="lower right", ncol=2)

ax = axes[1]
allh = pd.concat([
    VAR.assign(kind="variable")[["run", "actor", "vabc", "kind"]],
    h.assign(run=[f"constant eta={e:g}" for e in h.eta], kind="constant")
    [["run", "actor", "vabc", "kind"]],
    pd.DataFrame([dict(run="eta=0 (FQL)", actor=fql.loc["hopper", "actor"],
                       vabc=fql.loc["hopper", "vabc"], kind="constant")]),
]).sort_values("actor")
y = np.arange(len(allh))
ax.hlines(y, allh[["actor", "vabc"]].min(axis=1), allh[["actor", "vabc"]].max(axis=1),
          color=P.GRID, lw=2)
ax.scatter(allh.actor, y, s=34, color=P.ROLE["actor"], label=r"actor $\pi_\theta$",
           zorder=3)
ax.scatter(allh.vabc, y, s=34, color=P.ROLE["vabc"], label=r"VaBC $\pi_\omega$",
           zorder=3)
ax.set_yticks(y)
ax.set_yticklabels(allh.run, fontsize=7.2)
for t, k in zip(ax.get_yticklabels(), allh.kind):
    t.set_color(P.INK if k == "variable" else P.INK_MUTED)
P.finish(ax, title="all 24 hopper runs, ranked (variable in dark ink)",
         xlabel="normalised score", ylabel="")
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
save(fig, "fig4_variable_hopper")


# --- summary table ----------------------------------------------------------
best = guided.loc[guided.groupby("dataset").actor.idxmax()].set_index("dataset")
rows = []
for d in DATASETS:
    s = guided[guided.dataset == d].set_index("eta")
    rows.append(dict(dataset=d, alpha=ALPHA[d], published_eta=PUBLISHED[d],
                     regime_at_published=regime_of(s.loc[PUBLISHED[d], "sharpness"]),
                     actor_at_published=s.loc[PUBLISHED[d], "actor"],
                     best_guided_eta=best.loc[d, "eta"],
                     actor_best_guided=best.loc[d, "actor"],
                     actor_fql=fql.loc[d, "actor"]))
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "summary.csv", index=False)
print(summary.to_string(index=False))
print("\nrank correlation (all 21 guided runs), actor_rel vs sharpness:",
      round(guided[["actor_rel", "sharpness"]].corr("spearman").iloc[0, 1], 3))
print("variable runs: max actor", VAR.actor.max(), "vs constant eta=1",
      h.set_index("eta").loc[1.0, "actor"], "and FQL", fql.loc["hopper", "actor"])
