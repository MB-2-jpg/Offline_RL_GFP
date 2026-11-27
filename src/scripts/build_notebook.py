#!/usr/bin/env python3
"""Write the notebooks in notebooks/ (outputs empty).

    01_variable_eta_fig4_tasks.ipynb   variable eta on the tasks of the authors'
                                       Fig. 4 (OGBench), reduced step budget
    02_variable_eta_pen_human.ipynb    variable eta on the smallest dataset the
                                       authors used (D4RL pen-human), 1e6 steps
    03_latent_convex_support_gfp.ipynb GFP in a latent action space

The notebooks are generated rather than hand-edited so that their cells stay in
step with the package; re-run this after changing it.

    python src/scripts/build_notebook.py
"""

import pathlib

import nbformat as nbf

REPO = pathlib.Path(__file__).resolve().parents[2]
NB = REPO / "notebooks"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def write(cells, path):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                 "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    print("wrote", path)


PAPER = r"""**Paper.** F. Nguimatsia Tiofack, T. Le Hellard, F. Schramm, N. Perrin-Gilbert,
J. Carpentier, *Guided Flow Policy: Learning from High-Value Actions in Offline
Reinforcement Learning*, ICLR 2026 ([arXiv:2512.03973](https://arxiv.org/abs/2512.03973)).
The authors' code is vendored unchanged in `src/upstream/` and everything below
imports it; `src/gfp_eta/` only adds the variable temperature.

GFP weights its value-aware behaviour cloning (VaBC) loss per sample by
$g_\eta(s,a)=\sigma\big(\lambda\,[Q(s,a)-Q(s,\mu_\theta(s,z))]/\eta\big)$ (paper
Eq. 10). The authors fix the temperature $\eta$ for a whole run and tune it per
task; their tuned values span five decades."""

SCHEDULES = r"""| schedule | $\eta$ during training | question |
|---|---|---|
| `anneal 0.1->1e-05` | geometric decay $10^{-1}\to10^{-5}$ | soft filtering while the critic is still noise, strong at the end: does the order help? |
| `anneal 1e-05->0.1` | the reverse | control: the same temperatures in the opposite order |
| `osc` (warm restarts) | $\eta^*\cdot10^{1.5\,w(t)}$, 8 cycles, geometric mean $\eta^*$ | do hot phases let VaBC escape the over-concentration of cold ones? |
| `spread u*=2` | $\mathbb E\lvert\lambda\Delta Q\rvert/2$, recomputed each step | hold the *typical logit* (the moderate regime) while the critic changes |
| `ess n*=0.5` | closed loop | VaBC always trains on half the batch |
| `relmass k=0.5` | closed loop on $\mathbb E[g]\to\frac12(p+\frac12)$ | a target reachable on any task, since $\mathbb E[g]\in[p,\frac12]$ |

Every run trains **from scratch** (fresh networks) on the authors' dataset, with
the authors' per-task hyperparameters; only $\eta$ differs from their protocol."""

BOOTSTRAP = r"""# --- bootstrap: find (or clone) the repository, install on Colab ----------
import os, pathlib, subprocess, sys

REPO_URL = "https://github.com/MB-2-jpg/Offline_RL_GFP.git"
MARKER = "src/gfp_eta/agent.py"

def find_repo():
    here = pathlib.Path.cwd().resolve()
    for cand in [here, *here.parents][:4] + [pathlib.Path("/content/Offline_RL_GFP")]:
        if (cand / MARKER).exists():
            return cand
    return None

REPO = find_repo()
if REPO is None:
    dest = pathlib.Path("/content/Offline_RL_GFP" if os.path.isdir("/content") else "Offline_RL_GFP")
    print(f"cloning {REPO_URL} -> {dest}")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(dest)], check=True)
    REPO = dest.resolve()

SRC = REPO / "src"
sys.path.insert(0, str(SRC))
os.chdir(REPO)
os.environ.setdefault("MUJOCO_GL", "egl")
IN_COLAB = "google.colab" in sys.modules
print(f"repo : {REPO}\ncolab: {IN_COLAB}")

if IN_COLAB:
    print("\ninstalling (3-5 min; idempotent)...")
    r = subprocess.run(["bash", str(SRC / "scripts/setup_colab.sh")])
    if r.returncode != 0:
        raise SystemExit("setup incomplete: read the fix printed above, then Run all again.")"""

OUTDIR = r"""# Where runs, figures and tables go. On Colab, a Drive folder survives a
# disconnect, and runs resume from it (finished runs are skipped, unfinished
# ones restart from their last checkpoint):
#   from google.colab import drive; drive.mount("/content/drive")
#   OUT_DIR = "/content/drive/MyDrive/Offline_RL_GFP_output"
OUT_DIR = os.environ.get("GFP_OUT_DIR", str(REPO / "output"))"""

IMPORTS = r"""import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt

from gfp_eta import analysis, plotting, variable_viz as V
from gfp_eta.config import PRESETS, paper_eta, published_hyperparams, published_scores
from gfp_eta.experiments import fig4_variable, plan, run_plan
from gfp_eta.upstream import UPSTREAM_COMMIT, UPSTREAM_URL

plotting.style()
pd.set_option("display.width", 170, "display.max_columns", 30)
print(f"jax {jax.__version__} on {jax.devices()}")
print(f"authors' code: {UPSTREAM_URL} @ {UPSTREAM_COMMIT[:10]}")
for d in (RUNS_DIR, FIG_DIR, TAB_DIR):
    os.makedirs(d, exist_ok=True)

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight")
    print(f"saved {FIG_DIR}/{name}.png")"""

PROTOCOL = r"""rows = []
for t in TASKS:
    hp = published_hyperparams(t)
    row = dict(task=analysis.short_name(t), alpha=hp["alpha"], eta_star=hp["eta_temperature"],
               batch=hp["batch_size"], steps_paper=hp["offline_steps"])
    for lbl, (m, s, n) in published_scores(t).items():
        row[lbl] = f"{m:.1f} ± {s:.1f}"
    rows.append(row)
protocol = pd.DataFrame(rows)
display(protocol)
protocol.to_csv(os.path.join(TAB_DIR, f"protocol_{TAG}.csv"), index=False)"""

SELECT = r"""pairs = plan("fig4_variable", TASKS, preset=PLAN["preset"], seeds=PLAN["seeds"],
             save_dir=RUNS_DIR, checkpoint_interval=PLAN["checkpoint"], **PLAN["overrides"])
names = sorted({e.describe() for _, e in pairs})
print("available schedules:", names)
if SCHEDULES is not None:
    pairs = [(r, e) for r, e in pairs if e.describe() in SCHEDULES]
print(f"{len(pairs)} runs to do (finished ones are skipped)")
for r, e in pairs:
    print(f"  {analysis.short_name(r.dataset_id):28s} {e.describe():32s} seed {r.seed}")"""

LOAD = r"""logs = [l for l in analysis.load_logs(RUNS_DIR)
        if l["run_config"]["dataset_id"] in TASKS and l["run_config"]["preset"] == PLAN["preset"]
        and not l["run_config"].get("tag") and l["eta_config"]["mode"] != "constant"]
runs = analysis.runs_frame(logs)
evals = analysis.evals_frame(logs)
metrics = analysis.metrics_frame(logs)
print(f"{len(runs)} finished variable-eta runs; steps per run: {sorted(runs.steps.unique()) if len(runs) else '-'}")"""

FIGS = r"""for t in TASKS:
    if not (runs.dataset == t).any():
        print(f"no finished runs for {t} yet"); continue
    name = analysis.short_name(t)
    display(pd.DataFrame([published_scores(t)]).T.rename(columns={0: "paper (mean, std, seeds)"}))
    for fn, label in ((V.scores, "scores"), (V.on_eta_axis, "on_eta_axis")):
        fig = fn(runs, t); save(fig, f"{TAG}_{name}_{label}"); plt.show()
    fig = V.learning_curves(evals, t); save(fig, f"{TAG}_{name}_learning_curves"); plt.show()
    fig = V.eta_traces(metrics, t); save(fig, f"{TAG}_{name}_eta_traces"); plt.show()"""

TABLE = r"""for t in TASKS:
    if not (runs.dataset == t).any():
        continue
    tab = V.summary_table(runs, t)
    tab.to_csv(os.path.join(TAB_DIR, f"{TAG}_{analysis.short_name(t)}_summary.csv"), index=False)
    print(analysis.short_name(t))
    fmt = {c: "{:.1f}" for c in ("actor", "actor_sd", "vabc", "vabc_sd")}
    fmt |= {c: "{:+.1f}" for c in ("actor_vs_paper", "vabc_vs_paper")}
    fmt |= {c: "{:.3f}" for c in ("sharpness", "n_eff", "P(g>0.75)", "winrate")}
    fmt |= {"geomean_eta": "{:.1e}"}
    display(tab.style.format({k: v for k, v in fmt.items() if k in tab}, na_rep="-").hide(axis="index"))"""

ZIP = r"""# bundle the outputs for download (Colab)
import shutil
archive = shutil.make_archive(os.path.join("/tmp", f"gfp_{TAG}_output"), "zip", OUT_DIR)
print("bundled:", archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)"""

FIGURE_GUIDE = r"""## The figures

* **scores**: the final score of each schedule (large markers = mean, small = seeds)
  for the one-step actor $\pi_\theta$ (the policy GFP deploys) and VaBC $\pi_\omega$.
  The vertical lines are the authors' published results: GFP at its tuned constant
  $\eta^*$, FQL and ReBRAC.
* **on_eta_axis**: the same scores placed at each schedule's geometric-mean $\eta$,
  on the axes of the paper's Fig. 4; the star is the paper's constant-$\eta^*$ result.
* **learning_curves**: score at every evaluation.
* **eta_traces**: what each schedule did: the $\eta$ it used, and the filter that
  produced. Sharpness 0 means every weight is ½ (no filtering), 1 means a hard 0/1
  mask; $n_{\rm eff}$ is the fraction of the batch VaBC effectively trains on;
  $P(g_\eta>\delta)$ is the authors' own diagnostic (their Fig. 4b/d) over time."""

# ---------------------------------------------------------------------------
# 01: the Fig. 4 tasks, reduced budget
# ---------------------------------------------------------------------------
A = [md(r"""# Variable temperature $\eta$ on the tasks of the authors' Fig. 4

""" + PAPER + r"""

**Here:** the two tasks of the authors' temperature study (Sec. 4.2, Fig. 4),
`puzzle-4x4-noisy-singletask-task3-v0` and `cube-double-noisy-singletask-task2-v0`
(OGBench, 1M transitions each, highly suboptimal data), trained **only with
variable temperatures**: six schedules, defined below. Their constant-$\eta$
reference is the authors' own published result at the tuned $\eta^*$
(8 seeds, $10^6$ steps).

**Budget.** The paper trains $10^6$ steps; this notebook defaults to $10^5$ (`SCOPE`
below), which ranks schedules but gives lower absolute success rates than the
paper's. Every run records that deviation.

**Running it.** Colab: *Runtime → Change runtime type → GPU*, then *Run all*.""" ),
     code(BOOTSTRAP),
     code(r"""# --- the dial ----------------------------------------------------------------
SCOPE = os.environ.get("GFP_SCOPE", "quick")   # "smoke" | "quick" | "standard"
SCHEDULES = None        # None = all six; or a subset of the names printed in Sec. 2
TASKS = ("puzzle-4x4-noisy-singletask-task3-v0", "cube-double-noisy-singletask-task2-v0")
TAG = "fig4tasks"

""" + OUTDIR + r"""

import jax
from gfp_eta.config import PRESETS
HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
PLANS = {
    # proves the pipeline end to end on a CPU (~20 min). NOT an experiment.
    "smoke":    dict(preset="smoke", seeds=(0,), checkpoint=200,
                     overrides=dict(offline_steps=400, eval_interval=400, log_interval=20,
                                    eval_episodes=4, n_eval_envs=2)),
    # 1e5 steps, 1 seed: 12 runs
    "quick":    dict(preset="fig4_1e5", seeds=(0,), checkpoint=25_000, overrides={}),
    # 2e5 steps, 3 seeds: 36 runs, several sessions (keep OUT_DIR on Drive)
    "standard": dict(preset="fig4_2e5", seeds=(0, 1, 2), checkpoint=25_000, overrides={}),
}
if not HAS_GPU and SCOPE != "smoke":
    print("!! no GPU: dropping to SCOPE='smoke'. Runtime -> Change runtime type -> GPU.")
    SCOPE = "smoke"
PLAN = PLANS[SCOPE]
RUNS_DIR, FIG_DIR, TAB_DIR = (os.path.join(OUT_DIR, d) for d in ("runs", "figures", "tables"))
print(f"SCOPE={SCOPE}: {PRESETS[PLAN['preset']].deviations}")
print(f"outputs -> {OUT_DIR}")"""),
     code(IMPORTS),
     md(r"""---
## 1. The authors' setting for these tasks

Per-task hyperparameters from `src/upstream/hyperparams/gfp_params.csv` (the file
behind every number in the paper); published scores from
`src/upstream/results/per_task/` (8 seeds, $10^6$ steps)."""),
     code(PROTOCOL),
     md("---\n## 2. The six temperature schedules\n\n" + SCHEDULES),
     code(SELECT),
     code(r"""run_plan(pairs, per_run_progress=False)"""),
     md("---\n## 3. Results\n\n" + FIGURE_GUIDE),
     code(LOAD),
     code(FIGS),
     code(TABLE),
     md(r"""## Reading it

* `actor_vs_paper` compares a schedule with the authors' tuned constant $\eta^*$ —
  but theirs is at $10^6$ steps and 8 seeds. At $10^5$ steps every schedule is
  expected to sit below it; **rank the schedules against each other**, and read the
  gap to the paper as the cost of the budget.
* A difference between two schedules smaller than the paper's seed std (Sec. 1)
  is not a difference.
* The $\eta$ traces and filter statistics are budget-robust: the filter settles long
  before the scores do."""),
     code(ZIP)]
write(A, NB / "01_variable_eta_fig4_tasks.ipynb")

# ---------------------------------------------------------------------------
# 02: pen-human, the authors' smallest dataset, full budget
# ---------------------------------------------------------------------------
B = [md(r"""# Variable temperature $\eta$ on pen-human, the smallest dataset of the paper

""" + PAPER + r"""

**Here:** `D4RL/pen/human-v2` (Adroit, via Minari): **5,000 transitions** from 25
human demonstrations, the smallest dataset in the paper's 144 tasks. A 24-D
dexterous hand must rotate a pen to a target orientation; episodes last 200 steps.
The authors' tuned values: $\alpha=3$, $\eta^*=10^{-6}$ (a hard-mask filter), and
GFP reaches $50.1\pm6.3$ (normalised score) where FQL gets $11.5$.

Trained **only with variable temperatures** (six schedules, below), each **from
scratch at the paper's full budget**: $10^6$ gradient steps, 100 evaluation
episodes, final score = the last evaluation, exactly as the authors' `main.py`.

**Cost.** A small dataset does not make training cheaper: each step samples one
minibatch of 256 whatever the dataset size, so a run costs what a $10^6$-step run
costs anywhere — a few hours on a Colab T4 (the first run prints its measured
speed). Six schedules are therefore **several Colab sessions**: put `OUT_DIR` on
Drive. Finished runs are skipped and an interrupted run resumes from its last
checkpoint (every 50,000 steps), bit for bit."""),
     code(BOOTSTRAP),
     code(r"""# --- the dial ----------------------------------------------------------------
SCOPE = os.environ.get("GFP_SCOPE", "paper")   # "smoke" | "paper"
SCHEDULES = None        # None = all six; or a subset of the names printed in Sec. 2
SEEDS = (0,)            # the paper uses 8
TASKS = ("D4RL/pen/human-v2",)
TAG = "penhuman"

""" + OUTDIR + r"""

import jax
from gfp_eta.config import PRESETS
HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
PLANS = {
    # proves the pipeline end to end on a CPU (~10 min). NOT an experiment.
    "smoke": dict(preset="smoke", seeds=(0,), checkpoint=200,
                  overrides=dict(offline_steps=600, eval_interval=300, log_interval=20,
                                 eval_episodes=4, n_eval_envs=2)),
    # the paper's budget: 1e6 steps, 100 episodes, checkpoint every 5e4 steps
    "paper": dict(preset="minari_paper", seeds=SEEDS, checkpoint=50_000, overrides={}),
}
if not HAS_GPU and SCOPE != "smoke":
    print("!! no GPU: dropping to SCOPE='smoke'. Runtime -> Change runtime type -> GPU.")
    SCOPE = "smoke"
PLAN = PLANS[SCOPE]
RUNS_DIR, FIG_DIR, TAB_DIR = (os.path.join(OUT_DIR, d) for d in ("runs", "figures", "tables"))
print(f"SCOPE={SCOPE}: {PRESETS[PLAN['preset']].deviations}")
print(f"outputs -> {OUT_DIR}")"""),
     code(IMPORTS),
     md("---\n## 1. The authors' setting for pen-human"),
     code(PROTOCOL),
     md("---\n## 2. The six temperature schedules\n\n" + SCHEDULES + r"""

On pen-human $\eta^*=10^{-6}$, so the oscillation is centred there (its cold phases
reach $3\cdot10^{-8}$); the two anneals span $10^{-1}$–$10^{-5}$ as on every task,
which makes them *warmer* on average than the authors' choice."""),
     code(SELECT),
     code(r"""# one run at a time, with progress; re-run this cell to continue after a disconnect
run_plan(pairs, per_run_progress=True)"""),
     md("---\n## 3. Results\n\n" + FIGURE_GUIDE + r"""

These cells plot whatever has finished, so they can be run after the first
schedule completes and again at the end."""),
     code(LOAD),
     code(FIGS),
     code(TABLE),
     md(r"""## Reading it

* This is the paper's budget, so `actor_vs_paper` is a like-for-like comparison with
  the authors' tuned constant $\eta^*$ — up to seeds: theirs is a mean over 8, the
  paper's std is about 6 points, and a single-seed difference smaller than that is
  noise. Add seeds to `SEEDS` to tighten it.
* With 5,000 transitions the critic sees each state many times; the win rate and
  sharpness traces show how quickly the filter saturates on such small data."""),
     code(ZIP)]
write(B, NB / "02_variable_eta_pen_human.ipynb")

# ---------------------------------------------------------------------------
# 03: latent-action GFP, variable eta, against raw-action GFP
# ---------------------------------------------------------------------------
L = []
L.append(md(r"""# GFP in a latent action space with convex support, with variable $\eta$

**Hypothesis.** GFP's VaBC policy is a flow-matching model on raw actions. Flow
matching transports $x_0\sim\mathcal N(0,I)$ to a dataset action along straight
lines, and the learned velocity averages over every line through a point, so
when the support of $a\mid s$ is **not convex** (separated modes, a ring, an L)
probability mass integrates into the space *between* modes. The model is
biased toward the convex hull of the support, which is exactly where the
out-of-distribution actions lie.

**Method.** Do not flow-match $a\mid s$ directly. First learn a conditional VAE
$q(z\mid s,a)$, $a=D(s,z)$ whose latent actions fill a **convex box**
$[-c,c]^L$ (the KL term spreads the data over the box, so the box *is* the
support, and every point of it decodes to an in-support action). Then run the
authors' GFP, unchanged, on the latent action $u=\mu(s,a)/c\in[-1,1]^L$ (the
box GFP already clips to), and decode $a=D(s,cu)$ only when acting. This is the
latent action space of PLAS (Zhou et al., CoRL 2020) with GFP's guided flow
inside it.

| | |
|---|---|
| §1 | the premise, tested in 2-D on a CPU: does flow matching leak into the hull, and does the latent box stop it? |
| §2 | the six **variable-temperature** schedules of notebook 01, trained from scratch on the Fig. 4 tasks **twice**: with raw actions and in the latent box |
| §3 | raw vs latent, schedule by schedule: scores, learning curves, the filter each produced |

Everything that is not the action space is the authors' and identical to
raw-action GFP: same `gfp_eta.train` loop, same `GFPAgent`, same CSV
hyperparameters (applied to the latent action -- one more thing to keep in
mind), same evaluation. The raw-action runs are exactly notebook 01's: with the
same `OUT_DIR` and `SCOPE` they are found on disk and not retrained."""))
L.append(code(BOOTSTRAP))
L.append(code(r"""# --- the dial ----------------------------------------------------------------
SCOPE = os.environ.get("GFP_SCOPE", "quick")   # "smoke" | "quick" | "standard"
SCHEDULES = None          # None = all six; or a subset of the names printed in Sec. 2
RUN_RAW_BASELINE = True   # the raw-action runs (notebook 01's; skipped if on disk)
TASKS = ("puzzle-4x4-noisy-singletask-task3-v0", "cube-double-noisy-singletask-task2-v0")
TAG = "latent"

""" + OUTDIR + r"""

import jax
from gfp_eta.config import PRESETS
HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
PLANS = {
    # proves the pipeline end to end on a CPU. NOT an experiment.
    "smoke":    dict(preset="smoke", seeds=(0,), checkpoint=200,
                     overrides=dict(offline_steps=400, eval_interval=400, log_interval=20,
                                    eval_episodes=4, n_eval_envs=2)),
    # 1e5 steps, 1 seed: 12 latent runs (+12 raw, shared with notebook 01)
    "quick":    dict(preset="fig4_1e5", seeds=(0,), checkpoint=25_000, overrides={}),
    # 2e5 steps, 3 seeds: 36 + 36 runs, several sessions (keep OUT_DIR on Drive)
    "standard": dict(preset="fig4_2e5", seeds=(0, 1, 2), checkpoint=25_000, overrides={}),
}
if not HAS_GPU and SCOPE != "smoke":
    print("!! no GPU: dropping to SCOPE='smoke'. Runtime -> Change runtime type -> GPU.")
    SCOPE = "smoke"
PLAN = PLANS[SCOPE]
RUNS_DIR, FIG_DIR, TAB_DIR = (os.path.join(OUT_DIR, d) for d in ("runs", "figures", "tables"))
print(f"SCOPE={SCOPE}: {PRESETS[PLAN['preset']].deviations}")
print(f"outputs -> {OUT_DIR}")"""))
L.append(code(r"""import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt

from gfp_eta import analysis, plotting, variable_viz as V
from gfp_eta.experiments import plan, run_plan
from latent_gfp import figures as LF, toy
from latent_gfp.experiments import default_vae_dir, plan_latent, run_latent, tag_for
from latent_gfp.vae import VAEConfig

plotting.style()
VAE = VAEConfig()                 # latent dim 2x action dim, beta=0.01, box from the data
VAE_DIR = default_vae_dir(OUT_DIR)
LAT_FIG = os.path.join(FIG_DIR, "latent")
for d in (RUNS_DIR, TAB_DIR, LAT_FIG):
    os.makedirs(d, exist_ok=True)
print(VAE)

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(LAT_FIG, f"{name}.{ext}"), bbox_inches="tight")
    print(f"saved {LAT_FIG}/{name}.png")"""))
L.append(md(r"""---
## 1. The premise, in 2-D

One state; actions on a ring, or in four separated clusters. Both models use the
authors' `ActorVectorField`, their flow-matching loss (unweighted, i.e. GFP's
VaBC at high temperature) and their 10-step Euler sampler. "Off-support" is the
fraction of samples farther than 0.08 from every dataset action; "in hull gap"
the fraction in the ring's hole / between the clusters, where the data has none.
About 2 minutes on a CPU."""))
L.append(code(r"""toy_res = [toy.run(k, vae_cfg=VAEConfig(hidden_dims=(256, 256), steps=6000))
           for k in ("ring", "clusters")]
fig = toy.plot(toy_res); save(fig, "toy_convex_hull"); plt.show()
toy_tab = pd.DataFrame([{k: v for k, v in r.items() if isinstance(v, (float, str))} for r in toy_res])
toy_tab.to_csv(os.path.join(TAB_DIR, "latent_toy.csv"), index=False)
display(toy_tab)"""))
L.append(md(r"""**The KL weight matters.** With PLAS's $\beta=0.5$ the posterior collapses
on actions in $[-1,1]$ (the decoder returns the mean, and nearly every sample
lands in the hull -- worse than raw flow matching). $\beta=0.01$ is the default
here; the cell below re-runs the sweep that chose it."""))
L.append(code(r"""rows = []
for beta in (0.5, 0.05, 0.01, 0.002):
    for k in ("ring", "clusters"):
        r = toy.run(k, vae_cfg=VAEConfig(hidden_dims=(256, 256), steps=6000, beta=beta))
        rows.append(dict(beta=beta, support=k, raw_off_support=r["raw_off_support"],
                         latent_off_support=r["latent_off_support"],
                         latent_in_hull_gap=r["latent_in_hull_gap"], kl=r["vae"]["kl_final"]))
beta_tab = pd.DataFrame(rows); beta_tab.to_csv(os.path.join(TAB_DIR, "latent_toy_beta.csv"), index=False)
display(beta_tab.style.format({c: "{:.3f}" for c in beta_tab.columns if c not in ("beta", "support")}))"""))
L.append(md("---\n## 2. Training: six variable-temperature schedules, raw and latent\n\n" + SCHEDULES + r"""

One VAE per (task, seed) is trained first (10 % of the RL budget, cached in
`OUT_DIR/vae`) and shared by all six schedules, so they are compared on a fixed
action representation. Unfinished runs resume from their last checkpoint."""))
L.append(code(r"""kw = dict(preset=PLAN["preset"], seeds=PLAN["seeds"], save_dir=RUNS_DIR,
          checkpoint_interval=PLAN["checkpoint"], **PLAN["overrides"])
raw_pairs = plan("fig4_variable", TASKS, **kw)
lat_pairs = plan_latent("fig4_variable", TASKS, VAE, **kw)
print("available schedules:", sorted({e.describe() for _, e in lat_pairs}))
if SCHEDULES is not None:
    raw_pairs = [(r, e) for r, e in raw_pairs if e.describe() in SCHEDULES]
    lat_pairs = [(r, e) for r, e in lat_pairs if e.describe() in SCHEDULES]
print(f"{len(raw_pairs)} raw + {len(lat_pairs)} latent runs (finished ones are skipped)")"""))
L.append(code(r"""if RUN_RAW_BASELINE:
    run_plan(raw_pairs, per_run_progress=False)
run_latent(lat_pairs, VAE, vae_dir=VAE_DIR)"""))
L.append(md(r"""---
## 3. Raw vs latent

* **raw_vs_latent**: each schedule's final score with raw actions (filled) and in
  the latent box (hollow), for the deployed actor and for VaBC, against the
  authors' published GFP / FQL / ReBRAC results.
* **learning curves** and **$\eta$ traces** of the latent runs (the raw ones are in
  notebook 01).
* **filter_raw_vs_latent**: the same schedule, the filter it produced in each
  space -- sharpness, the authors' $P(g_\eta>0.75)$, and the win rate $p$. A
  latent critic that over-values points away from the data shows as a win rate
  near 0 (the actor "always beats" the dataset)."""))
L.append(code(r"""logs = [l for l in analysis.load_logs(RUNS_DIR)
        if l["run_config"]["dataset_id"] in TASKS and l["run_config"]["preset"] == PLAN["preset"]
        and l["eta_config"]["mode"] != "constant"
        and l["run_config"].get("tag", "") in ("", tag_for(VAE))]
runs, evals, metrics = (analysis.runs_frame(logs), analysis.evals_frame(logs),
                        analysis.metrics_frame(logs))
print(runs.groupby(["action_space"]).size().to_string())
display(LF.vae_table(logs))"""))
L.append(code(r"""lat = lambda df: df[df.action_space == "latent_vae"]
for t in TASKS:
    if not (runs.dataset == t).any():
        print(f"no finished runs for {t} yet"); continue
    name = analysis.short_name(t)
    fig = LF.raw_vs_latent(runs, t); save(fig, f"{name}_raw_vs_latent"); plt.show()
    if (lat(evals).dataset == t).any():
        fig = V.learning_curves(lat(evals), t); fig.suptitle(f"{name}, latent box", y=1.02)
        save(fig, f"{name}_latent_learning_curves"); plt.show()
        fig = V.eta_traces(lat(metrics), t); save(fig, f"{name}_latent_eta_traces"); plt.show()
    fig = LF.filter_raw_vs_latent(metrics, t); save(fig, f"{name}_filter_raw_vs_latent"); plt.show()"""))
L.append(code(r"""cmp = LF.comparison_table(runs)
cmp.to_csv(os.path.join(TAB_DIR, "latent_vs_raw_variable.csv"), index=False)
display(cmp.style.format(precision=1, na_rep="-").hide(axis="index"))"""))
L.append(md(r"""## Reading it

* The comparison that tests the hypothesis is **latent vs raw for the same
  schedule, same budget, same seeds**, on both tasks (`*_latent_minus_raw`). A
  difference smaller than the seed spread (the published std, notebook 01 Sec. 1)
  is not a difference.
* The toy shows the cost as well as the benefit: the latent model stays on the
  support but is **under-dispersed** (the ring comes out thinner than the
  data). On a task, that would show as VaBC that is safe but less diverse.
* $\alpha$ and the schedules' settings were made for raw actions (the oscillation is
  centred on the authors' raw-action $\eta^*$). In the latent box they are a
  reasonable start, not an optimum."""))
L.append(code(ZIP))
write(L, NB / "03_latent_convex_support_gfp.ipynb")
