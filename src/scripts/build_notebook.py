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

BOOTSTRAP = r"""# --- bootstrap: find the project (folder, uploaded zip, or GitHub) and install -
import glob, importlib.util, os, pathlib, subprocess, sys, zipfile

MARKER = "src/gfp_eta/agent.py"
REPO_URL = "https://github.com/MB-2-jpg/Offline_RL_GFP.git"
ZIP_PLACES = ("/content/*.zip", "./*.zip", "../*.zip", "/workspace/*.zip",
              "/content/drive/MyDrive/*.zip", os.path.expanduser("~/*.zip"))

def find_repo():
    here = pathlib.Path.cwd().resolve()
    for cand in [here, *here.parents][:4] + [pathlib.Path("/content/Offline_RL_GFP")]:
        if (cand / MARKER).exists():
            return cand
    for pattern in ZIP_PLACES:                       # an uploaded zip of the project
        for z in sorted(glob.glob(pattern)):
            try:
                with zipfile.ZipFile(z) as zf:
                    hits = [n for n in zf.namelist() if n.endswith(MARKER)]
                    if not hits:
                        continue
                    dest = pathlib.Path("/content" if os.path.isdir("/content") else ".").resolve()
                    print(f"extracting {z} -> {dest}")
                    zf.extractall(dest)
                    return (dest / hits[0][: -len(MARKER)]).resolve()
            except zipfile.BadZipFile:
                continue
    return None

REPO = find_repo()
if REPO is None:                                     # last resort: the public repository
    dest = pathlib.Path("/content/Offline_RL_GFP" if os.path.isdir("/content") else "Offline_RL_GFP")
    print(f"no project folder or zip found; cloning {REPO_URL} -> {dest}")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(dest)], check=True)
    REPO = dest.resolve()

SRC = REPO / "src"
sys.path.insert(0, str(SRC))
os.chdir(REPO)
IN_COLAB = "google.colab" in sys.modules
print(f"project: {REPO}\ncolab  : {IN_COLAB}")

missing = [m for m in ("jax", "flax", "optax", "ogbench", "minari", "gymnasium_robotics", "omegaconf")
           if importlib.util.find_spec(m) is None]
if IN_COLAB or missing:
    print(f"\ninstalling (3-5 min; idempotent){' -- missing: ' + ', '.join(missing) if missing else ''}")
    r = subprocess.run(["bash", str(SRC / "scripts/setup_colab.sh")])
    if r.returncode != 0:
        raise SystemExit("setup incomplete: read the fix printed above, then Run all again.")

# MuJoCo's OpenGL backend. Evaluation never renders, but MUJOCO_GL=egl on a
# machine without the EGL library crashes environment creation. So test, in a
# fresh process, which setting lets the real evaluation environments run.
PROBE = (
    "import gymnasium, gymnasium_robotics, ogbench\n"
    "gymnasium.register_envs(gymnasium_robotics)\n"
    "for e in (gymnasium.make('AdroitHandPen-v1'),\n"
    "          ogbench.make_env_and_datasets('cube-double-play-singletask-task2-v0', env_only=True)):\n"
    "    e.reset(seed=0); e.step(e.action_space.sample()); e.close()\n")
if "MUJOCO_GL" not in os.environ:
    for gl in ("egl", "osmesa", None):
        env = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
        if gl:
            env["MUJOCO_GL"] = gl
        if subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True).returncode == 0:
            if gl:
                os.environ["MUJOCO_GL"] = gl
            break
    else:
        raise SystemExit("no MuJoCo setting can run the evaluation environments here; "
                         "try: apt-get install -y libegl1 libgl1 libosmesa6, then Run all again")
print(f"MUJOCO_GL: {os.environ.get('MUJOCO_GL', '(unset: no rendering backend, none needed)')}")"""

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
    # stop rather than quietly run a toy-sized "experiment": say which case it is
    import shutil as _sh
    has_nvidia = _sh.which("nvidia-smi") is not None
    raise SystemExit(
        f"!! no GPU visible to JAX (jax {jax.__version__}, devices {jax.devices()}).\n"
        + ("   A GPU is attached but JAX cannot use it (its CUDA build was replaced during the install).\n"
           "   Fix: Runtime -> Restart session, then Run all (the install is skipped the second time)."
           if has_nvidia else
           "   This runtime has no GPU. Fix: Runtime -> Change runtime type -> T4 GPU, then Run all.\n"
           "   (If Colab offers no GPU, the free quota is used up for now.)")
        + "\n   To check the pipeline on a CPU on purpose, set SCOPE = 'smoke' above.")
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
    # stop rather than quietly run a toy-sized "experiment": say which case it is
    import shutil as _sh
    has_nvidia = _sh.which("nvidia-smi") is not None
    raise SystemExit(
        f"!! no GPU visible to JAX (jax {jax.__version__}, devices {jax.devices()}).\n"
        + ("   A GPU is attached but JAX cannot use it (its CUDA build was replaced during the install).\n"
           "   Fix: Runtime -> Restart session, then Run all (the install is skipped the second time)."
           if has_nvidia else
           "   This runtime has no GPU. Fix: Runtime -> Change runtime type -> T4 GPU, then Run all.\n"
           "   (If Colab offers no GPU, the free quota is used up for now.)")
        + "\n   To check the pipeline on a CPU on purpose, set SCOPE = 'smoke' above.")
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
    # stop rather than quietly run a toy-sized "experiment": say which case it is
    import shutil as _sh
    has_nvidia = _sh.which("nvidia-smi") is not None
    raise SystemExit(
        f"!! no GPU visible to JAX (jax {jax.__version__}, devices {jax.devices()}).\n"
        + ("   A GPU is attached but JAX cannot use it (its CUDA build was replaced during the install).\n"
           "   Fix: Runtime -> Restart session, then Run all (the install is skipped the second time)."
           if has_nvidia else
           "   This runtime has no GPU. Fix: Runtime -> Change runtime type -> T4 GPU, then Run all.\n"
           "   (If Colab offers no GPU, the free quota is used up for now.)")
        + "\n   To check the pipeline on a CPU on purpose, set SCOPE = 'smoke' above.")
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

# ---------------------------------------------------------------------------
# 04: experiment 1 -- decaying temperature on pen-human vs the authors' eta*
# ---------------------------------------------------------------------------
E1 = []
E1.append(md(r"""# Experiment 1 — a decaying guidance temperature on pen-human

**Question.** Can a guidance temperature that changes during training beat the
authors' tuned constant $\eta^*$, on the smallest dataset of the paper?

**Task.** `D4RL/pen/human-v2`: 25 human demonstrations (5,000 transitions) of a
24-joint robot hand rotating a pen to a target orientation. Score = normalised
return (0 = random, 100 = expert). The authors' tuned values: $\alpha=3$,
$\eta^*=10^{-6}$; their GFP reaches **$50.1\pm6.3$** (actor, 8 seeds).

**Protocol.** Exactly the authors' training — their `GFPAgent`, their per-task
hyperparameters (`gfp_params.csv`), $10^6$ gradient steps, batch 256, 100
evaluation episodes, final score = the last evaluation — **except $\eta(t)$**:

Three functions of time, against the authors' constant:

| run | $\eta(t)$ |
|---|---|
| baseline | $\eta^*$ — the authors' training, re-run here with the same seeds |
| (a) | $5\,\eta^*\,e^{-t/\tau}\,\lvert\cos\omega t\rvert$ — decaying, oscillating |
| (b) | $5\,\eta^*\,e^{-t/\tau}$ — decaying |
| (c) | $\eta^*\,(\eta_0/\eta^*)^{e^{-t/\tau_c}}$, $\eta_0=0.1$ — decaying in log space, from soft to $\eta^*$ |

**Reading $\eta$.** $g=\sigma(\lambda\Delta Q/\eta)$: a *small* $\eta$ is a *sharp*
filter (strong guidance), a large $\eta$ gives $g\approx\frac12$ for every action
(no guidance). (a) and (b) start at $5\eta^*$ — softer than the authors — while
$Q$ is still unreliable, and end much sharper: $\tau=2\cdot10^5$ steps, so
$\eta$ crosses $\eta^*$ at $t=\tau\ln5\approx3.2\cdot10^5$ and ends at
$5\eta^*e^{-5}\approx3\cdot10^{-8}$. $\omega=2\pi/2000$ rad/step: $\lvert\cos\omega t\rvert$
has period 1,000 steps, $\omega\tau\approx630\gg1$.

**One caveat, visible in Sec. 2.** On pen-human $\eta^*=10^{-6}$ already lies in the
paper's *binary-filter* regime ($\eta\le10^{-5}$, their Fig. 4), and (a), (b) stay
below $5\cdot10^{-6}$: they mostly re-weight a filter that is already a hard
mask. (c) is the same idea — weak guidance first, strong at the end — across
the paper's whole range: soft ($\eta\ge10^{-2}$) for the first ~20k steps,
moderate around 50k, binary from ~150k on. It is the one of the three that
actually changes the filter's regime, so it answers the question if (a) and
(b) turn out indistinguishable from the baseline.

**Cost.** A run is $10^6$ steps — a few hours on a Colab T4, whatever the
dataset size. 4 runs × 3 seeds is several sessions: put `OUT_DIR` on Drive;
finished runs are skipped, interrupted ones resume from their last checkpoint."""))
E1.append(code(BOOTSTRAP))
E1.append(code(r"""# --- the dial ----------------------------------------------------------------
SCOPE = os.environ.get("GFP_SCOPE", "paper")   # "smoke" | "paper"
# the paper uses 8; fewer than 3 cannot separate a few points from noise.
# GFP_SEEDS="1" runs one seed: give each GPU of a pod its own seed.
SEEDS = tuple(int(s) for s in os.environ.get("GFP_SEEDS", "0,1,2").split(","))
RUNS = None             # None = baseline + (a) + (b) + (c); or a subset of the labels printed in Sec. 2
TASK = "D4RL/pen/human-v2"
TAU = 200_000.0         # (a), (b): exp(-t/tau)
OMEGA = 2 * 3.141592653589793 / 2000.0   # (a): |cos(omega t)|, period 1000 steps
TAG = "exp1"

""" + OUTDIR + r"""

import jax
from gfp_eta.config import PRESETS
HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
PLANS = {
    # proves the pipeline end to end on a CPU (~15 min). NOT an experiment.
    "smoke": dict(preset="smoke", seeds=(0,), checkpoint=200,
                  overrides=dict(offline_steps=600, eval_interval=300, log_interval=20,
                                 eval_episodes=4, n_eval_envs=2)),
    # the authors' budget. log_interval 4,996 (not 5,000) so the logged steps
    # drift through the 1,000-step |cos| cycle instead of always hitting one phase.
    "paper": dict(preset="minari_paper", seeds=SEEDS, checkpoint=50_000,
                  overrides=dict(log_interval=4_996)),
}
if not HAS_GPU and SCOPE != "smoke":
    # stop rather than quietly run a toy-sized "experiment": say which case it is
    import shutil as _sh
    has_nvidia = _sh.which("nvidia-smi") is not None
    raise SystemExit(
        f"!! no GPU visible to JAX (jax {jax.__version__}, devices {jax.devices()}).\n"
        + ("   A GPU is attached but JAX cannot use it (its CUDA build was replaced during the install).\n"
           "   Fix: Runtime -> Restart session, then Run all (the install is skipped the second time)."
           if has_nvidia else
           "   This runtime has no GPU. Fix: Runtime -> Change runtime type -> T4 GPU, then Run all.\n"
           "   (If Colab offers no GPU, the free quota is used up for now.)")
        + "\n   To check the pipeline on a CPU on purpose, set SCOPE = 'smoke' above.")
PLAN = PLANS[SCOPE]
RUNS_DIR, FIG_DIR, TAB_DIR = (os.path.join(OUT_DIR, d) for d in ("runs", "figures", "tables"))
print(f"SCOPE={SCOPE}: {PRESETS[PLAN['preset']].deviations}")
print(f"outputs -> {OUT_DIR}")"""))
E1.append(code(r"""import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt

from gfp_eta import analysis, plotting, variable_viz as V, exp_schedules as X
from gfp_eta.config import RunConfig, paper_eta, published_hyperparams, published_scores
from gfp_eta.experiments import release_memory
from gfp_eta.train import train

plotting.style()
for d in (RUNS_DIR, FIG_DIR, TAB_DIR):
    os.makedirs(d, exist_ok=True)
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{TAG}_{name}.{ext}"), bbox_inches="tight")
    print(f"saved {FIG_DIR}/{TAG}_{name}.png")

ETA_STAR = paper_eta(TASK)
PUB = published_scores(TASK)
hp = published_hyperparams(TASK)
print(f"authors' setting for {TASK}: alpha={hp['alpha']:g}, eta*={ETA_STAR:g}, "
      f"batch={hp['batch_size']}, steps={hp['offline_steps']:,}")
for k, (m, s, n) in PUB.items():
    print(f"  published {k:20s} {m:5.1f} ± {s:.1f}  ({n} seeds)")"""))
E1.append(md(r"""---
## 2. The three temperature schedules, and the authors' constant

Computed by the training code itself (`gfp_eta.eta.eta_for_step`). Left: the
whole run, over the paper's three regimes (its Fig. 2); for (a) the shaded band
is the range $|\cos|$ sweeps. Right: a zoom where the oscillation is visible."""))
E1.append(code(r"""CFGS = X.schedule_configs(ETA_STAR, tau=TAU, omega=OMEGA)
if RUNS is not None:
    CFGS = {k: v for k, v in CFGS.items() if k in RUNS}
for k, v in CFGS.items():
    print(f"{k:40s} run tag: {v.describe()}")
total = PLAN["overrides"].get("offline_steps", PRESETS[PLAN["preset"]].offline_steps)
fig = X.plot_schedules(CFGS, total, ETA_STAR, zoom_at=int(0.3 * total), zoom_width=max(40, min(4000, total // 10)))
save(fig, "schedules"); plt.show()"""))
E1.append(md(r"""---
## 3. Training

Seed-major order: each seed runs all schedules before the next seed starts, so
every session ends with complete comparisons."""))
E1.append(code(r"""for seed in PLAN["seeds"]:
    for label, cfg in CFGS.items():
        rc = RunConfig(dataset_id=TASK, preset=PLAN["preset"], seed=seed, save_dir=RUNS_DIR,
                       checkpoint_interval=PLAN["checkpoint"], **PLAN["overrides"])
        print(f"\n=== seed {seed} | {label}")
        log = train(rc, cfg, progress=True)
        release_memory()
        f = log.get("final", {})
        print(f"    -> actor {f.get('actor_final', float('nan')):.1f}   VaBC {f.get('vabc_final', float('nan')):.1f}")"""))
E1.append(md(r"""---
## 4. Results

* **compare**: every schedule against the baseline trained here with the same
  seeds (`*_vs_baseline`, Welch's t-test `*_p_value` when there are ≥ 2 seeds) and
  against the paper (`*_vs_paper`).
* **paired differences**: schedule minus baseline, seed by seed. The grey band is
  the paper's own seed spread: a difference inside it is not a difference.
* **scores**, **learning curves**, and **what the filter did** (sharpness, the
  fraction of the batch VaBC trains on, the win rate, the authors' $P(g>\delta)$)."""))
E1.append(code(r"""tags = {v.describe() for v in CFGS.values()}
logs = [l for l in analysis.load_logs(RUNS_DIR)
        if l["run_config"]["dataset_id"] == TASK and l["run_config"]["preset"] == PLAN["preset"]
        and not l["run_config"].get("tag") and l["run_name"].split("__")[2] in tags]
runs, evals, metrics = analysis.runs_frame(logs), analysis.evals_frame(logs), analysis.metrics_frame(logs)
print(f"{len(runs)} finished runs:", runs.groupby('eta_tag').size().to_dict())
cmp = X.compare(runs, TASK, PUB)
cmp.to_csv(os.path.join(TAB_DIR, f"{TAG}_compare.csv"), index=False)
display(cmp.style.format(precision=2, na_rep="-").hide(axis="index"))"""))
E1.append(code(r"""if len(runs):
    fig = X.paired_differences(runs, TASK, PUB); save(fig, "paired_differences"); plt.show()
    fig = V.scores(runs, TASK, include_constant=True); save(fig, "scores"); plt.show()
    fig = V.learning_curves(evals, TASK, include_constant=True); save(fig, "learning_curves"); plt.show()
    fig = V.eta_traces(metrics, TASK, include_constant=True); save(fig, "filter_over_training"); plt.show()"""))
E1.append(md(r"""## Reading it

* **Did a schedule help?** Only if its paired differences are positive for every
  seed and its mean difference is outside the grey band (the paper's seed std);
  with 3 seeds, `p_value` < 0.05 is a further check, not a guarantee.
* **Why (a), (b) may match the baseline**: in the filter panels, the baseline's
  sharpness is ~1 and $P(g>0.01)\approx P(g>0.75)$ — a binary mask. Making $\eta$
  smaller cannot make a binary mask sharper; it only changes the first few
  thousand steps, where $5\eta^*$ is still binary. Run (c) is the one that
  actually changes the regime early on.
* The baseline is the authors' training re-run here; it should land near the
  paper's 50.1. If it does not, every comparison is against this run, not the
  paper's number — same seeds, same hardware, same code."""))
E1.append(code(ZIP))
write(E1, REPO / "temperature_analysis" / "code" / "temperature_experiment.ipynb")

# ---------------------------------------------------------------------------
# 05: experiment 2 -- latent GFP with a two-mode prior, on cube-double-play
# ---------------------------------------------------------------------------
E2 = []
E2.append(md(r"""# Experiment 2 — latent GFP with a two-mode prior

**The bias.** GFP's VaBC policy $\pi_\omega$ is a flow-matching model on raw actions.
Flow matching learns the velocity $v(x,t)=\mathbb E[a-x_0\mid x_t=x]$: the
*average* of all the straight noise-to-action paths that pass through $x$. If in
some state two different actions $a_1$ and $a_2$ are both good, paths toward
$a_1$ and toward $a_2$ cross, their average points between them, and with the
authors' 10 Euler steps part of the probability mass lands near
$\frac{a_1+a_2}{2}$ — an action nobody took. Between two cubes, that grasps
neither.

**The idea.** Do not flow-match the actions. After the authors' training:

1. **pretrain** GFP exactly like the authors (their agent, hyperparameters and
   budget) — this gives a critic $Q$ and an actor $\mu_\theta$;
2. **label** every dataset action with the frozen critic:
   *good* if $g(s,a)>\frac12$, i.e. $Q(s,a)>Q(s,\mu_\theta(s,z))$ (it beats the
   actor's proposal), *bad* otherwise;
3. **VAE only**: encoder $q(z\mid s,a)$, decoder $a=D(s,z)$, with a prior that
   is a **mixture of two Gaussians**: white noise $\mathcal N(+x_1,I)$ for good
   actions, $\mathcal N(-x_1,I)$ for bad ones; then **test the reconstruction**;
4. **post-train a new guiding policy in the latent space**: a velocity field
   $v(s,z_t,t)$ by flow matching from $\mathcal N(0,I)$ to the latent codes,
   weighted like the authors' VaBC loss; to act, integrate it and **decode**.

In the latent space the good actions of a state were pushed into *one*
Gaussian blob — unimodal and convex — so the flow's paths are close to straight
and the sampling is sharper; the decoder, not the flow, carries the
multimodality.

**What it cannot do (and is measured).** The decoder is continuous, and a
continuous map sends a connected blob to a connected set: it must cross the gap
between $a_1$ and $a_2$ *somewhere*. The latent space can make that crossing
thin — little probability — not absent. Sec. 4 measures how much mass each
policy puts between the modes.

**The dataset: `cube-double-play-singletask-task2-v0`** (OGBench; a robot arm
moves two cubes; success rate). Sec. 0 shows why: among the authors' datasets
where similar states recur, it has the most states with **two separated groups
of demonstrated actions** — 5× more than a unimodal cloud of the same shape
would — because its scripted "play" data picks a random cube and target. And
the authors' own numbers already show the bias: on this task their one-step
actor reaches **53.3%**, their flow-matching VaBC **1.8%**."""))
E2.append(code(BOOTSTRAP))
E2.append(code(r"""# --- the dial ----------------------------------------------------------------
SCOPE = os.environ.get("GFP_SCOPE", "paper")   # "smoke" | "paper"
TASK = "cube-double-play-singletask-task2-v0"
SEED = int(os.environ.get("GFP_SEED", "0"))
TAG = "exp2"

""" + OUTDIR + r"""

import jax
from gfp_eta.config import PRESETS
HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
PLANS = {
    # proves the pipeline end to end on a CPU (~15 min). NOT an experiment.
    "smoke": dict(preset="smoke", checkpoint=200, eval_episodes=4,
                  overrides=dict(offline_steps=400, eval_interval=400, log_interval=50,
                                 eval_episodes=4, n_eval_envs=2),
                  vae=dict(hidden_dims=(128, 128), steps=500), flow=dict(steps=400)),
    # pretraining = the authors' budget (1e6 steps, 100 episodes, mean of the
    # evaluations at 80/90/100%); VAE 1e5 steps; latent flow 1e6 steps, the
    # same number of steps the authors' VaBC gets.
    "paper": dict(preset="fig4_paper", checkpoint=50_000, eval_episodes=100, overrides={},
                  vae=dict(steps=100_000), flow=dict(steps=1_000_000)),
}
if not HAS_GPU and SCOPE != "smoke":
    # stop rather than quietly run a toy-sized "experiment": say which case it is
    import shutil as _sh
    has_nvidia = _sh.which("nvidia-smi") is not None
    raise SystemExit(
        f"!! no GPU visible to JAX (jax {jax.__version__}, devices {jax.devices()}).\n"
        + ("   A GPU is attached but JAX cannot use it (its CUDA build was replaced during the install).\n"
           "   Fix: Runtime -> Restart session, then Run all (the install is skipped the second time)."
           if has_nvidia else
           "   This runtime has no GPU. Fix: Runtime -> Change runtime type -> T4 GPU, then Run all.\n"
           "   (If Colab offers no GPU, the free quota is used up for now.)")
        + "\n   To check the pipeline on a CPU on purpose, set SCOPE = 'smoke' above.")
PLAN = PLANS[SCOPE]
RUNS_DIR, FIG_DIR, TAB_DIR = (os.path.join(OUT_DIR, d) for d in ("runs", "figures", "tables"))
print(f"SCOPE={SCOPE}: pretraining {PRESETS[PLAN['preset']].deviations}")
print(f"outputs -> {OUT_DIR}")"""))
E2.append(code(r"""import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt, jax.numpy as jnp

from gfp_eta import analysis, plotting
from gfp_eta.config import RunConfig, build_agent_config, paper_eta, published_scores
from gfp_eta.eta import EtaConfig
from gfp_eta.train import train, load_trained_agent
from latent_gfp import bimodal as B, bimodal_viz as BV, multimodality as M

plotting.style()
for d in (RUNS_DIR, FIG_DIR, TAB_DIR):
    os.makedirs(d, exist_ok=True)
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{TAG}_{name}.{ext}"), bbox_inches="tight")
    print(f"saved {FIG_DIR}/{TAG}_{name}.png")
PUB = published_scores(TASK)
for k, (m, s, n) in PUB.items():
    print(f"published {k:20s} {m:5.1f} ± {s:.1f}  ({n} seeds)")"""))
E2.append(md(r"""---
## 0. Which dataset shows the bias?

For 3,000 random states of each candidate (all from the authors' benchmark),
the actions of the 16 most similar states **from 16 different episodes** —
"what different demonstrations did here". Two corrections matter:

* only states whose neighbours really are similar count (`tight_anchors`,
  neighbour distance < 0.35 of a typical distance): on pen-human and the
  `noisy` datasets almost no state is revisited, so "different actions" there
  mostly means "different states";
* a state counts as **bimodal** only if its actions split into two groups, each
  with ≥ 25% of them, separated by ≥ 3× their spread — two behaviours with an
  empty middle, not one cloud with a stray action — and this is compared with
  a unimodal Gaussian of the same shape (`matched_gaussian`).

Computed offline on all candidates (`output/latent/`); recomputed below on
the chosen dataset, with the states that show it."""))
E2.append(code(r"""survey_dir = REPO / "output" / "latent"
for f in ("multimodality_survey.csv", "balanced_bimodality_survey.csv"):
    p = survey_dir / f
    if p.exists():
        print(f); display(pd.read_csv(p).round(3))"""))
E2.append(code(r"""ds_name = TASK.replace("-singletask", "").rsplit("-task", 1)[0] + "-v0"
import ogbench; ogbench.download_datasets([ds_name])
o, a, e = M.load_for_survey(ds_name)
SURVEY = M.survey(ds_name, o, a, e, n_anchor=3000, seed=0)
rep, BIMODAL_IDX, BIMODAL_LABELS = M.bimodality_report(SURVEY)
print(ds_name, rep)
if BIMODAL_LABELS is not None and len(BIMODAL_IDX):
    sel = np.argsort(-SURVEY["_excess"][BIMODAL_IDX])[:8]
    fig = BV.modes_gallery(SURVEY["_A"][BIMODAL_IDX][sel], BIMODAL_LABELS[sel])
    save(fig, "bimodal_states"); plt.show()
del o, a, e"""))
E2.append(md(r"""---
## 1. Pretraining: the authors' GFP, unchanged

Their agent, their hyperparameters for this task ($\alpha$, $\eta^*$, batch, discount
from `gfp_params.csv`), $10^6$ steps, evaluation as in their `main.py`. The
trained agent is kept: its critic and actor are frozen for the rest."""))
E2.append(code(r"""ETA_STAR = paper_eta(TASK)
RC = RunConfig(dataset_id=TASK, preset=PLAN["preset"], seed=SEED, save_dir=RUNS_DIR,
               checkpoint_interval=PLAN["checkpoint"], save_agent=True, **PLAN["overrides"])
EC = EtaConfig(mode="constant", eta=ETA_STAR)
pre_log = train(RC, EC, progress=True)
f = pre_log["final"]
print(f"\npretrained GFP (authors' protocol): actor {f['actor_final']:.1f}   VaBC {f['vabc_final']:.1f}")
AGENT, DS, N, INFO, MAKE_ENV = load_trained_agent(RC, EC)
AGENT_CFG, _ = build_agent_config(RC)"""))
E2.append(md(r"""---
## 2. The VAE with a two-Gaussian prior (the RL agent is frozen)

Labels: $y=\mathbb 1[\lambda\Delta Q>0]$ from the frozen critic (equivalently
$g>\frac12$ at any $\eta$). Prior: $z\sim\mathcal N(+x_1,I)$ if $y=1$, $\mathcal N(-x_1,I)$
otherwise, $\lVert x_1\rVert=3$ (the two means 6 standard deviations apart).
KL weight $\beta=0.01$ (larger values collapse the posterior on actions in
$[-1,1]$; notebook 03, Sec. 1). Tested on 5% held-out transitions:

* `recon_r2_val`: 1 = perfect reconstruction, 0 = no better than the mean action;
* `label_accuracy_from_latent`: does the side of the latent space ($\pm x_1$)
  recover the critic's label?
* what the critic thinks of actions **decoded from each prior mode**, against
  the dataset's own actions."""))
E2.append(code(r"""LAM_DQ = B.critic_labels(AGENT, DS, N, seed=SEED)
print(f"labels: {np.mean(LAM_DQ > 0):.1%} of dataset actions beat the actor's proposal (good)")
VCFG = B.BimodalVAEConfig(**PLAN["vae"])
MODEL, VP, X1, SPLIT, VHIST = B.train_bimodal_vae(DS, N, LAM_DQ, VCFG, seed=SEED,
                                                   cache_dir=os.path.join(OUT_DIR, "vae"),
                                                   cache_key=pre_log["run_name"])
VMET, VARR = B.vae_report(MODEL, VP, X1, AGENT, DS, LAM_DQ, SPLIT, seed=SEED)
display(pd.Series(VMET).round(4).to_frame("VAE test (held out)"))
fig = BV.vae_figures(VHIST, VARR, X1); save(fig, "vae_tests"); plt.show()"""))
E2.append(md(r"""---
## 3. Post-training: a guiding policy in the latent space

A velocity field $v(s,z_t,t)$ — the authors' `ActorVectorField`, same size and
learning rate as their VaBC — trained by flow matching from $\mathcal N(0,I)$ to
the latent codes $\mu(s,a)$ of the dataset, with the authors' VaBC loss
$\mathbb E[g\,\lVert v-(z_1-z_0)\rVert^2]$ and $g=\sigma(\lambda\Delta Q/\eta^*)$ from the
frozen critic. To act: $z_0\sim\mathcal N(0,I)$, 10 Euler steps (the authors'
`flow_steps`), decode. Evaluated at 80/90/100% of post-training, averaged (the
authors' OGBench rule).

Also evaluated, same evaluator and seeds: the pretrained actor and VaBC, and the
**prior-mode** policy — no flow at all, just decode $z\sim\mathcal N(+x_1,I)$."""))
E2.append(code(r"""LATENTS = B.encode_mean(MODEL, VP, DS["observations"], DS["actions"])
score = B.make_evaluator(TASK, MAKE_ENV, INFO, PLAN["eval_episodes"], seed=SEED + 101)
FCFG = B.LatentFlowConfig(**PLAN["flow"])
LATENT_POLICY, FPARAMS, FHIST, FEVALS = B.train_latent_flow(
    DS, N, LATENTS, LAM_DQ, AGENT_CFG, FCFG, MODEL, VP, seed=SEED, evaluate=score)
PRIOR_POLICY = B.PriorModePolicy(MODEL, VP, X1)

def three(fn):   # three evaluation rounds, as the authors average three checkpoints
    return [B.make_evaluator(TASK, MAKE_ENV, INFO, PLAN["eval_episodes"], seed=SEED + 101 + k)(fn)
            for k in range(3)]
ev_actor, ev_vabc, ev_prior = three(AGENT.sample_actions), three(AGENT.sample_flow_actions), three(PRIOR_POLICY)
rows = [
    ("GFP actor, pretrained here (authors' training)", np.mean(ev_actor), ev_actor),
    ("GFP VaBC, pretrained here (raw-action flow)", np.mean(ev_vabc), ev_vabc),
    ("latent flow policy (post-trained)", np.mean([e["score"] for e in FEVALS]), [e["score"] for e in FEVALS]),
    ("prior mode N(+x1, I), decoded", np.mean(ev_prior), ev_prior),
]
RESULTS = pd.DataFrame([dict(policy=r[0], score=r[1], evals=r[2]) for r in rows])
for k in ("GFP actor (paper)", "GFP VaBC (paper)", "ReBRAC (paper)"):
    if k in PUB:
        RESULTS.loc[len(RESULTS)] = dict(policy=k, score=PUB[k][0], evals=f"± {PUB[k][1]:.1f}, 8 seeds")
RESULTS.to_csv(os.path.join(TAB_DIR, f"{TAG}_scores.csv"), index=False)
display(RESULTS.style.format({"score": "{:.1f}"}).hide(axis="index"))
fig = BV.scores_vs_authors(rows, PUB); save(fig, "scores_vs_authors"); plt.show()"""))
E2.append(md(r"""---
## 4. The bias itself: where do the actions land at bimodal states?

At the states of Sec. 0 where the dataset has two groups of actions, sample 64
actions from each policy and measure how far each lands from the nearest
demonstrated action, in units of the data's own spacing. `off_support` = the
fraction farther than that spacing (the dataset's own action scores ~0 on this
test, `data_rate`). The picture shows the same thing: dataset actions (circles)
and each policy's samples, in the plane of the two groups."""))
E2.append(code(r"""if BIMODAL_LABELS is not None and len(BIMODAL_IDX):
    idx = BIMODAL_IDX[np.argsort(-SURVEY["_excess"][BIMODAL_IDX])][:40]
    A, OBS, ACT = SURVEY["_A"][idx], SURVEY["_obs"][idx], SURVEY["_act"][idx]
    POLICIES = {"GFP VaBC (raw-action flow)": AGENT.sample_flow_actions,
                "latent flow policy": LATENT_POLICY.sample_actions,
                "prior mode": PRIOR_POLICY.sample_actions,
                "GFP actor": AGENT.sample_actions}
    bias = pd.DataFrame([dict(policy=k, **B.off_support_rate(fn, OBS, A, ACT, n_samples=64))
                         for k, fn in POLICIES.items()])
    bias.to_csv(os.path.join(TAB_DIR, f"{TAG}_off_support.csv"), index=False)
    display(bias.round(3))
    fig = BV.samples_at_bimodal_states(A, OBS, POLICIES); save(fig, "samples_at_bimodal_states"); plt.show()
else:
    print("no bimodal states found at this scope")"""))
E2.append(md(r"""## Reading it

* **Did the latent space fix the bias?** Sec. 4: the latent flow's `off_support`
  rate against the raw-action VaBC's, at the very states where the data is
  bimodal, and the picture: VaBC's samples between the two groups, the latent
  policy's on them.
* **Did it help the score?** Sec. 3: latent flow policy vs the pretrained VaBC
  (the policy it replaces, same critic), and vs the authors' actor (the policy
  GFP deploys). One seed: a difference smaller than the paper's std (shown) is
  not a difference.
* **Is the VAE sound?** Sec. 2: `recon_r2_val` close to 1, label accuracy well
  above the share of the majority label, and decoded $+x_1$ samples rated higher by
  the critic than decoded $-x_1$ samples. If the last fails, the two halves of
  the latent space do not mean "good" and "bad", and Sec. 3 inherits that."""))
E2.append(code(ZIP))
write(E2, REPO / "latent_flow_matching" / "code" / "exp2_latent_bimodal_prior.ipynb")

# ---------------------------------------------------------------------------
# 06: the fair test -- does a latent pi_omega give GFP a better actor?
# ---------------------------------------------------------------------------
F = []
F.append(md(r"""# The fair test: does a latent-space $\pi_\omega$ give GFP a better actor?

Experiment 2 compared the latent flow with VaBC *as policies*. But in GFP the
flow policy $\pi_\omega$ is not what is deployed: it **guides**. The actor distils
its samples ($\alpha\,\lVert\mu_\theta(s,z)-\pi_\omega(s,z)\rVert^2$) and, on
cube-double-play (`target_agg = mean`), the critic's Bellman target averages
$Q$ over the actor's and $\pi_\omega$'s next action. So the right question is:
**with a better-guided $\pi_\omega$, is the actor better?**

**Design — two arms, one difference.** Both start from **the same pretrained
agent** (the authors' GFP, $10^6$ steps, their protocol) and train $K$ more
steps with the authors' losses, $\alpha=1$, $\eta^*=0.01$, same seed:

| arm | $\pi_\omega$ during the $K$ steps |
|---|---|
| **A — authors** | their VaBC (raw-action flow), still training |
| **B — latent-guided** | **for the actor's distillation target only**: the latent flow (VAE with the two-Gaussian prior $\mathcal N(\pm x_1, I)$, then a velocity field in its latent space, decoded — frozen) |

The critic's Bellman target keeps the authors' VaBC in **both** arms, so critic
training is identical and only the actor's guidance differs. (A first version
also fed the frozen latent policy's actions into the critic's target: the
critic, never trained on such actions, over-valued them and diverged to NaN
within $2\cdot10^4$ steps — the classic offline-RL extrapolation failure. Each arm
now stops and says so if its training ever goes non-finite.) Checked: arm B's
distillation target equals the latent policy's sample for the same noise $z$,
and the swap leaves the critic and actor parameters untouched. Judged by **the actor**,
mean of the evaluations at 80/90/100% of the $K$ steps, 100 episodes each (the
authors' OGBench rule), over several seeds.

**The prior, fixed first.** In experiment 2 the latent halves did not separate
(label accuracy 0.69 vs 0.65 by chance) because the KL weight 0.01 let
reconstruction win. Here the pull of each code toward its label's mean
($\frac12\lVert\mu-(\pm x_1)\rVert^2$) gets its own weight `beta_mean`, increased
until the halves separate (label accuracy ≥ 0.85) while reconstruction stays
good ($R^2$ ≥ 0.9).

**Also measured: mode coverage** at the states where the data has two groups
of actions — does each policy use **both** groups (coverage 1), drop one
(coverage 0), or land **between** them (the averaging bias)?

**Cost per seed** (Colab T4): pretraining ~95 min — *seed 0 is bundled in the
zip and skipped* — then VAE 10–40 min, latent flow ~35 min, and the two arms
~2 × 25 min. Put `OUT_DIR` on Drive for several seeds; every stage is saved and
skipped when re-run."""))
F.append(code(BOOTSTRAP))
F.append(code(r"""# --- the dial ----------------------------------------------------------------
SCOPE = os.environ.get("GFP_SCOPE", "paper")   # "smoke" | "paper"
SEEDS = tuple(int(s) for s in os.environ.get("GFP_SEEDS", "0,1,2").split(","))
K = int(os.environ.get("GFP_K", "200000"))      # continuation steps for both arms
TASK = "cube-double-play-singletask-task2-v0"
TAG = "fair"

""" + OUTDIR + r"""

import jax
from gfp_eta.config import PRESETS
HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
PLANS = {
    # proves the pipeline end to end on a CPU (~15 min). NOT an experiment.
    "smoke": dict(preset="smoke", checkpoint=200, eval_episodes=2, K=100,
                  overrides=dict(offline_steps=300, eval_interval=300, log_interval=50,
                                 eval_episodes=2, n_eval_envs=2),
                  vae=dict(hidden_dims=(64, 64), steps=300), flow=dict(steps=300), seeds=(0,)),
    "paper": dict(preset="fig4_paper", checkpoint=50_000, eval_episodes=100, K=K, overrides={},
                  vae=dict(steps=100_000), flow=dict(steps=1_000_000), seeds=SEEDS),
}
if not HAS_GPU and SCOPE != "smoke":
    # stop rather than quietly run a toy-sized "experiment": say which case it is
    import shutil as _sh
    has_nvidia = _sh.which("nvidia-smi") is not None
    raise SystemExit(
        f"!! no GPU visible to JAX (jax {jax.__version__}, devices {jax.devices()}).\n"
        + ("   A GPU is attached but JAX cannot use it (its CUDA build was replaced during the install).\n"
           "   Fix: Runtime -> Restart session, then Run all (the install is skipped the second time)."
           if has_nvidia else
           "   This runtime has no GPU. Fix: Runtime -> Change runtime type -> T4 GPU, then Run all.\n"
           "   (If Colab offers no GPU, the free quota is used up for now.)")
        + "\n   To check the pipeline on a CPU on purpose, set SCOPE = 'smoke' above.")
PLAN = PLANS[SCOPE]
RUNS_DIR, FIG_DIR, TAB_DIR = (os.path.join(OUT_DIR, d) for d in ("runs", "figures", "tables"))
FAIR_DIR = os.path.join(OUT_DIR, "fair")
print(f"SCOPE={SCOPE}: seeds {PLAN['seeds']}, K={PLAN['K']:,} continuation steps per arm")
# is the GPU really doing the work? a 4096x4096 matmul takes ~10 ms on a T4, ~1 s on a CPU
import time as _t, jax.numpy as _jnp
_x = _jnp.ones((4096, 4096)); (_x @ _x).block_until_ready(); _t0 = _t.time()
for _ in range(5): (_x @ _x).block_until_ready()
_ms = (_t.time() - _t0) / 5 * 1e3
print(f"JAX backend: {jax.default_backend()}  devices: {jax.devices()}  matmul 4096^2: {_ms:.0f} ms"
      + ("   <-- slow: this is not running on the GPU" if _ms > 200 else ""))
print(f"outputs -> {OUT_DIR}")"""))
F.append(code(r"""import warnings, json, shutil
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt

from gfp_eta import plotting
from gfp_eta.config import RunConfig, build_agent_config, paper_eta, published_scores
from gfp_eta.eta import EtaConfig
from gfp_eta.experiments import release_memory
from gfp_eta.train import train, load_trained_agent
from latent_gfp import bimodal as B, guided as G, multimodality as M

plotting.style(); P = plotting
for d in (RUNS_DIR, FIG_DIR, TAB_DIR, FAIR_DIR):
    os.makedirs(d, exist_ok=True)
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{TAG}_{name}.{ext}"), bbox_inches="tight")
    print(f"saved {FIG_DIR}/{TAG}_{name}.png")

# pretrained agents bundled with the project (seed 0): copy them where train() looks
bundled = REPO / "output" / "pretrained"
if bundled.is_dir() and SCOPE == "paper":
    for run in bundled.iterdir():
        dst = pathlib.Path(RUNS_DIR) / run.name
        if not (dst / "agent.msgpack").exists():
            shutil.copytree(run, dst, dirs_exist_ok=True); print(f"using bundled pretrained run {run.name}")
ETA_STAR = paper_eta(TASK); PUB = published_scores(TASK)
print(f"eta* = {ETA_STAR}; paper: actor {PUB['GFP actor (paper)'][0]:.1f}, VaBC {PUB['GFP VaBC (paper)'][0]:.1f}")"""))
F.append(md(r"""---
## 0. The states where the data has two groups of actions

Used at the end to measure each policy's mode coverage."""))
F.append(code(r"""import ogbench; ogbench.download_datasets(["cube-double-play-v0"])
o, a, e = M.load_for_survey("cube-double-play-v0")
SURVEY = M.survey("cube-double-play-v0", o, a, e, n_anchor=3000, seed=0)
REP, BI_IDX, BI_LAB = M.bimodality_report(SURVEY); del o, a, e
print(REP)
sel = np.argsort(-SURVEY["_excess"][BI_IDX])[:40]
BI_OBS, BI_A, BI_LAB = SURVEY["_obs"][BI_IDX][sel], SURVEY["_A"][BI_IDX][sel], BI_LAB[sel]"""))
F.append(md(r"""---
## 1–4. Per seed: pretrain, VAE (prior checked), latent flow, then the two arms"""))
F.append(code(r"""def run_seed(seed):
    # the budget is part of the name: a smoke result must never stand in for a real one
    # v2: pi_omega swapped for the actor's guidance only (v1 also fed the critic and diverged)
    out = os.path.join(FAIR_DIR, f"seed{seed}__{PLAN['preset']}__K{PLAN['K']}__v2.json")
    if os.path.exists(out):
        print(f"seed {seed}: done ({os.path.basename(out)}), loading"); return json.load(open(out))
    print(f"\n================ seed {seed} ================")
    # 1. the authors' GFP
    rc = RunConfig(dataset_id=TASK, preset=PLAN["preset"], seed=seed, save_dir=RUNS_DIR,
                   checkpoint_interval=PLAN["checkpoint"], save_agent=True, **PLAN["overrides"])
    ec = EtaConfig(mode="constant", eta=ETA_STAR)
    pre = train(rc, ec, progress=True)
    agent, ds, n, info, mk = load_trained_agent(rc, ec)
    acfg, _ = build_agent_config(rc)
    # 2. labels from the frozen critic, VAE with the prior pull increased until it bites
    lam = B.critic_labels(agent, ds, n, seed=seed)
    ok = lambda m: m["label_accuracy_from_latent"] >= 0.85 and m["recon_r2_val"] >= 0.9
    cands = []
    for bm in (0.3, 1.0, 3.0):
        vcfg = B.BimodalVAEConfig(beta_mean=bm, **PLAN["vae"])
        model, vp, x1, split, vhist = B.train_bimodal_vae(ds, n, lam, vcfg, seed=seed,
                                                           cache_dir=os.path.join(OUT_DIR, "vae"),
                                                           cache_key=pre["run_name"])
        vmet, _ = B.vae_report(model, vp, x1, agent, ds, lam, split, seed=seed)
        print(f"    beta_mean={bm}: label accuracy {vmet['label_accuracy_from_latent']:.3f} "
              f"(chance {max(vmet['frac_good_labels'], 1 - vmet['frac_good_labels']):.3f}), "
              f"recon R2 {vmet['recon_r2_val']:.3f}")
        cands.append((bm, model, vp, x1, split, vmet))
        if ok(vmet):
            break
    # the first that separates the halves; if none does, the best reconstruction
    # (a decoder that misplaces actions would guide the actor off the data)
    bm, model, vp, x1, split, vmet = next((c for c in cands if ok(c[5])),
                                           max(cands, key=lambda c: c[5]["recon_r2_val"]))
    print(f"    -> using beta_mean={bm}" + ("" if ok(vmet) else
          "  (no setting separated the halves: the critic's labels carry little signal here)"))
    # 3. the latent flow (the authors' VaBC loss in the latent space)
    lat = B.encode_mean(model, vp, ds["observations"], ds["actions"])
    pol, fparams, _, _ = B.train_latent_flow(ds, n, lat, lam, acfg, B.LatentFlowConfig(**PLAN["flow"]),
                                             model, vp, seed=seed)
    # 4. the two arms, from the same pretrained agent
    score = B.make_evaluator(TASK, mk, info, PLAN["eval_episodes"], seed=seed + 101)
    arms = {}
    for label, start in (("A_authors", agent),
                         ("B_latent", G.LatentGuidedAgent.from_agent(agent, pol.net, fparams, model, vp,
                                                                     pol.flow_steps))):
        trained, rec = G.continue_training(start, ds, n, acfg["batch_size"], PLAN["K"], score, label=label)
        guide = getattr(trained, "sample_latent_actions", trained.sample_flow_actions)
        cov_pi = B.mode_coverage(guide, BI_OBS, BI_A, BI_LAB)
        cov_actor = B.mode_coverage(trained.sample_actions, BI_OBS, BI_A, BI_LAB)
        rec.update(coverage_pi_omega=cov_pi, coverage_actor=cov_actor)
        arms[label] = rec
        release_memory()
    for label, rec in arms.items():
        if rec.get("diverged_at") is not None:
            print(f"    !! arm {label} diverged at step {rec['diverged_at']}: its scores are not a result")
    result = dict(seed=seed, pretrained_actor=pre["final"]["actor_final"],
                  pretrained_vabc=pre["final"]["vabc_final"], vae=vmet, beta_mean=bm, arms=arms)
    json.dump(result, open(out, "w"), indent=1, default=float)
    return result

RESULTS = [run_seed(s) for s in PLAN["seeds"]]"""))
F.append(md(r"""---
## 5. Results

* **the actor of each arm** (the deployed policy), per seed and paired;
* $\pi_\omega$ itself in each arm;
* **mode coverage** at the bimodal states: coverage (1 = both groups used, 0 =
  one dropped) and the fraction of samples *between* the groups."""))
F.append(code(r"""rows = []
for r in RESULTS:
    for arm, rec in r["arms"].items():
        rows.append(dict(seed=r["seed"], arm=arm, actor=rec["actor_final"], pi_omega=rec["pi_omega_final"],
                         diverged_at=rec.get("diverged_at"),
                         cov_pi=rec["coverage_pi_omega"]["coverage"], between_pi=rec["coverage_pi_omega"]["between"],
                         cov_actor=rec["coverage_actor"]["coverage"], between_actor=rec["coverage_actor"]["between"],
                         pretrained_actor=r["pretrained_actor"], label_acc=r["vae"]["label_accuracy_from_latent"]))
T = pd.DataFrame(rows); T.to_csv(os.path.join(TAB_DIR, f"{TAG}_results.csv"), index=False)
display(T.round(3))
summary = T.groupby("arm")[["actor", "pi_omega", "cov_pi", "between_pi", "cov_actor"]].agg(["mean", "std"]).round(2)
display(summary)
w = T.pivot(index="seed", columns="arm", values="actor")
if {"A_authors", "B_latent"} <= set(w.columns):
    d = (w["B_latent"] - w["A_authors"]).dropna()
    print(f"actor, B - A per seed: {np.round(d.values, 1)}  mean {d.mean():+.1f}")
    if len(d) >= 2:
        from scipy.stats import ttest_rel
        print(f"paired t-test p = {ttest_rel(w['B_latent'], w['A_authors']).pvalue:.3f}  ({len(d)} seeds)")"""))
F.append(code(r"""C = {"A_authors": P.ROLE["vabc"], "B_latent": P.CATEGORICAL[2]}
NAME = {"A_authors": "A: authors' VaBC guides", "B_latent": "B: latent flow guides"}
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
ax = axes[0]
for i, arm in enumerate(("A_authors", "B_latent")):
    s = T[T.arm == arm]
    ax.scatter(s.actor, [i] * len(s), s=50, color=C[arm], zorder=3)
    ax.plot([s.actor.mean()] * 2, [i - .3, i + .3], color=C[arm], lw=3)
m, sd = PUB["GFP actor (paper)"][:2]; ax.axvspan(m - sd, m + sd, color=P.INK, alpha=.07, lw=0)
ax.axvline(m, color=P.INK_MUTED, ls="--", lw=1)
ax.set_yticks([0, 1]); ax.set_yticklabels([NAME["A_authors"], NAME["B_latent"]])
P.finish(ax, title="ACTOR success (dots = seeds; band = paper ± std)", xlabel="success rate (%)", legend=False)
ax = axes[1]
for seed, g in T.groupby("seed"):
    g = g.set_index("arm")
    if {"A_authors", "B_latent"} <= set(g.index):
        ax.plot([0, 1], [g.loc["A_authors", "actor"], g.loc["B_latent", "actor"]], "o-", color=P.INK_MUTED)
ax.set_xticks([0, 1]); ax.set_xticklabels(["A", "B"]); ax.set_xlim(-.3, 1.3)
P.finish(ax, title="actor, paired by seed", ylabel="success rate (%)", legend=False)
ax = axes[2]
x = np.arange(2); wdt = .35
for j, (col, lbl) in enumerate((("cov_pi", "coverage of both groups"), ("between_pi", "share between groups"))):
    vals = [T[T.arm == a][col].mean() for a in ("A_authors", "B_latent")]
    ax.bar(x + (j - .5) * wdt, vals, wdt, color=[C["A_authors"], C["B_latent"]], alpha=1 - .45 * j,
           edgecolor=P.INK, lw=.6, label=lbl)
ax.set_xticks(x); ax.set_xticklabels(["π_ω in A", "π_ω in B"]); ax.set_ylim(0, 1)
P.finish(ax, title="π_ω at bimodal states (solid: coverage, light: between)", legend=False)
fig.tight_layout(); save(fig, "actor_and_coverage"); plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
for ax, key in zip(axes, ("actor", "pi_omega")):
    for r in RESULTS:
        for arm, rec in r["arms"].items():
            ev = pd.DataFrame(rec["evals"])
            ax.plot(ev.step, ev[key], "o-", color=C[arm], alpha=.7, label=NAME[arm] if r is RESULTS[0] else None)
    P.finish(ax, title=f"{key} during the K continuation steps", xlabel="continuation step",
             ylabel="success rate (%)", legend=False)
axes[0].legend(fontsize=8)
fig.tight_layout(); save(fig, "continuation_evals"); plt.show()"""))
F.append(md(r"""## Reading it

* **The answer** is the paired actor difference B − A. A positive mean over
  ≥ 3 seeds, larger than the seed-to-seed spread, means the latent $\pi_\omega$
  makes GFP's deployed policy better.
* Arm A is not "the pretrained actor": it trains the same $K$ extra steps,
  so "more training" is not mistaken for "better guidance".
* **Coverage** separates the two ways a flow policy can mishandle two good
  actions: landing *between* them (the averaging bias) or *dropping* one.
* If the prior check printed accuracy < 0.85 for every `beta_mean`, the
  critic's good/bad labels carry little signal on this task (they did in
  experiment 2: Q differences of ~1 in 150), and the latent space cannot be
  organised by them — a result about the labels, not the method."""))
F.append(code(ZIP.replace('f"gfp_{TAG}_output"', 'f"gfp_{TAG}_output"')))
write(F, REPO / "latent_flow_matching" / "code" / "fair_test_latent_guided_actor.ipynb")
