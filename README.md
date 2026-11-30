# Offline RL — Guided Flow Policy and its temperature η

Training the guided flow policy of

> F. Nguimatsia Tiofack, T. Le Hellard, F. Schramm, N. Perrin-Gilbert, J. Carpentier.
> **Guided Flow Policy: Learning from High-Value Actions in Offline Reinforcement Learning.**
> ICLR 2026. [arXiv:2512.03973](https://arxiv.org/abs/2512.03973) (PDF in this repo) ·
> [code](https://github.com/Simple-Robotics/guided-flow-policy)

**with variable temperatures**, from scratch, on the authors' data and with
their code, hyperparameters and evaluation protocol. The authors fix the
guidance temperature η for a whole run and tune it per task; here η changes
during training.

**The two studies, each self-contained (code, results, report):**

| folder | question | outcome |
|---|---|---|
| [`temperature_analysis/`](temperature_analysis/) | can η(t) that decays during training beat the authors' tuned constant η\* on pen-human? | baseline reproduces the paper; 5η\*·e^{−t/τ}·\|cos ωt\| is ahead on both seeds (+3 actor, +4 VaBC) but within seed noise — [report](temperature_analysis/report/temperature_report.pdf) |
| [`latent_flow_matching/`](latent_flow_matching/) | does flow matching in a latent space with a good/bad two-Gaussian prior fix VaBC's averaging of two good actions? | no — and [why it failed](latent_flow_matching/WHY_IT_FAILED.md): the bottleneck was not averaging, and the critic's labels carry ~no signal — [report](latent_flow_matching/results/latent_report.pdf) |

```
src/
  upstream/    the authors' repository, verbatim @ 1abbd5f (nothing edited)
  gfp_eta/     this project: the variable temperature, an OGBench/Minari
               training loop with checkpoint/resume, the figures -- all
               importing upstream/
  latent_gfp/  GFP in a learned latent action space with convex support
  scripts/     Colab setup, environment check, self-test, sweep CLI,
               notebook builder
notebooks/
  01_variable_eta_fig4_tasks.ipynb    variable eta, the 2 tasks of the paper's
                                      Fig. 4 (OGBench), reduced step budget
  02_variable_eta_pen_human.ipynb     variable eta, pen-human (the paper's
                                      smallest dataset), full 1e6-step budget
  03_latent_convex_support_gfp.ipynb  variable eta in a latent action space,
                                      raw vs latent, the Fig. 4 tasks
  00_minari_pilot_eta_analysis.ipynb  an earlier pilot, kept with its outputs
temperature_analysis/                 study 1: code/ (notebook + report script), report/
latent_flow_matching/                 study 2: code/, results/, WHY_IT_FAILED.md
output/
  runs/ figures/ tables/ vae/         written by the notebooks
  latent/                                  the 2-D convex-hull check (CPU)
  minari_pilot/                            figures + CSV from the pilot
```

## The experiments

Every run trains a fresh GFP agent **from scratch** on the authors' dataset,
with the authors' per-task hyperparameters (`gfp_params.csv`) and their
evaluation. Only η differs. The constant-η reference is the authors' own
published result at their tuned η\* (8 seeds, 10⁶ steps, from
`upstream/results/per_task`), together with FQL and ReBRAC.

| notebook | tasks | data | budget | final score |
|---|---|---|---|---|
| 01 | `puzzle-4x4-noisy-task3`, `cube-double-noisy-task2`: the tasks of the paper's η study (Fig. 4) | OGBench, 1M transitions each | 10⁵ steps (`quick`) or 2·10⁵ × 3 seeds (`standard`); paper: 10⁶ | mean of the evaluations at 80/90/100 % of training (the authors' OGBench rule) |
| 02 | `D4RL/pen/human-v2`: the smallest dataset in the paper | 5,000 transitions (25 demonstrations) | **10⁶ steps, 100 episodes**: the paper's budget | the last evaluation (the authors' rule outside OGBench) |
| 03 | the two Fig. 4 tasks, in a learned latent action space (below) | as 01 | as 01 | as 01 |

Each notebook plots, per task:
- the final score of each schedule against the published references;
- the score over training;
- the η each schedule used, and the filter it produced (sharpness, the fraction
  of the batch VaBC trains on, the win rate, and the authors' P(g_η > δ)
  diagnostic over time);
- each schedule on the axes of the paper's Fig. 4, at its geometric-mean η.

A small dataset does not make training cheaper. Each step samples one minibatch
of 256 whatever the dataset size, so a 10⁶-step pen-human run takes a few hours
on a Colab T4. Runs therefore save a checkpoint every 5·10⁴ steps and resume
from it. A resumed run is bit-identical to an uninterrupted one (tested).

Data loading and evaluation go through the authors' `envs/env_utils.make_env_and_datasets`
and `utils/evaluation.evaluate_parallel`. The agent is their `GFPAgent`, which
`gfp_eta.agent.EtaGFPAgent` subclasses, overriding only the three methods that
touch η. **With a constant η it is their agent bit for bit**; this is checked by
`python src/scripts/selftest.py` (57 checks, CPU, about 1 min).

## The variable temperatures

Written as g_η = σ(λΔQ/η), the guidance is a sigmoid of the normalised
advantage. η sets the sigmoid's width, and what it does depends on η relative
to the spread of λΔQ. That spread, and the win rate p = P(ΔQ > 0), both change
during training. So a constant η drifts through the paper's three regimes
(soft, moderate, strong filtering). The schedules run against Fig. 4
(`gfp_eta.experiments.fig4_variable`) are:

| schedule | η is | question |
|---|---|---|
| `anneal` 10⁻¹→10⁻⁵ | geometric decay | does soft filtering followed by strong filtering, in that order, help? |
| `anneal` 10⁻⁵→10⁻¹ | the reverse | control: the same temperatures in the opposite order |
| `oscillate` | η\*·10^(1.5·w(t)), warm restarts, geometric mean η\* | do hot phases let VaBC escape the over-concentration of cold phases? |
| `spread` u\*=2 | E\|λΔQ\| / 2 | holds the typical logit, i.e. the moderate regime |
| `target_ess` n\*=0.5 | closed loop | VaBC always trains on half the batch |
| `relative_mass` κ=0.5 | closed loop on E[g] → ½(p+½) | a setpoint reachable on every task, since E[g] ∈ [p, ½] |

Every family available in `gfp_eta.eta.EtaConfig` (including `policy_gap`,
`policy_dispersion`, `target_sharpness` and oscillation on top of any
controller) can be added to a sweep in `src/gfp_eta/experiments.py`.

## Experiment 1: a decaying temperature on pen-human (`temperature_analysis/`)

On `D4RL/pen/human-v2`, the paper's smallest dataset, this is the authors'
training exactly (10⁶ steps, their α = 3, η\* = 10⁻⁶, 100 episodes, last
evaluation) except for η(t):

| run | η(t) |
|---|---|
| baseline | η\*, the authors' training re-run with the same seeds |
| (a) | 5 η\* e^{−t/τ} \|cos ωt\|, with τ = 2·10⁵ and ω = 2π/2000 (ωτ ≈ 630) |
| (b) | 5 η\* e^{−t/τ} |
| (c) | η\* (0.1/η\*)^{e^{−t/τ_c}}: log-space decay from soft to η\* |

A small η is a sharp filter, so these schedules give little guidance while Q
is still unreliable and strong guidance at the end. Caveat: η\* = 10⁻⁶ already
lies in the paper's binary-filter regime, and (a) and (b) never leave it. (c)
is the same idea across the paper's whole range of regimes. The notebook
reports each schedule against the baseline (same seeds, per-seed differences,
Welch's t-test) and against the paper's 50.1 ± 6.3.

## Experiment 2: latent GFP with a two-mode prior (`latent_flow_matching/`)

1. Pretrain GFP exactly as the authors do.
2. Label each dataset action with the frozen critic: good if g > ½.
3. Train only a VAE whose prior is N(+x₁, I) for good actions and N(−x₁, I)
   for bad ones, and test its reconstruction.
4. Post-train a velocity field in that latent space with the authors' VaBC
   loss. To act, integrate the field and decode.

The aim is to avoid flow matching's averaging of two good actions into a bad
one.

**Dataset:** `cube-double-play-singletask-task2-v0`, chosen by measurement
(`src/latent_gfp/multimodality.py`, `output/latent/`). Among the authors'
datasets where similar states recur, it has the most states whose demonstrated
actions form two separated groups: 5.2 %, against 1.0 % for a unimodal cloud of
the same shape. On this task the authors' own flow-matching VaBC scores 1.8 %,
against 53.3 % for their actor. The notebook measures how often each policy's
actions land between the two groups at those states.

## The fair test (`latent_flow_matching/code/fair_test_latent_guided_actor.ipynb`)

In GFP, VaBC (π_ω) is not the deployed policy. It guides the actor through
distillation and, on cube-double-play, it also enters the critic's Bellman
target. Notebook 06 therefore asks whether a latent π_ω gives a better
**actor**:

1. Two arms start from the same pretrained agent: the authors' GFP, 10⁶ steps.
2. Both train K more steps (default 2·10⁵) with the authors' losses.
3. Arm B replaces π_ω with the latent flow **in the actor's distillation
   target only** (`latent_gfp/guided.py`). The critic's Bellman target keeps
   the authors' VaBC in both arms. When the frozen latent policy also fed the
   critic's target, Q diverged to NaN: the critic over-valued actions it never
   sees in the data.
4. The two-Gaussian prior is strengthened (`beta_mean`) until the latent halves
   separate.
5. Mode coverage is measured at bimodal states.

The zip bundles the seed-0 pretrained agent, so its pretraining is skipped.

## Latent actions with convex support (`src/latent_gfp`, notebook 03)

**Hypothesis.** VaBC is flow matching on raw actions. The learned velocity
averages over every straight noise-to-action path through a point. So when the
support of a|s is not convex, mass integrates into the space between modes: the
model is biased toward the convex hull of the support.

**Method.** First learn a conditional VAE q(z|s,a), a = D(s,z), whose latent
actions fill a convex box [-c, c]^L. Then run the authors' GFP, unchanged, on
u = μ(s,a)/c ∈ [-1,1]^L, and decode a = D(s, c·u) only when acting. This is
PLAS's latent action space (Zhou et al., CoRL 2020) with GFP's guided flow
inside it. Everything else (training loop, agent, CSV hyperparameters,
evaluation, final score) is the authors' protocol, plugged in through
`gfp_eta.train.train(action_space=...)`.

**The premise, checked in 2-D** (`latent_gfp/toy.py`, CPU, one seed;
`output/latent/`). The setup is one state with actions on a ring or in four
separated clusters, using the authors' vector field, loss and Euler sampler:

| support | mass off the support, raw flow | mass off the support, latent box |
|---|---|---|
| ring | 10.5 % | 0.4 % |
| four clusters | 13.9 % | 2.0 % |

Two caveats came out of building it:
- **PLAS's KL weight β = 0.5 makes the posterior collapse** on actions in [-1, 1].
  Nearly every sample then lands in the hull, which is worse than raw flow
  matching. β = 0.01 is used instead (the sweep is in notebook 03).
- **The latent model is under-dispersed.** It stays on the support but the ring
  comes out thinner than the data.

Whether either effect shows up on the OGBench tasks is what notebook 03
measures. It trains the same six variable-η schedules as notebook 01, from
scratch, in the latent box, and compares each with its raw-action twin: scores,
learning curves, and the filter each produced. The raw-action runs are notebook
01's own and are reused when found in the same `OUT_DIR`. α and η\* are the authors' values for raw actions; they are not
re-tuned for the latent space.

## Running

**Colab:** open a notebook, select *Runtime → Change runtime type → GPU*, then
*Run all*. The first cell clones this repository and installs what Colab lacks
(3–5 min). The budget is set in cell 2:

| notebook | `SCOPE` | steps | seeds | runs |
|---|---|---|---|---|
| 01 | `quick` (default) | 10⁵ | 1 | 12 |
| 01 | `standard` | 2·10⁵ | 3 | 36 |
| 02 | `paper` (default) | 10⁶ | `SEEDS` (default 1) | 6 per seed |
| 03 | `quick` / `standard` | as 01 | as 01 | 12 / 36 latent (+ notebook 01's raw runs) |
| all | `smoke` | a few hundred | 1 | checks the pipeline on a CPU; not an experiment |

`SCHEDULES` restricts a session to some of the six schedules. Finished runs are
skipped, and unfinished ones resume from their last checkpoint. Set `OUT_DIR` to
a Drive folder so both survive a disconnect.

**With a zip, no GitHub access needed:** `bash src/scripts/make_zip.sh` builds
`Offline_RL_GFP.zip` (about 0.5 MB). Upload it next to a notebook, then *Run all*:
- **Colab:** upload to the Files panel, i.e. `/content`.
- **A pod:** the notebook's folder or `/workspace`.

The first cell finds the zip, extracts it, and installs whatever packages are
missing. It falls back to cloning from GitHub only if there is no zip.

**On a GPU pod (RunPod, a cluster node, any Linux machine with an NVIDIA GPU):**

```bash
git clone https://github.com/MB-2-jpg/Offline_RL_GFP.git && cd Offline_RL_GFP
bash src/scripts/setup_colab.sh          # works on any Linux; installs jax[cuda12] if needed
pip install papermill
mkdir -p /workspace/gfp_out              # a persistent volume
tmux new -s exp                          # survives a disconnected SSH session
GFP_OUT_DIR=/workspace/gfp_out papermill temperature_analysis/code/temperature_experiment.ipynb \
    /workspace/gfp_out/04_executed.ipynb --log-output
```

Environment variables: `GFP_OUT_DIR` (outputs and checkpoints), `GFP_SCOPE`
(`smoke` for a quick check), `GFP_SEEDS` (temperature experiment and fair test, e.g. `1`) and `GFP_SEED`
(latent experiment 2). With several GPUs, give each its own seed:
`CUDA_VISIBLE_DEVICES=1 GFP_SEEDS=1 papermill ...`. To share one GPU between
two notebooks, add `XLA_PYTHON_CLIENT_MEM_FRACTION=0.45` to each, because JAX
otherwise reserves 75 % of the GPU's memory per process.

**Locally / on a GPU server:**

```bash
pip install -r requirements.txt            # see the comments there for Python 3.13
python src/scripts/check_env.py            # imports, one OGBench env, one GFP step
python src/scripts/selftest.py             # bit-exactness with the authors' agent
python src/scripts/sweep_eta.py --group fig4_constant --preset fig4_1e5
python src/scripts/sweep_eta.py --group fig4_variable --preset fig4_1e5
```

For the latent variant, run notebook 03 or call
`latent_gfp.experiments.run_latent(plan_latent(...), VAEConfig())`.

OGBench downloads each dataset (about 300 MB) to `~/.ogbench/data` on first use;
Minari puts pen-human (a few MB) in `~/.minari/datasets`.

## The Minari pilot

`notebooks/00_minari_pilot_eta_analysis.ipynb` is an earlier, smaller study. It
used three Minari locomotion datasets (hopper / halfcheetah / walker2d `simple`),
2.5·10⁴ steps, 1 seed, and variable temperatures on hopper only. Its findings,
plotted in `output/minari_pilot/` (`python src/scripts/eta_regimes_report.py`):
at that budget the score fell monotonically as the filter got sharper, and no
variable schedule beat a constant η = 1. It is a different benchmark and a far
smaller budget than the paper's, so it motivates the questions above rather
than answering them.

## Licence and credit

`src/upstream/` is the authors' code under its own licence
([src/upstream/LICENSE](src/upstream/LICENSE)), vendored unchanged. See
[src/upstream/UPSTREAM.md](src/upstream/UPSTREAM.md) for the commit and for the
map of which file this project imports for what.
