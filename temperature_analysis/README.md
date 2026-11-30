# Temperature analysis: a decaying guidance temperature η on pen-human

**Question.** Can a guidance temperature η(t) that changes during training beat
the authors' tuned constant η\* on the smallest dataset of the GFP paper?

**Setup.**
- **Task:** `D4RL/pen/human-v2`, 25 human demonstrations (5,000 transitions).
- **Training:** the authors' exactly: their agent, α = 3, η\* = 10⁻⁶, 10⁶
  steps, batch 256, 100 evaluation episodes, final score = the last
  evaluation.
- **What varies:** η(t) only.

| run | η(t) |
|---|---|
| baseline | η\*, the authors' constant |
| (a) | 5η\*·exp(−t/τ)·\|cos ωt\|, with τ = 2·10⁵ and ω = 2π/2000 |
| (b) | 5η\*·exp(−t/τ) |
| (c) | η\*·(0.1/η\*)^exp(−t/τ_c), with τ_c = 10⁵: a log-space decay from soft to η\* |

A smaller η means stronger guidance. So the schedules give little guidance
while Q is still unreliable and strong guidance at the end.

```
code/
  temperature_experiment.ipynb   trains the 4 runs × seeds (Colab: upload the
                                 project zip + this notebook, then Run all)
  make_report.py                 rebuilds the report from run logs (no GPU)
report/
  temperature_report.pdf         8 pages, plots with one-line findings
  figures/                       the same pages as PNG
  data/runs/*/log.json           the 8 runs behind the report: full config,
                                 every evaluation, training metrics
```

The utilities the notebook uses live in the shared package `src/gfp_eta/`:
- `eta.py`: the `ramp` temperature modes;
- `exp_schedules.py`: the schedules, their figure, and the per-seed comparison;
- `variable_viz.py`: scores, learning curves and filter plots;
- `train.py`: the authors' training protocol, with checkpoint/resume.

The authors' code is in `src/upstream/`, unchanged.

## Results (2 seeds × 4 runs, 10⁶ steps each)

| η(t) | actor, seed 0 / 1 | actor mean | VaBC mean |
|---|---|---|---|
| baseline η\* | 49.5 / 42.2 | 45.9 | 53.6 |
| (a) 5η\*·e^{−t/τ}·\|cos ωt\| | 53.6 / 44.7 | **49.2** | **57.7** |
| (b) 5η\*·e^{−t/τ} | 46.7 / 48.8 | 47.7 | 50.1 |
| (c) log-decay 0.1 → η\* | 41.3 / 40.0 | 40.7 | 55.1 |
| paper (8 seeds) | | 50.1 ± 6.3 | 54.4 ± 6.7 |

- **The baseline reproduces the paper.**
- **(a) is above the baseline on both seeds, for both policies:** +3.3 for the
  actor and +4.1 for VaBC. It is also first on the average of the last 5
  evaluations.
- **(c), the only schedule that really starts with weak guidance, is worst
  for the actor (−5.2).**
- **Why (a) and (b) stay close to the baseline:** η\* = 10⁻⁶ already lies in
  the binary-filter regime. There, every action's weight is 0 or 1, and VaBC
  trains on about 15 % of each batch. Schedules (a) and (b) never leave that
  regime.

**This is not conclusive.** The gaps (3–5 points) are smaller than the paper's
seed spread (about 6), and one run's score moves by about ±10 between
evaluations. Seeds 2–4 are the next step (about 28 min per run on a T4).

![final scores](report/figures/3_final_scores.png)
![paired differences](report/figures/4_paired_differences.png)
![what the filter did](report/figures/7_filter_over_training.png)

## Reproducing

```bash
python temperature_analysis/code/make_report.py      # the report, from the bundled logs
```

To retrain: open `code/temperature_experiment.ipynb` in Colab with a GPU
runtime, upload the project zip (`bash src/scripts/make_zip.sh`) and run all.
`SEEDS` and `OUT_DIR` are set in cell 2. Finished runs are skipped, and an
interrupted run resumes from its checkpoint.
