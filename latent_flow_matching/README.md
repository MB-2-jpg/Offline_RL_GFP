# Latent flow matching for GFP's guiding policy

**Idea.** GFP's VaBC policy π_ω (flow matching on raw actions) may average two
good actions into a bad one. The alternative tested here:
1. pretrain GFP exactly as the authors do;
2. label each dataset action with the frozen critic: good if it beats the
   actor's proposal (g > ½);
3. train a VAE whose prior is N(+x₁, I) for good actions and N(−x₁, I) for bad
   ones;
4. post-train a velocity field in that latent space with the authors' VaBC
   loss; to act, integrate it and decode.

**Dataset: `cube-double-play-singletask-task2-v0`**, chosen by measurement
(`src/latent_gfp/multimodality.py`). It has the most states with two separated
groups of demonstrated actions (5.2 %, against 1.0 % for a unimodal cloud of
the same shape), and the authors' own VaBC scores 1.8 % there.

```
code/
  exp2_latent_bimodal_prior.ipynb       pretrain -> VAE (+ tests) -> latent flow -> evaluation
  fair_test_latent_guided_actor.ipynb   does a latent pi_omega give a better ACTOR?
                                        (two arms from the same pretrained agent; v2)
  make_report.py                        rebuilds results/latent_report.pdf (no GPU)
results/
  latent_report.pdf                     8 pages, plots with one-line findings
  figures/                              the same pages as PNG
  data/runs/*/log.json                  the pretraining run (the authors' protocol)
  data/vae/*.json                       VAE training history
  data/tables/                          scores, off-support, dataset surveys,
                                        2-D toy, fair-test v1 (seed 0)
  data/figures/                         the notebook's own figures, incl. the 2-D toy
WHY_IT_FAILED.md                        the analysis
```

The utilities live in the shared package `src/latent_gfp/`:
- `bimodal.py`: labels, the two-Gaussian-prior VAE and its tests, the latent
  flow, mode coverage;
- `guided.py`: the authors' agent with only the actor's guidance swapped;
- `multimodality.py`: the dataset survey;
- `toy.py`: the 2-D check;
- `bimodal_viz.py`: the figures.

## Results (seed 0)

| policy | success rate |
|---|---|
| GFP actor (paper 53.3 ± 8.9) | 46.3 |
| GFP VaBC, raw-action flow (paper 1.8 ± 1.0) | 1.0 |
| latent flow policy | 2.7 |
| fair test, arm A: the authors' actor after 2·10⁵ more steps | 47.6 |
| fair test, arm B v1 | diverged (NaN), see WHY_IT_FAILED.md, §5 |

**It did not beat flow matching, for five measured reasons** (details in
[WHY_IT_FAILED.md](WHY_IT_FAILED.md)):
1. VaBC fails here by imitating random play and by dropping a mode, not by
   averaging.
2. The two-Gaussian prior never separated good from bad actions: label
   accuracy 0.69, against 0.65 for always guessing "bad".
3. That is because the critic's labels carry almost no signal: about 1 part in
   150 of Q.
4. Decoding costs precision.
5. The first fair test fed the frozen latent policy into the critic and
   diverged.

![scores](results/figures/6_scores.png)
![samples at bimodal states](results/figures/8_samples_at_bimodal_states.png)
![VAE tests](results/figures/5_vae_tests.png)

## Reproducing

```bash
python latent_flow_matching/code/make_report.py      # the report, from the saved results
```

To retrain: open either notebook in Colab with a GPU runtime, upload the
project zip (`bash src/scripts/make_zip.sh`) and run all. Experiment 2 takes
about 2.5 h. The fair test takes about 1.5 h for seed 0, whose pretrained agent
is bundled in the zip, and about 3 h for each further seed.
