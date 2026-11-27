# output/

Written by the notebooks. Nothing here is edited by hand.

| path | written by | contents |
|---|---|---|
| `runs/<run>/log.json` | notebooks 01–03 | one run each: full configuration, the authors' commit, the deviation from the paper's budget, training metrics, every evaluation |
| `figures/` | notebooks 01, 02 | per task: scores, learning curves, η traces, the Fig. 4 axes |
| `figures/latent/` | notebook 03 | raw vs latent actions on Fig. 4's axes |
| `tables/` | notebooks 01–03 | the protocol read from the authors' files, and the summary tables |
| `vae/` | notebook 03 | the trained action VAEs, one per (task, seed), shared across η |
| `latent/` | `src/latent_gfp/toy.py` | the 2-D convex-hull check (CPU) |
| `minari_pilot/` | `src/scripts/eta_regimes_report.py` | the earlier Minari pilot |

Run names encode task, preset (the budget), action space, temperature and seed,
so runs at different budgets never overwrite each other.
