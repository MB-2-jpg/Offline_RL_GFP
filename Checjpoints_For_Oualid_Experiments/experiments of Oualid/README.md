# Experiments of Oualid: K=2 vs K=1 on full runs

Does averaging the reference of the weight g_η over K=2 actor samples (our extension) still help
at the end of a full run of 1,000,000 steps? K=1 is the original GFP.
The experiment is the one described in `report/prompt_for_mohamed.md`.

Only **finished** runs are here, each with its final agent (step 1,000,000).

Status on 31 December 2026: the 6 planned runs are finished (seeds 0, 1 and 2). Seeds 3 and 4 were added
to make the comparison more solid, and 9 of the 10 runs are finished:

| seed | K=2 (ours) | K=1 (GFP) |
|---|---|---|
| 0, 1, 2, 3 | finished | finished |
| 4 | finished | in progress, 550,000 steps |

## Results

Success rate (%) of the actor, 100 evaluation episodes per point.
Final = mean of the evaluations at 800k, 900k and 1M steps.

| K | seed | 100k | 200k | 300k | 400k | 500k | 600k | 700k | 800k | 900k | 1M | **final** | VaBC final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 (ours) | 0 | 61.1 | 87.1 | 92.2 | 92.0 | 85.0 | 75.0 | 67.5 | 74.7 | 68.7 | 78.4 | **73.9** | 8.3 |
| 2 (ours) | 1 | 1.0 | 73.0 | 83.5 | 79.8 | 72.3 | 78.6 | 78.8 | 77.6 | 86.8 | 79.7 | **81.4** | 9.2 |
| 2 (ours) | 2 | 64.4 | 89.3 | 94.0 | 87.4 | 87.0 | 88.7 | 79.2 | 81.3 | 77.2 | 85.3 | **81.2** | 11.2 |
| 2 (ours) | 3 | 10.8 | 89.9 | 84.4 | 76.8 | 86.0 | 80.9 | 73.0 | 82.8 | 85.3 | 79.8 | **82.7** | 7.6 |
| 2 (ours) | 4 | 3.0 | 69.8 | 87.6 | 91.6 | 87.5 | 82.6 | 84.7 | 72.6 | 69.9 | 57.7 | **66.7** | 7.6 |
| 1 (GFP) | 0 | 6.9 | 84.6 | 89.3 | 91.2 | 77.2 | 76.0 | 78.7 | 81.8 | 70.3 | 81.0 | **77.7** | 5.3 |
| 1 (GFP) | 1 | 0.0 | 4.0 | 78.6 | 86.4 | 80.5 | 71.4 | 68.7 | 80.7 | 72.7 | 72.9 | **75.4** | 5.7 |
| 1 (GFP) | 2 | 0.0 | 86.2 | 85.4 | 85.6 | 90.2 | 83.9 | 85.7 | 83.3 | 74.0 | 83.6 | **80.3** | 8.0 |
| 1 (GFP) | 3 | 2.0 | 91.1 | 94.5 | 79.7 | 87.8 | 74.4 | 78.0 | 86.3 | 49.6 | 71.4 | **69.1** | 8.6 |
| **2 (ours)** | **mean, seeds 0-3** | 34.3 | 84.8 | 88.5 | 84.0 | 82.6 | 80.8 | 74.7 | 79.1 | 79.5 | 80.8 | **79.8** | 9.1 |
| **1 (GFP)** | **mean, seeds 0-3** | 2.2 | 66.5 | 87.0 | 85.7 | 83.9 | 76.4 | 77.8 | 83.0 | 66.7 | 77.2 | **75.6** | 6.9 |

Final scores, seed by seed. The means and stds use only the seeds finished for both K (0 to 3), and the gaps
are computed before rounding:

| seed | K=2 (ours) | K=1 (GFP) | K=2 - K=1 |
|---|---|---|---|
| 0 | 73.9 | 77.7 | -3.8 |
| 1 | 81.4 | 75.4 | +5.9 |
| 2 | 81.2 | 80.3 | +0.9 |
| 3 | 82.7 | 69.1 | +13.6 |
| 4 | 66.7 | in progress | |
| **mean ± std, seeds 0-3** | **79.8 ± 4.0** | **75.6 ± 4.8** | **+4.2 ± 7.4** |

With seed 4 included, K=2 is at 77.2 ± 6.8 over 5 seeds.

For reference, the GFP authors report 75.7 ± 7.6 for the actor on this task (8 seeds, from
`src/upstream/results/per_task/gfp-actor_per_task_results.csv`).

What we can say:

- **End of training: no clear difference.** Over seeds 0 to 3, K=2 is ahead by 4.2 points on average, but the gap
  goes from -3.8 to +13.6, and most of the average comes from seed 3 alone. The standard error of the mean gap
  is 3.7 points, about as large as the gap itself.
- **This gap is probably too favourable to K=2.** Its weakest run, seed 4 (66.7), is not in the average, because
  K=1 seed 4 is not finished. Over its 5 seeds, K=2 is at 77.2.
- **Start of training: K=2 is often faster, but not on every seed.** It is far ahead at 100k steps on seeds 0 and 2
  (61.1 and 64.4 against 6.9 and 0.0), and at 200k steps on seed 1 (73.0 against 4.0). On seed 3 the two are close.
  On seed 4 it is behind at 200k steps (69.8 against 91.2, from the unfinished K=1 run).
  In the separate runs of 150k steps in `output/baseline_k_fast`, K=2 was ahead on all 6 seeds.
- **Where there is an early advantage, it does not last.** K=1 has caught up by 200k steps on seeds 0 and 2, and by
  300k to 400k steps on seed 1.
- **Scores drop after the peak.** Eight of the nine runs have their best evaluation between 200k and 500k steps
  and finish 7 to 25 points below it, for both K. Part of this drop is noise, because the best of 10
  evaluations is always optimistic. K=2 seed 1 is the exception: its best evaluation is at 900k steps.
- **Late scores are unstable.** K=1 seed 3 goes from 86.3 to 49.6 between 800k and 900k steps, and K=2 seed 4 ends
  at 57.7. This is why the final score is a mean of three evaluations.

**Conclusion so far:** on this task, K=2 often learns faster at the start, but there is no reliable gain in the final
score. K=1 seed 4 will complete the comparison on 5 seeds.

## Folder structure

```
experiments of Oualid/
  README.md
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__K2__seed0/   K=2, seed 0
    agent.msgpack    final agent at 1M steps (59 MB)
    log.json         configuration, training metrics, all evaluations
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__K2__seed1/   K=2, seed 1
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__K2__seed2/   K=2, seed 2
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__K2__seed3/   K=2, seed 3
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__K2__seed4/   K=2, seed 4
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed0/       K=1, seed 0
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed1/       K=1, seed 1
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed2/       K=1, seed 2
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed3/       K=1, seed 3
    agent.msgpack
    log.json
```

The folder names are the ones the training code writes: task, preset, η, K, seed.
**A name without `K` means K=1.** Keep these names, because the loading code looks for them.

## Settings

- Task `cube-double-noisy-singletask-task2-v0` (OGBench, 1M transitions), with the paper's hyperparameters:
  α = 0.1, η = 1e-4, batch size 256, 1,000,000 steps.
- Evaluation every 100k steps on 100 episodes. `src/scripts/baseline_k.py` on `main` has
  `eval_episodes=20`: set it to 100 to reproduce these runs.
- Run on Google Colab, one run at a time. When a session stopped, the run was resumed from its last checkpoint:

| K | seed | resumed at | GPU | total time |
|---|---|---|---|---|
| 2 | 0 | 650k | not recorded, then A100 | 83 min |
| 2 | 1 | 50k | A100, then L4 | 90 min |
| 2 | 2 | 750k | L4, then T4 | 115 min |
| 2 | 3 | - | L4 | 95 min |
| 2 | 4 | - | L4 | 92 min |
| 1 | 0 | - | A100 | 85 min |
| 1 | 1 | 700k | L4, then L4 | 91 min |
| 1 | 2 | 100k | T4, then L4 | 100 min |
| 1 | 3 | 350k | L4, then L4 | 94 min |

Command:

```
python src/scripts/baseline_k.py ks=2,1 seeds=0,1,2,3,4 steps=1000000 eval_interval=100000 save_dir=output/baseline_k_full
```

## Load a trained agent

From the root of the repo (the dataset is downloaded the first time):

```python
import sys; sys.path.insert(0, "src")
from gfp_eta.config import RunConfig, paper_eta
from gfp_eta.eta import EtaConfig
from gfp_eta.train import load_trained_agent

task = "cube-double-noisy-singletask-task2-v0"
run = RunConfig(dataset_id=task, seed=0, preset="paper", offline_steps=1_000_000,
                baseline_samples=2,               # 1 for GFP; seeds 0 to 3, and seed 4 for K=2
                save_dir="experiments of Oualid")
agent, dataset, size, info, make_eval_env = load_trained_agent(run, EtaConfig(mode="constant", eta=paper_eta(task)))
```
