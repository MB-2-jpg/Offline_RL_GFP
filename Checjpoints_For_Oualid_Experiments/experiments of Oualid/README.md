# Experiments of Oualid: K=2 vs K=1 on full runs

Does averaging the reference of the weight g_η over K=2 actor samples (our extension) still help
at the end of a full run of 1,000,000 steps? K=1 is the original GFP.
The experiment is the one described in `report/prompt_for_mohamed.md`.

Only **finished** runs are here, each with its final agent (step 1,000,000).

Status on 30 December 2026 (4 of the 6 planned runs are finished):

| seed | K=2 (ours) | K=1 (GFP) |
|---|---|---|
| 0 | finished | finished |
| 1 | finished | finished |
| 2 | in progress, 750,000 steps | not started |

## Results

Success rate (%) of the actor, 100 evaluation episodes per point.
Final = mean of the evaluations at 800k, 900k and 1M steps.

| K | seed | 100k | 200k | 300k | 400k | 500k | 600k | 700k | 800k | 900k | 1M | **final** | VaBC final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 (ours) | 0 | 61.1 | 87.1 | 92.2 | 92.0 | 85.0 | 75.0 | 67.5 | 74.7 | 68.7 | 78.4 | **73.9** | 8.3 |
| 2 (ours) | 1 | 1.0 | 73.0 | 83.5 | 79.8 | 72.3 | 78.6 | 78.8 | 77.6 | 86.8 | 79.7 | **81.4** | 9.2 |
| 1 (GFP) | 0 | 6.9 | 84.6 | 89.3 | 91.2 | 77.2 | 76.0 | 78.7 | 81.8 | 70.3 | 81.0 | **77.7** | 5.3 |
| 1 (GFP) | 1 | 0.0 | 4.0 | 78.6 | 86.4 | 80.5 | 71.4 | 68.7 | 80.7 | 72.7 | 72.9 | **75.4** | 5.7 |

Final scores, seed by seed:

| seed | K=2 (ours) | K=1 (GFP) | K=2 - K=1 |
|---|---|---|---|
| 0 | 73.9 | 77.7 | -3.8 |
| 1 | 81.4 | 75.4 | +5.9 |
| **mean** | **77.6** | **76.6** | **+1.1** |

The gaps are computed before rounding.

For reference, the GFP authors report 75.7 ± 7.6 for the actor on this task (8 seeds, from
`src/upstream/results/per_task/gfp-actor_per_task_results.csv`).

What we can say:

- **End of training: no clear difference.** K=1 is ahead on seed 0 and K=2 on seed 1. The mean gap (+1.1) is
  small compared with the gaps of single seeds (-3.8 and +5.9) and with the spread between seeds in the
  authors' results (± 7.6). Both means are close to the authors' GFP.
- **Start of training: K=2 learns faster on both seeds.** Seed 0 at 100k steps: 61.1 against 6.9.
  Seed 1 at 200k steps: 73.0 against 4.0. This agrees with the 6-seed runs of 150k steps in
  `output/baseline_k_fast`. K=1 has caught up by 200k steps on seed 0 and by 300k to 400k steps on seed 1.
- **Three of the four runs peak at 300k to 400k steps, then drop:** the final score is 11 to 18 points below
  the best evaluation. K=2 seed 1 is the exception: its best evaluation is at 900k steps (86.8).

So far, K=2 speeds up learning but does not change the final score in a visible way. Two seeds are not enough
to conclude. Seed 2 is still needed.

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
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed0/       K=1, seed 0
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed1/       K=1, seed 1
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
- Run on Google Colab, one run at a time. K=2 seed 0 was stopped at 650k steps and resumed from its
  checkpoint. K=1 seed 0 ran in one go on an A100, in about 85 minutes. K=2 seed 1 was resumed at 50k
  steps on an L4 and took about 90 minutes in total. K=1 seed 1 ran in two sessions on L4 GPUs, resumed at
  700k steps, in about 91 minutes in total.

Command:

```
python src/scripts/baseline_k.py ks=2,1 seeds=0,1,2 steps=1000000 eval_interval=100000 save_dir=output/baseline_k_full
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
                baseline_samples=2,               # 1 for GFP; seeds 0 and 1 are available
                save_dir="experiments of Oualid")
agent, dataset, size, info, make_eval_env = load_trained_agent(run, EtaConfig(mode="constant", eta=paper_eta(task)))
```
