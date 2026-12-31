# Experiments of Oualid: K=2 vs K=1 on full runs

Does averaging the reference of the weight g_η over K=2 actor samples (our extension) still help
at the end of a full run of 1,000,000 steps? K=1 is the original GFP.
The experiment is the one described in `report/prompt_for_mohamed.md`.

Only **finished** runs are here, each with its final agent (step 1,000,000).

Status on 31 December 2026: the 6 planned runs are finished (seeds 0, 1 and 2). Seeds 3 and 4 were added
to make the comparison more solid, and 7 of the 10 runs are finished:

| seed | K=2 (ours) | K=1 (GFP) |
|---|---|---|
| 0, 1, 2 | finished | finished |
| 3 | finished | in progress, 350,000 steps |
| 4 | not started | not started |

## Results

Success rate (%) of the actor, 100 evaluation episodes per point.
Final = mean of the evaluations at 800k, 900k and 1M steps.

| K | seed | 100k | 200k | 300k | 400k | 500k | 600k | 700k | 800k | 900k | 1M | **final** | VaBC final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 (ours) | 0 | 61.1 | 87.1 | 92.2 | 92.0 | 85.0 | 75.0 | 67.5 | 74.7 | 68.7 | 78.4 | **73.9** | 8.3 |
| 2 (ours) | 1 | 1.0 | 73.0 | 83.5 | 79.8 | 72.3 | 78.6 | 78.8 | 77.6 | 86.8 | 79.7 | **81.4** | 9.2 |
| 2 (ours) | 2 | 64.4 | 89.3 | 94.0 | 87.4 | 87.0 | 88.7 | 79.2 | 81.3 | 77.2 | 85.3 | **81.2** | 11.2 |
| 2 (ours) | 3 | 10.8 | 89.9 | 84.4 | 76.8 | 86.0 | 80.9 | 73.0 | 82.8 | 85.3 | 79.8 | **82.7** | 7.6 |
| 1 (GFP) | 0 | 6.9 | 84.6 | 89.3 | 91.2 | 77.2 | 76.0 | 78.7 | 81.8 | 70.3 | 81.0 | **77.7** | 5.3 |
| 1 (GFP) | 1 | 0.0 | 4.0 | 78.6 | 86.4 | 80.5 | 71.4 | 68.7 | 80.7 | 72.7 | 72.9 | **75.4** | 5.7 |
| 1 (GFP) | 2 | 0.0 | 86.2 | 85.4 | 85.6 | 90.2 | 83.9 | 85.7 | 83.3 | 74.0 | 83.6 | **80.3** | 8.0 |
| **2 (ours)** | **mean, seeds 0-2** | 42.2 | 83.2 | 89.9 | 86.4 | 81.4 | 80.8 | 75.2 | 77.8 | 77.6 | 81.1 | **78.8** | 9.6 |
| **1 (GFP)** | **mean, seeds 0-2** | 2.3 | 58.3 | 84.4 | 87.7 | 82.6 | 77.1 | 77.7 | 82.0 | 72.3 | 79.1 | **77.8** | 6.3 |

Final scores, seed by seed. The means and stds use only the seeds finished for both K (0, 1 and 2), and the gaps
are computed before rounding:

| seed | K=2 (ours) | K=1 (GFP) | K=2 - K=1 |
|---|---|---|---|
| 0 | 73.9 | 77.7 | -3.8 |
| 1 | 81.4 | 75.4 | +5.9 |
| 2 | 81.2 | 80.3 | +0.9 |
| 3 | 82.7 | in progress | |
| **mean ± std, seeds 0-2** | **78.8 ± 4.3** | **77.8 ± 2.4** | **+1.0 ± 4.9** |

With seed 3 included, K=2 is at 79.8 ± 4.0 over 4 seeds.

For reference, the GFP authors report 75.7 ± 7.6 for the actor on this task (8 seeds, from
`src/upstream/results/per_task/gfp-actor_per_task_results.csv`).

What we can say:

- **End of training: no clear difference.** K=2 is ahead by 1.0 point on average, but the gap goes from
  -3.8 to +5.9 depending on the seed. Both means are close to the authors' GFP.
- **Start of training: K=2 learns faster.** At 100k steps, the mean over seeds 0 to 2 is 42.2 for K=2 and 2.3 for
  K=1. The size of the gain depends on the seed: it is large on seeds 0 and 2, it appears only at 200k steps on
  seed 1 (73.0 against 4.0), and K=2 seed 3 is only at 10.8 at 100k steps. This agrees with the 6-seed runs of
  150k steps in `output/baseline_k_fast`.
- **The early advantage does not last.** K=1 has caught up by 200k steps on seeds 0 and 2, and by 300k to
  400k steps on seed 1.
- **Scores drop after the peak.** Six of the seven runs have their best evaluation between 200k and 500k steps
  and finish 7 to 18 points below it, for both K. Part of this drop is noise, because the best of 10
  evaluations is always optimistic. K=2 seed 1 is the exception: its best evaluation is at 900k steps.

**Conclusion so far:** on this task, K=2 speeds up the start of training, but 3 seeds show no visible gain in the
final score. A gain or a loss of a few points cannot be excluded yet. K=1 seed 3 and both runs of seed 4 will
complete the comparison on 5 seeds.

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
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed0/       K=1, seed 0
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed1/       K=1, seed 1
    agent.msgpack
    log.json
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed2/       K=1, seed 2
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
| 1 | 0 | - | A100 | 85 min |
| 1 | 1 | 700k | L4, then L4 | 91 min |
| 1 | 2 | 100k | T4, then L4 | 100 min |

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
                baseline_samples=2,               # 1 for GFP; seeds 0, 1 and 2, and seed 3 for K=2
                save_dir="experiments of Oualid")
agent, dataset, size, info, make_eval_env = load_trained_agent(run, EtaConfig(mode="constant", eta=paper_eta(task)))
```
