# Experiments of Oualid: K=2 vs K=1 on full runs

Does averaging the reference of the weight g_η over K=2 actor samples (our extension) still help
at the end of a full run of 1,000,000 steps? K=1 is the original GFP.
The experiment is the one described in `report/prompt_for_mohamed.md`.

Only **finished** runs are here, each with its final agent (step 1,000,000).
Status on 27 December 2026: **seed 0 is complete for K=2 and K=1**. Seeds 1 and 2 are not finished
(K=2 seed 1 was at 50,000 steps) and are not included.

## Results

Success rate (%) of the actor, 100 evaluation episodes per point.
Final = mean of the evaluations at 800k, 900k and 1M steps.

| K | seed | 100k | 200k | 300k | 400k | 500k | 600k | 700k | 800k | 900k | 1M | **final** | VaBC final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 (ours) | 0 | 61.1 | 87.1 | 92.2 | 92.0 | 85.0 | 75.0 | 67.5 | 74.7 | 68.7 | 78.4 | **73.9** | 8.3 |
| 1 (GFP) | 0 | 6.9 | 84.6 | 89.3 | 91.2 | 77.2 | 76.0 | 78.7 | 81.8 | 70.3 | 81.0 | **77.7** | 5.3 |

For reference, the GFP authors report 75.7 ± 7.6 for the actor on this task (8 seeds, from
`src/upstream/results/per_task/gfp-actor_per_task_results.csv`).

What we can say:

- **Early training:** K=2 is far ahead at 100k steps (61.1 against 6.9). This agrees with the 6-seed
  runs of 150k steps in `output/baseline_k_fast`. From 200k steps the two are close.
- **End of training:** K=2 is not better here. It finishes 3.8 points below K=1. This gap is small
  compared with the spread between seeds in the authors' results (± 7.6), so one seed does not
  separate the two methods.
- **Both runs peak at 300k to 400k steps, then drop** by 14 to 18 points between the best evaluation and the final score.
- Both final scores are in the range of the authors' result for GFP.

One seed is not enough to conclude on the final performance. Seeds 1 and 2 are needed.

## Folder structure

```
experiments of Oualid/
  README.md
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__K2__seed0/   K=2, seed 0
    agent.msgpack    final agent at 1M steps (59 MB)
    log.json         configuration, training metrics, all evaluations
  cube-double-noisy-singletask-task2-v0__paper__const_eta0.0001__seed0/       K=1, seed 0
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
  checkpoint. K=1 seed 0 ran in one go on an A100, in about 85 minutes.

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
                baseline_samples=2,               # 1 for GFP
                save_dir="experiments of Oualid")
agent, dataset, size, info, make_eval_env = load_trained_agent(run, EtaConfig(mode="constant", eta=paper_eta(task)))
```
