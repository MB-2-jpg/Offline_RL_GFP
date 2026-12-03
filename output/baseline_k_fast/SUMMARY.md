# K-sample baseline for g_eta: K=1 (GFP) vs K=2

Task cube-double-noisy-singletask-task2-v0, paper hyperparameters (alpha 0.1, eta 1e-4, y_VaBC),
150k steps, evals at 120k/135k/150k on 20 episodes, final = mean of the three.
Full per-checkpoint table: report.md (6 seeds, all complete).

| seed | K=1 | K=2 | K=2 - K=1 |
|---|---|---|---|
| 0 | 28.1 | 53.6 | +25.5 |
| 1 | 1.7 | 6.7 | +5.0 |
| 2 | 27.5 | 73.6 | +46.1 |
| 3 | 22.4 | 54.6 | +32.2 |
| 4 | 16.7 | 65.2 | +48.5 |
| 5 | 28.1 | 78.3 | +50.2 |
| mean | 20.7 | 55.3 | +34.6 |

At 120k: K=1 4.2, K=2 41.2. VaBC final: 2.5 (K=1) vs 8.5 (K=2). Mean g 0.220 vs 0.193, mean std g 0.394 vs 0.378.
K=2 ahead on 6/6 seeds (sign test two sided p = 0.031); paired t test t = 4.84, p = 0.005.

Reading: The 150k budget sits on the steep part of the
learning curve, so the gaps mostly measure learning speed (K=2 about 10 to 20k steps earlier), not final
performance. At 300k (output/baseline_k, seed 0): K=1 92.1, K=4 90.8, K=16 85.6, i.e. no gain at convergence.
Run to run noise is large: the same K=1 seed 0 config scored 87.9 at 150k in the 300k run and 43.5 here.
