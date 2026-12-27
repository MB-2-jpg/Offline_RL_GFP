You are in our repo Offline_RL_GFP (MVA Robotics project on Guided Flow Policy).

GOAL
Our extension averages the reference of the weight g_eta over K actor samples (K=1 is GFP, K=2 is ours). On 6 seeds, K=2 learns much faster, but we stopped at 150k steps. We need to know what happens at the end of a FULL run: 1,000,000 steps, as in the paper.

PRIORITY
Complete runs matter more than the number of seeds. One seed finished at 1M steps is useful, six seeds stopped halfway are not.
So run ONE training at a time, never several seeds in parallel. Finish a seed before starting the next one.

SETUP
1. git pull, then read src/scripts/baseline_k.py and src/gfp_eta/train.py. Do not change the algorithm or the hyperparameters.
2. Look at how this cluster works (Slurm or not, GPU partitions, time limit) and ask me if something is unclear.
3. Install the environment as explained in README.md, then run: python src/scripts/check_env.py
   JAX must see the GPU. If it only sees the CPU, stop and tell me.
4. The OGBench dataset is downloaded to ~/.ogbench/data. If the compute nodes have no internet, download it first from the login node.
5. In src/scripts/baseline_k.py, change only eval_episodes=20 to eval_episodes=100, as in the paper.

EXPERIMENT
Task cube-double-noisy-singletask-task2-v0, with the settings already in the script. The command is:

XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl python src/scripts/baseline_k.py ks=2,1 seeds=0,1,2 steps=1000000 eval_interval=100000 save_dir=output/baseline_k_full

It runs in this order, one after the other: seed 0 with K=2, seed 0 with K=1, then seed 1, then seed 2. K=1 is needed to compare with K=2 under the same conditions.

First do a short test with steps=2000 and save_dir=/tmp/test_k, and check that it finishes. Then launch the real command in ONE job on ONE GPU, so that it continues after I disconnect (sbatch, or tmux or nohup if there is no Slurm).

IF THE JOB STOPS
The script saves a checkpoint every 50k steps. Launch exactly the same command again: it skips the finished runs and resumes the current one. Never delete output/baseline_k_full. If the time limit is short, chain several jobs so that each one starts after the previous one ends.

After the first 50k steps, tell me the speed and the estimated time for one full run and for the 3 seeds.

WHEN 3 SEEDS ARE FINISHED
If there is time left, launch the same command with seeds=3,4,5.

RESULTS
Run the same command with report=1 added at the end: it writes output/baseline_k_full/report.md.
Then give me a short summary: for each seed, the final score of K=1 and K=2 (mean of the evaluations at 800k, 900k and 1M steps), and which runs are complete. Report the numbers as they are, even if K=2 is not better.
Show me the files before you commit. Commit only log.json, report.md and the small change in baseline_k.py, not the checkpoints.
