from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import jax
import numpy as np

from gfp_eta.config import RunConfig, build_agent_config
from gfp_eta.data import load_dataset, make_device_dataset
from kalman_value.agent import VARIANTS, KalmanValueGFPAgent
from kalman_value.train import Evaluator

TASKS = (
    "cube-double-noisy-singletask-task2-v0",
    "puzzle-4x4-play-singletask-task1-v0",
    "humanoidmaze-medium-navigate-singletask-task1-v0",
)


def time_steps(agent, dataset, dataset_size, batch_size, n_fused=10, warm=3, reps=200):
    for _ in range(warm):
        agent, _ = agent.multi_sample_and_update(n_fused, dataset, dataset_size, batch_size)
    jax.block_until_ready(agent.rng)
    t = time.time()
    for _ in range(reps):
        agent, _ = agent.multi_sample_and_update(n_fused, dataset, dataset_size, batch_size)
    jax.block_until_ready(agent.rng)
    return (time.time() - t) / (reps * n_fused), agent


def main(out="kalman_value/results/bench.json", variants=("B0", "B1", "B2", "B3", "B4")):
    res = dict(devices=[str(d) for d in jax.devices()], tasks={})
    for task in TASKS:
        agent_cfg, _ = build_agent_config(RunConfig(dataset_id=task, preset="paper"))
        transitions, make_eval_env, info = load_dataset(task)
        dataset, size = make_device_dataset(transitions)
        del transitions
        row = dict(batch_size=agent_cfg["batch_size"], n=info["n_transitions"])
        agent = None
        for v in variants:
            cfg = dict(agent_cfg, **VARIANTS[v])
            a = KalmanValueGFPAgent.create(0, dataset["observations"][:2], dataset["actions"][:2], cfg)
            sps, a = time_steps(a, dataset, size, cfg["batch_size"])
            row[f"{v}_ms_per_step"] = sps * 1e3
            print(f"{task} {v}: {sps * 1e3:.2f} ms/step", flush=True)
            if v == "B0":
                agent = a
        ev = Evaluator(make_eval_env, 50, 10)
        t = time.time()
        r = ev(agent, 1, agent_cfg["discount"])
        row["eval_s_50ep"] = time.time() - t
        row["eval_episode_length"] = r["episode_length"]
        ev.close()
        print(f"{task} eval 50 episodes: {row['eval_s_50ep']:.0f} s (mean length {r['episode_length']:.0f})", flush=True)
        res["tasks"][task] = row
        del dataset
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
