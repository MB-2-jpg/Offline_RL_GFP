from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from gfp_eta.config import RunConfig, build_agent_config, paper_eta, run_name
from gfp_eta.eta import EtaConfig

ENVS = ("cube-double-play", "cube-double-noisy", "humanoidmaze-medium-navigate", "humanoidmaze-medium-stitch")
TASKS = tuple(f"{env}-singletask-task{i}-v0" for env in ENVS for i in range(1, 6))
VARIANTS = {
    "standard": dict(target_agg="actor", vabc_target_obs="current"),
    "buggy": dict(vabc_target_obs="current"),
    "fixed": dict(vabc_target_obs="next"),
}
SAVE_DIR = "output/vabc_target"


def run_cfg(task, seed, variant, steps=1_000_000, save_dir=SAVE_DIR, episodes=100):
    return RunConfig(
        dataset_id=task, seed=seed, preset="paper", offline_steps=steps,
        eval_episodes=episodes, eval_interval=steps, log_interval=20_000,
        checkpoint_interval=50_000, save_dir=save_dir, **VARIANTS[variant],
    )


def plan(tasks=TASKS, variants=tuple(VARIANTS), seeds=tuple(range(8)), steps=1_000_000,
         save_dir=SAVE_DIR, episodes=100):
    jobs = []
    for seed in seeds:
        for task in tasks:
            eta = EtaConfig(mode="constant", eta=paper_eta(task))
            for v in variants:
                jobs.append((task, v, seed, run_cfg(task, seed, v, steps, save_dir, episodes), eta))
    return jobs


def pick(value, universe):
    if value == "all":
        return tuple(universe)
    return tuple(x for x in universe if any(part in x for part in value.split(",")))


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    jobs = plan(
        tasks=pick(kw.get("tasks", "all"), TASKS),
        variants=tuple(kw.get("variants", ",".join(VARIANTS)).split(",")),
        seeds=tuple(int(s) for s in kw.get("seeds", "0,1,2,3,4,5,6,7").split(",")),
        steps=int(kw.get("steps", 1_000_000)),
        save_dir=kw.get("save_dir", SAVE_DIR),
        episodes=int(kw.get("episodes", 100)),
    )
    if kw.get("dry") == "1":
        for task, v, seed, rc, ec in jobs:
            agent, train = build_agent_config(rc)
            keys = ("alpha", "eta_temperature", "discount", "target_agg", "target_use_next", "guidance_agg", "q_agg")
            print(task, v, seed, {k: agent[k] for k in keys}, "steps", train["offline_steps"], run_name(rc, ec))
        print(len(jobs), "runs")
        return
    from gfp_eta.train import train

    for task, v, seed, rc, ec in jobs:
        log = train(rc, ec)
        final = log.get("final", {})
        print(json.dumps(dict(task=task, variant=v, seed=seed, actor=final.get("actor_final"),
                              vabc=final.get("vabc_final"))), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
