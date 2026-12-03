from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from gfp_eta.config import RunConfig, build_agent_config
from gfp_eta.eta import EtaConfig

TASK = "cube-double-noisy-singletask-task2-v0"
ETA_STAR = 1e-4
SAVE_DIR = "output/eta_quick"

ARMS = {
    "A": EtaConfig(mode="constant", eta=ETA_STAR),
    "B": EtaConfig(mode="constant", eta=0.0),
    "C": EtaConfig(mode="ramp", ramp_kind="logdecay", eta=ETA_STAR, ramp_start=1e-1, ramp_tau=50_000.0),
}


def run_cfg(seed, steps=300_000, save_dir=SAVE_DIR):
    return RunConfig(
        dataset_id=TASK, seed=seed, preset="paper", offline_steps=steps,
        eval_episodes=100, eval_interval=steps, log_interval=5_000,
        checkpoint_interval=50_000, save_dir=save_dir,
    )


def plan(arms=("A", "B", "C"), seeds=(0, 1), steps=300_000, save_dir=SAVE_DIR):
    return [(arm, seed, run_cfg(seed, steps, save_dir), ARMS[arm]) for seed in seeds for arm in arms]


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    arms = tuple(kw.get("arms", "A,B,C").split(","))
    seeds = tuple(int(s) for s in kw.get("seeds", "0,1").split(","))
    steps = int(kw.get("steps", 300_000))
    save_dir = kw.get("save_dir", SAVE_DIR)
    jobs = plan(arms, seeds, steps, save_dir)
    if kw.get("dry") == "1":
        for arm, seed, rc, ec in jobs:
            agent, train = build_agent_config(rc)
            keys = ("alpha", "eta_temperature", "batch_size", "discount", "q_agg", "target_agg", "guidance_agg", "flow_steps")
            print(arm, seed, {k: agent[k] for k in keys}, "eta cfg:", ec.mode, ec.eta, ec.ramp_kind, ec.ramp_start, ec.ramp_tau,
                  "| steps", train["offline_steps"], "episodes", train["eval_episodes"], "eval_interval", train["eval_interval"],
                  "fused", train["n_steps_fused"])
        return
    from gfp_eta.train import train

    for arm, seed, rc, ec in jobs:
        log = train(rc, ec)
        print(json.dumps(dict(arm=arm, seed=seed, final=log.get("final")), default=str), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
