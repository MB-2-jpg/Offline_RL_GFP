from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from gfp_eta.config import RunConfig, build_agent_config, paper_eta, run_name
from gfp_eta.eta import EtaConfig

TASK = "cube-double-noisy-singletask-task2-v0"
SAVE_DIR = "output/baseline_k"
KS = (1, 4, 16)
SEEDS = (0, 1)


def jobs(ks=KS, seeds=SEEDS, steps=300_000, eval_interval=50_000, save_dir=SAVE_DIR):
    eta = EtaConfig(mode="constant", eta=paper_eta(TASK))
    return [
        (k, s, RunConfig(dataset_id=TASK, seed=s, preset="paper", offline_steps=steps, eval_episodes=20,
                         eval_interval=eval_interval, log_interval=5_000, checkpoint_interval=50_000,
                         save_dir=save_dir, baseline_samples=k), eta)
        for s in seeds for k in ks
    ]


def report(ks=KS, seeds=SEEDS, steps=300_000, eval_interval=50_000, save_dir=SAVE_DIR):
    sep = lambda n: "|" + "|".join(["-" * 3] * n) + "|"
    runs = {}
    for k, s, rc, ec in jobs(ks, seeds, steps, eval_interval, save_dir):
        p = pathlib.Path(save_dir) / run_name(rc, ec) / "log.json"
        if p.exists():
            runs[(k, s)] = json.loads(p.read_text())
    steps = sorted({e["step"] for log in runs.values() for e in log["evals"]})
    head = ["K", "seed"] + [f"{st // 1000}k" for st in steps] + ["final (80/90/100%)", "VaBC final", "mean g", "mean std g"]
    lines = ["| " + " | ".join(head) + " |", sep(len(head))]
    for k in ks:
        rows = []
        for s in seeds:
            if (k, s) not in runs:
                continue
            log = runs[(k, s)]
            ev = {e["step"]: e["actor"]["normalized_score"] for e in log["evals"]}
            tm = log["train_metrics"]
            std = float(np.mean([r["actor/guidance_std"] for r in tm if "actor/guidance_std" in r]))
            g = float(np.mean([r["actor/guidance"] for r in tm if "actor/guidance" in r]))
            vals = [ev.get(st, float("nan")) for st in steps]
            row = vals + [log["final"]["actor_final"], log["final"]["vabc_final"], g, std]
            rows.append(row)
            lines.append("| " + " | ".join([str(k), str(s)] + [f"{v:.1f}" if i < len(vals) + 2 else f"{v:.3f}" for i, v in enumerate(row)]) + " |")
        if rows:
            m = np.mean(np.array(rows, dtype=float), axis=0)
            lines.append("| " + " | ".join([f"**{k}**", "mean"] + [f"{v:.1f}" if i < len(steps) + 2 else f"{v:.3f}" for i, v in enumerate(m)]) + " |")
    text = "\n".join(lines)
    (pathlib.Path(save_dir) / "report.md").write_text(text + "\n")
    print(text)


def main(argv):
    kw = dict(a.split("=", 1) for a in argv)
    args = (tuple(int(x) for x in kw.get("ks", "1,4,16").split(",")),
            tuple(int(x) for x in kw.get("seeds", "0,1").split(",")),
            int(kw.get("steps", 300_000)), int(kw.get("eval_interval", 50_000)), kw.get("save_dir", SAVE_DIR))
    if kw.get("report") == "1":
        return report(*args)
    todo = jobs(*args)
    if kw.get("dry") == "1":
        for k, s, rc, ec in todo:
            a, t = build_agent_config(rc)
            print(k, s, {x: a[x] for x in ("alpha", "eta_temperature", "baseline_samples", "target_agg", "guidance_agg", "batch_size")},
                  t["offline_steps"], t["eval_interval"], t["eval_episodes"], run_name(rc, ec))
        return
    from gfp_eta.train import train

    for k, s, rc, ec in todo:
        log = train(rc, ec)
        print(json.dumps(dict(K=k, seed=s, actor=log["final"].get("actor_final"), vabc=log["final"].get("vabc_final"))), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
