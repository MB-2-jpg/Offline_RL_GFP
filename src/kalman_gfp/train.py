from __future__ import annotations

import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np

from gfp_eta.config import RunConfig, build_agent_config
from gfp_eta.data import load_dataset, make_device_dataset
from gfp_eta.evaluation import OGBenchEvaluator
from kalman_gfp.agent import KalmanGFPAgent

VARIANT_METRIC = dict(V0="iso", V1="ens", V1d="ens_diag", Vloc="ens_local", Vker="ens_kernel")


def run_name(task, variant, alpha_mult, seed, steps):
    return f"{task}__{variant}__a{alpha_mult:g}x__s{seed}__{steps // 1000}k"


def _f(x):
    try:
        return float(np.asarray(x).reshape(-1)[0])
    except Exception:
        return None


def train(task, variant, seed=0, alpha_mult=1.0, metric_r=0.25, steps=300_000, eval_interval=50_000,
          eval_episodes=50, probe_interval=10_000, n_fused=10, save_dir="kalman_metric/results/runs",
          cache_dir="output/cache", force=False, n_eval_envs=10):
    tag = f"{variant}{metric_r:g}" if variant == "Vloc" else variant
    name = run_name(task, tag, alpha_mult, seed, steps)
    out = pathlib.Path(save_dir) / name
    log_path = out / "log.json"
    if log_path.exists() and not force:
        print(f"[skip] {name}")
        return json.loads(log_path.read_text())

    run_cfg = RunConfig(dataset_id=task, seed=seed, preset="paper", offline_steps=steps)
    agent_cfg, train_cfg = build_agent_config(run_cfg)
    paper_alpha = float(agent_cfg["alpha"])
    agent_cfg["alpha"] = paper_alpha * alpha_mult
    agent_cfg["metric"] = VARIANT_METRIC[variant]
    agent_cfg["metric_r"] = metric_r
    batch_size = agent_cfg["batch_size"]

    transitions, make_eval_env, ds_info = load_dataset(task, cache_dir=cache_dir)
    dataset, dataset_size = make_device_dataset(transitions)
    del transitions
    agent = KalmanGFPAgent.create(seed, dataset["observations"][:2], dataset["actions"][:2], dict(agent_cfg))

    rs = np.random.RandomState(12345)
    idx = jnp.asarray(rs.randint(0, dataset_size, size=1024))
    probe_batch = dict(observations=dataset["observations"][idx], actions=dataset["actions"][idx])

    evaluator = OGBenchEvaluator(make_eval_env, num_eval_episodes=eval_episodes,
                                 n_envs=min(n_eval_envs, eval_episodes))
    log = dict(task=task, variant=variant, metric=agent_cfg["metric"], seed=seed, alpha_mult=alpha_mult,
               paper_alpha=paper_alpha, alpha=agent_cfg["alpha"], steps=steps, eval_episodes=eval_episodes,
               agent_config={k: (list(v) if isinstance(v, tuple) else v) for k, v in agent_cfg.items()},
               dataset_info={k: v for k, v in ds_info.items() if isinstance(v, (int, float, str))},
               devices=[str(d) for d in jax.devices()], train=[], probes=[], evals=[])

    final_points = sorted({int(round(steps * f)) // n_fused * n_fused for f in (0.8, 0.9)} | {steps})
    eval_points = sorted(set(range(eval_interval, steps + 1, eval_interval)) | set(final_points))
    print(f"[run ] {name}: {ds_info.get('n_transitions')} transitions, alpha {agent_cfg['alpha']:g} "
          f"(paper {paper_alpha:g}), batch {batch_size}, {steps} steps", flush=True)

    t0 = time.time()
    train_time = 0.0
    step = 0
    compile_s = None
    while step < steps:
        ts = time.time()
        agent, info = agent.multi_sample_and_update(n_fused, dataset, dataset_size, batch_size)
        jax.block_until_ready(agent.rng)
        dt = time.time() - ts
        if compile_s is None:
            compile_s = dt
        else:
            train_time += dt
        step += n_fused
        if step % probe_interval == 0:
            row = dict(step=step, wallclock_s=time.time() - t0,
                       s_per_step=train_time / max(step - n_fused, 1))
            row.update({k: _f(v) for k, v in info.items()})
            log["train"].append(row)
            pr = agent.probe(probe_batch, jax.random.PRNGKey(step))
            prow = dict(step=step, **{k: _f(v) for k, v in pr.items()})
            log["probes"].append(prow)
            print(f"    @{step:>7d} {row['s_per_step'] * 1e3:6.2f} ms/step  q_act {prow['q_actor']:8.2f} "
                  f"q_data {prow['q_data']:8.2f} dist {prow['dist']:.3f} cond {prow.get('sig_cond_median', float('nan')):.1f}", flush=True)
            if not np.isfinite(prow["q_actor"]) or abs(prow["q_actor"]) > 1e5:
                log["diverged_at"] = step
                print("    !! diverged", flush=True)
                break
        if step in eval_points:
            seed_e = seed * 1000 + 1 + step
            te = time.time()
            entry = dict(step=step, actor=evaluator(agent.sample_actions, seed=seed_e),
                         eval_s=None)
            entry["eval_s"] = time.time() - te
            log["evals"].append(entry)
            print(f"    eval @{step}: success {entry['actor']['normalized_score']:.1f}% "
                  f"({entry['eval_s']:.0f}s)", flush=True)

    evaluator.close()
    log["compile_s"] = compile_s
    log["train_s"] = train_time
    log["s_per_step"] = train_time / max(step - n_fused, 1)
    log["total_s"] = time.time() - t0
    fin = [e for e in log["evals"] if e["step"] in final_points]
    if fin and len(fin) == len(final_points):
        log["final_score"] = float(np.mean([e["actor"]["normalized_score"] for e in fin]))
    out.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=1, default=str))
    print(f"[done] {name}: final {log.get('final_score')} in {log['total_s'] / 60:.1f} min", flush=True)
    return log


def parse(argv):
    kw = dict(a.split("=", 1) for a in argv)
    casts = dict(seed=int, alpha_mult=float, metric_r=float, steps=int, eval_interval=int, eval_episodes=int,
                 probe_interval=int, n_fused=int, force=lambda s: s.lower() in ("1", "true", "yes"),
                 n_eval_envs=int)
    return {k: casts.get(k, str)(v) for k, v in kw.items()}


if __name__ == "__main__":
    train(**parse(sys.argv[1:]))
