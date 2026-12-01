from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np

from gfp_eta.config import RunConfig, build_agent_config
from gfp_eta.data import load_dataset, make_device_dataset
from gfp_eta.upstream import authors_env_tools
from kalman_value.agent import VARIANTS, KalmanValueGFPAgent


def run_name(task, variant, seed, steps):
    return f"{task}__{variant}__s{seed}__{steps // 1000}k"


def _f(x):
    try:
        return float(np.asarray(x).reshape(-1)[0])
    except Exception:
        return None


def discounted_returns(rewards, gamma):
    g = np.zeros(len(rewards))
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        g[t] = acc
    return g


class Evaluator:
    def __init__(self, make_eval_env, num_episodes, n_envs):
        import gymnasium

        self.tools = authors_env_tools()
        self.num_episodes = num_episodes
        self.n_envs = n_envs
        self.envs = gymnasium.vector.SyncVectorEnv(
            [make_eval_env] * n_envs, autoreset_mode=gymnasium.vector.AutoresetMode.DISABLED
        )

    def __call__(self, agent, seed, gamma, max_states=20000):
        np.random.seed(int(seed) % (2 ** 32 - 1))
        stats, trajs, _ = self.tools.evaluate_parallel(
            agent_fn=agent.sample_actions, envs=self.envs,
            num_eval_episodes=self.num_episodes, n_eval_envs=self.n_envs,
        )
        success = float(self.tools.extract_success_from_eval_info(self.tools.BENCHMARK_OGBENCH, stats))
        obs, acts, rets, first, ends = [], [], [], [], []
        for tr in trajs:
            if not tr["reward"]:
                continue
            r = np.asarray(tr["reward"], np.float64)
            obs.append(np.asarray(tr["observation"], np.float32))
            acts.append(np.asarray(tr["action"], np.float32))
            rets.append(discounted_returns(r, gamma))
            f = np.zeros(len(r), bool)
            f[0] = True
            first.append(f)
            ends.append(bool(tr["info"][-1].get("success", 0)) if isinstance(tr["info"][-1], dict) else False)
        obs = np.concatenate(obs)
        acts = np.concatenate(acts)
        rets = np.concatenate(rets)
        first = np.concatenate(first)
        q = []
        for i in range(0, len(obs), 4096):
            q.append(np.asarray(agent.q_values(jnp.asarray(obs[i:i + 4096]), jnp.asarray(acts[i:i + 4096]))))
        q = np.concatenate(q)
        return dict(
            success=success,
            n_states=int(len(obs)),
            q_visited=float(q.mean()),
            mc_visited=float(rets.mean()),
            overest_visited=float((q - rets).mean()),
            q_first=float(q[first].mean()),
            mc_first=float(rets[first].mean()),
            overest_first=float((q[first] - rets[first]).mean()),
            episode_length=float(stats.get("episode.length", np.nan)),
        )

    def close(self):
        self.envs.close()


def train(task, variant, seed=0, steps=300_000, eval_interval=10_000, eval_episodes=50,
          probe_interval=10_000, n_fused=10, save_dir="kalman_value/results/runs", force=False,
          n_eval_envs=10, max_steps_for_timing=None):
    name = run_name(task, variant, seed, steps)
    out = pathlib.Path(save_dir) / name
    log_path = out / "log.json"
    if log_path.exists() and not force:
        print(f"[skip] {name}")
        return json.loads(log_path.read_text())

    run_cfg = RunConfig(dataset_id=task, seed=seed, preset="paper", offline_steps=steps)
    agent_cfg, _ = build_agent_config(run_cfg)
    published = dict(target_agg=agent_cfg["target_agg"], q_agg=agent_cfg["q_agg"])
    agent_cfg.update(VARIANTS[variant])
    batch_size = agent_cfg["batch_size"]
    gamma = agent_cfg["discount"]

    transitions, make_eval_env, ds_info = load_dataset(task)
    dataset, dataset_size = make_device_dataset(transitions)
    del transitions
    agent = KalmanValueGFPAgent.create(seed, dataset["observations"][:2], dataset["actions"][:2], dict(agent_cfg))

    rs = np.random.RandomState(12345)
    idx = jnp.asarray(rs.randint(0, dataset_size, size=2048))
    probe_batch = {k: dataset[k][idx] for k in ("observations", "next_observations")}

    evaluator = Evaluator(make_eval_env, eval_episodes, min(n_eval_envs, eval_episodes)) if eval_interval else None
    log = dict(task=task, variant=variant, seed=seed, steps=steps, eval_episodes=eval_episodes,
               published=published,
               agent_config={k: (list(v) if isinstance(v, tuple) else v) for k, v in agent_cfg.items()},
               dataset_info={k: v for k, v in ds_info.items() if isinstance(v, (int, float, str))},
               devices=[str(d) for d in jax.devices()], train=[], probes=[], evals=[])

    final_points = sorted({int(round(steps * f)) // n_fused * n_fused for f in (0.8, 0.9)} | {steps})
    eval_points = set(final_points)
    if eval_interval:
        eval_points |= set(range(eval_interval, steps + 1, eval_interval))
    print(f"[run ] {name}: alpha {agent_cfg['alpha']:g} eta {agent_cfg['eta_temperature']:g} "
          f"q_agg {agent_cfg['q_agg']} batch {batch_size} gamma {gamma}", flush=True)

    t0 = time.time()
    train_time = 0.0
    timed_steps = 0
    step = 0
    compile_s = None
    eval_s = 0.0
    while step < steps:
        ts = time.time()
        agent, info = agent.multi_sample_and_update(n_fused, dataset, dataset_size, batch_size)
        jax.block_until_ready(agent.rng)
        dt = time.time() - ts
        step += n_fused
        if compile_s is None:
            compile_s = dt
        else:
            train_time += dt
            timed_steps += n_fused
        if max_steps_for_timing and step >= max_steps_for_timing:
            break
        if step % probe_interval == 0:
            row = dict(step=step, wallclock_s=time.time() - t0, s_per_step=train_time / max(timed_steps, 1))
            row.update({k: _f(v) for k, v in info.items()})
            log["train"].append(row)
            pr = agent.value_probe(probe_batch, jax.random.PRNGKey(step))
            log["probes"].append(dict(step=step, **{k: _f(v) for k, v in pr.items()}))
            qm = row.get("critic/q_mean")
            print(f"    @{step:>7d} {row['s_per_step'] * 1e3:6.2f} ms/step q {qm:9.2f} "
                  f"w(probe) {_f(pr['w_mean']):.3f} [{_f(pr['w_q10']):.2f},{_f(pr['w_q90']):.2f}] "
                  f"v_th {_f(pr['v_theta']):.3g} v_om {_f(pr['v_omega']):.3g}", flush=True)
            if qm is None or not np.isfinite(qm) or abs(qm) > 1e5:
                log["diverged_at"] = step
                print("    !! diverged", flush=True)
                break
        if evaluator is not None and step in eval_points:
            te = time.time()
            ev = evaluator(agent, seed * 1000 + 1 + step, gamma)
            ev["eval_s"] = time.time() - te
            eval_s += ev["eval_s"]
            ev["step"] = step
            log["evals"].append(ev)
            print(f"    eval @{step}: success {ev['success']:.1f}%  Q-MC {ev['overest_visited']:+.2f} "
                  f"({ev['eval_s']:.0f}s)", flush=True)

    if evaluator is not None:
        evaluator.close()
    log.update(compile_s=compile_s, train_s=train_time, eval_s=eval_s,
               s_per_step=train_time / max(timed_steps, 1), total_s=time.time() - t0, steps_done=step)
    fin = [e for e in log["evals"] if e["step"] in final_points]
    if len(fin) == len(final_points):
        log["final_score"] = float(np.mean([e["success"] for e in fin]))
    out.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=1, default=str))
    print(f"[done] {name}: final {log.get('final_score')} in {log['total_s'] / 60:.1f} min "
          f"({log['s_per_step'] * 1e3:.2f} ms/step, eval {eval_s / 60:.1f} min)", flush=True)
    return log


def parse(argv):
    kw = dict(a.split("=", 1) for a in argv)
    casts = dict(seed=int, steps=int, eval_interval=int, eval_episodes=int, probe_interval=int,
                 n_fused=int, force=lambda s: s.lower() in ("1", "true", "yes"), n_eval_envs=int,
                 max_steps_for_timing=int)
    return {k: casts.get(k, str)(v) for k, v in kw.items()}


if __name__ == "__main__":
    train(**parse(sys.argv[1:]))
