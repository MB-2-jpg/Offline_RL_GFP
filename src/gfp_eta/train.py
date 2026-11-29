"""The offline training loop: GFP on an OGBench or Minari task, with a variable temperature.

This replaces the authors' `upstream/main.py` -- not the algorithm, which is
imported from them unchanged, but the orchestration: Hydra, wandb, checkpoints
and the OGBench/D4RL branches are dropped in favour of one JSON log per run, so
a sweep is reproducible from a notebook and resumable after a disconnect.

Kept from the authors' loop: the dataset resident on the accelerator with
sampling fused into the compiled update (`n_steps_fused`, their
`dataset_on_gpu=True` path), evaluation of *both* policies (the one-step actor
`pi_theta` and the multi-step VaBC flow `pi_omega`), and their logging cadence.
"""

from __future__ import annotations

import json
import os
import time

import flax.serialization
import jax
import numpy as np

from .agent import EtaGFPAgent
from .config import RunConfig, build_agent_config, config_summary, run_name
from .data import is_ogbench, load_dataset, make_device_dataset
from .eta import EtaConfig
from .evaluation import OGBenchEvaluator, evaluate_vector
from .upstream import UPSTREAM_COMMIT


def _to_float(x):
    """Device scalar -> python float, dropping anything non-scalar."""
    try:
        return float(np.asarray(x).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return None


def _info_to_row(step, info):
    row = {"step": int(step)}
    for k, v in sorted(info.items()):
        f = _to_float(v)
        if f is not None:
            row[k] = f
    return row


def train(
    run_cfg: RunConfig | None = None,
    eta_cfg: EtaConfig | None = None,
    progress: bool = True,
    force: bool = False,
    action_space=None,
):
    """Train one run and write `<save_dir>/<run_name>/log.json`.

    A run whose log already exists is returned untouched unless `force=True`,
    which is what makes a sweep resumable: re-running it only does the work
    that is missing.

    `action_space`, if given, changes the space the agent acts in and nothing
    else. It is called as `action_space(dataset, dataset_size, run_cfg,
    train_cfg)` once the data is on the device, and returns
    `(dataset, wrap, info)`: the dataset with its `actions` re-expressed, a
    function turning the agent's samplers into environment policies, and a
    dict logged under `action_space`. Training, logging and evaluation (the
    authors' protocol) are otherwise identical. See `latent_gfp`.
    """
    run_cfg = RunConfig() if run_cfg is None else run_cfg
    eta_cfg = EtaConfig() if eta_cfg is None else eta_cfg

    name = run_name(run_cfg, eta_cfg)
    out_dir = os.path.join(run_cfg.save_dir, name)
    log_path = os.path.join(out_dir, "log.json")
    if os.path.exists(log_path) and not force:
        with open(log_path) as f:
            log = json.load(f)
        if log.get("eval_error") or log.get("final", {}).get("eval_error"):
            # a run without scores is not a result: train it again
            print(f"[redo] {name}: its evaluation had failed "
                  f"({log.get('eval_error') or log['final']['eval_error']})")
        else:
            if progress:
                print(f"[skip] {name} (log.json exists)")
            return log

    agent_cfg, train_cfg = build_agent_config(run_cfg)
    steps = train_cfg["offline_steps"]
    n_fused = train_cfg["n_steps_fused"]
    batch_size = agent_cfg["batch_size"]

    transitions, make_eval_env, ds_info = load_dataset(
        run_cfg.dataset_id, cache_dir=run_cfg.cache_dir
    )
    ogbench = is_ogbench(run_cfg.dataset_id)
    dataset, dataset_size = make_device_dataset(transitions)
    del transitions
    wrap, space_info = (lambda fn: fn), None
    if action_space is not None:
        dataset, wrap, space_info = action_space(
            dataset, dataset_size, run_cfg, train_cfg
        )
    ex_o = dataset["observations"][:2]
    ex_a = dataset["actions"][:2]

    agent = EtaGFPAgent.create(
        run_cfg.seed, ex_o, ex_a, dict(agent_cfg), eta_cfg, total_steps=steps
    )

    log = config_summary(run_cfg, eta_cfg)
    log.update(
        dataset_info=ds_info,
        action_space=space_info,
        upstream_commit=UPSTREAM_COMMIT,
        jax_devices=[str(d) for d in jax.devices()],
        train_metrics=[],
        evals=[],
    )

    # Evaluation needs a MuJoCo environment; training does not.  A broken
    # mujoco install therefore used to destroy a finished run at its first
    # evaluation -- 25,000 gradient steps thrown away for a missing wheel.  The
    # first failure is recorded, evaluation is switched off for the rest of the
    # run, and the guidance diagnostics (which is what the temperature study
    # reads) are still logged and written out.
    # Fail in one second, not after 100k steps: build and step the evaluation
    # environment before training. (A missing EGL/OpenGL library used to
    # surface only at the first evaluation and cost the run its scores.)
    try:
        _env = make_eval_env()
        _env.reset(seed=0)
        _env.step(_env.action_space.sample())
        _env.close()
    except Exception as exc:
        raise RuntimeError(
            f"the evaluation environment cannot run here ({type(exc).__name__}: {exc}).\n"
            f"MUJOCO_GL={os.environ.get('MUJOCO_GL')!r}. Evaluation needs no rendering: "
            f"restart the kernel and run the notebook's first cell again (it picks a "
            f"working MUJOCO_GL), or set MUJOCO_GL=osmesa / unset it before any import."
        ) from exc

    eval_state = {"error": None}

    def do_eval(step, t0):
        if eval_state["error"] is not None:
            return None
        try:
            return _do_eval(step, t0)
        except Exception as exc:
            eval_state["error"] = f"{type(exc).__name__}: {exc}"
            log["eval_error"] = eval_state["error"]
            print(
                f"    !! evaluation failed at step {step} and is disabled for "
                f"the rest of this run:\n       {eval_state['error']}\n"
                f"       Training and all guidance diagnostics continue; the "
                f"run will have no scores.\n"
                f"       Diagnose with: python scripts/check_env.py",
                flush=True,
            )
            return None

    ogb_eval = {"obj": None}

    def _evaluate(agent_fn, seed):
        if ogbench:
            if ogb_eval["obj"] is None:
                ogb_eval["obj"] = OGBenchEvaluator(
                    make_eval_env,
                    num_eval_episodes=train_cfg["eval_episodes"],
                    n_envs=min(run_cfg.n_eval_envs, train_cfg["eval_episodes"]),
                )
            return ogb_eval["obj"](agent_fn, seed=seed)
        return evaluate_vector(
            agent_fn,
            make_eval_env,
            ds_info["ref_scores"],
            num_eval_episodes=train_cfg["eval_episodes"],
            n_envs=min(run_cfg.n_eval_envs, train_cfg["eval_episodes"]),
            seed=seed,
        )

    def _do_eval(step, t0):
        entry = {"step": int(step), "wallclock_s": time.time() - t0}
        seed = run_cfg.seed * 1000 + 1 + int(step)
        entry["actor"] = _evaluate(wrap(agent.sample_actions), seed)
        if train_cfg["eval_flow_policy"]:
            entry["vabc"] = _evaluate(wrap(agent.sample_flow_actions), seed)
        log["evals"].append(entry)
        if progress:
            a = entry["actor"]["normalized_score"]
            v = entry.get("vabc", {}).get("normalized_score", float("nan"))
            print(f"    eval @{step:>8d}: actor {a:7.2f}   vabc {v:7.2f}")
        return entry

    if progress:
        print(f"[run ] {name}")
        print(
            f"    {ds_info['n_transitions']:,} transitions, "
            f"obs {ds_info['ob_dim']}, act {ds_info['action_dim']}, "
            f"alpha {agent_cfg['alpha']:g}, batch {batch_size}, "
            f"{steps:,} steps, eta mode {eta_cfg.mode}"
        )

    t0 = time.time()
    step = 0
    log_interval = train_cfg["log_interval"]
    eval_interval = train_cfg["eval_interval"]
    next_log, next_eval = log_interval, eval_interval
    # The authors' final score (their main.py, `is_final=True`): on OGBench the
    # mean of the evaluations at the last three checkpoints, 1e5 steps apart
    # at their 1e6-step budget, i.e. at 80%, 90% and 100% of training -- the
    # same fractions at any budget; on Minari / D4RL the last evaluation.
    if ogbench:
        final_points = sorted(
            {int(round(steps * f)) // n_fused * n_fused for f in (0.8, 0.9)} | {steps}
        )
    else:
        final_points = [steps]
    pending_final = [p for p in final_points if p > 0]

    # --- checkpoint / resume: a 1e6-step run can outlive a Colab session ---
    ckpt_every = run_cfg.checkpoint_interval or 0
    ckpt_path = os.path.join(out_dir, "checkpoint.msgpack")
    ckpt_meta = os.path.join(out_dir, "checkpoint.json")

    def save_checkpoint():
        os.makedirs(out_dir, exist_ok=True)
        with open(ckpt_path + ".tmp", "wb") as f:
            f.write(flax.serialization.to_bytes(agent))
        with open(ckpt_meta + ".tmp", "w") as f:
            json.dump(dict(step=step, next_log=next_log, next_eval=next_eval,
                           pending_final=pending_final,
                           elapsed_s=time.time() - t0,
                           train_metrics=log["train_metrics"], evals=log["evals"]),
                      f, default=str)
        os.replace(ckpt_path + ".tmp", ckpt_path)  # atomic: a disconnect
        os.replace(ckpt_meta + ".tmp", ckpt_meta)  # never leaves half a file

    if ckpt_every and os.path.exists(ckpt_path) and os.path.exists(ckpt_meta):
        with open(ckpt_path, "rb") as f:
            agent = flax.serialization.from_bytes(agent, f.read())
        with open(ckpt_meta) as f:
            meta = json.load(f)
        step, next_log, next_eval = meta["step"], meta["next_log"], meta["next_eval"]
        pending_final = meta["pending_final"]
        log["train_metrics"], log["evals"] = meta["train_metrics"], meta["evals"]
        log["resumed_from_step"] = step
        t0 -= meta["elapsed_s"]
        if progress:
            print(f"    resumed from checkpoint at step {step:,}", flush=True)
    next_ckpt = (step // ckpt_every + 1) * ckpt_every if ckpt_every else None

    while step < steps:
        chunk = min(n_fused, steps - step)
        agent, info = agent.multi_sample_and_update(
            chunk, dataset, dataset_size, batch_size
        )
        step += chunk

        if step >= next_log or step >= steps:
            row = _info_to_row(step, info)
            log["train_metrics"].append(row)
            next_log = step + log_interval
            if progress:
                elapsed = time.time() - t0
                rate = step / max(elapsed, 1e-9)
                eta_s = (steps - step) / max(rate, 1e-9)
                print(
                    f"    step {step:>8d}/{steps}  "
                    f"eta={row.get('eta/eta', float('nan')):.3e}  "
                    f"g={row.get('actor/guidance', float('nan')):.3f}  "
                    f"sharp={row.get('actor/sharpness', float('nan')):.3f}  "
                    f"ess={row.get('actor/ess', float('nan')):.3f}  "
                    f"q={row.get('critic/q_mean', float('nan')):+.1f}  "
                    f"[{rate:.0f} st/s, {eta_s/60:.1f} min left]",
                    flush=True,
                )

        hit_final = bool(pending_final) and step >= pending_final[0]
        if step >= next_eval or step >= steps or hit_final:
            do_eval(step, t0)
            next_eval = step + eval_interval
            while pending_final and step >= pending_final[0]:
                pending_final.pop(0)

        if next_ckpt and step >= next_ckpt and step < steps:
            save_checkpoint()
            next_ckpt = step + ckpt_every

    if ogb_eval["obj"] is not None:
        ogb_eval["obj"].close()

    log["wallclock_s"] = time.time() - t0

    # --- the summary other tooling reads ---
    final = {}
    if eval_state["error"] is not None:
        final["eval_error"] = eval_state["error"]
    for comp in ("actor", "vabc"):
        scores = [
            ev[comp]["normalized_score"] for ev in log["evals"] if comp in ev
        ]
        last3 = [
            ev[comp]["normalized_score"]
            for ev in log["evals"]
            if comp in ev and ev["step"] >= final_points[0]
        ]
        if scores:
            # the authors' protocol: OGBench, mean over the last three
            # checkpoints; Minari / D4RL, the last evaluation
            final[f"{comp}_final"] = float(np.mean(last3 or scores[-1:]))
            final[f"{comp}_final_n_evals"] = len(last3)
            final[f"{comp}_best"] = float(np.max(scores))
            final[f"{comp}_last"] = float(scores[-1])
    # time-averaged diagnostics over the second half of training, where the
    # controllers have settled and the critic is no longer pure noise.
    rows = log["train_metrics"]
    half = rows[len(rows) // 2 :] if rows else []
    for key in (
        "eta/eta",
        "eta/eta_used",
        "eta/spread_ema",
        "eta/sharpness_ema",
        "eta/ess_ema",
        "eta/mass_ema",
        "eta/winrate_ema",
        "eta/gap_ema",
        "eta/dispersion_ema",
        "actor/guidance",
        "actor/sharpness",
        "actor/ess",
        "actor/winrate",
        "actor/logit_abs",
        "actor/spread",
        "actor/frac_g_exact_zero",
        # the authors' Fig. 4b/4d diagnostic: P(g > delta)
        "actor/guidance_above_01",
        "actor/guidance_above_10",
        "actor/guidance_above_25",
        "actor/guidance_above_40",
        "actor/guidance_above_50",
        "actor/guidance_above_75",
        "actor/distill_loss",
        "critic/q_mean",
    ):
        vals = [r[key] for r in half if key in r]
        if vals:
            final[f"mean_{key}"] = float(np.mean(vals))
    # a variable temperature is placed on the paper's eta axis at its
    # geometric mean over the whole run (eta spans decades).
    etas = [r["eta/eta"] for r in rows if r.get("eta/eta", 0) > 0]
    if etas:
        final["geomean_eta"] = float(10 ** np.mean(np.log10(etas)))
    log["final"] = final

    os.makedirs(out_dir, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=1, default=str)
    if run_cfg.save_agent:
        with open(os.path.join(out_dir, "agent.msgpack"), "wb") as f:
            f.write(flax.serialization.to_bytes(agent))
    for p in (ckpt_path, ckpt_meta):  # the run is complete; the log is the record
        if os.path.exists(p):
            os.remove(p)
    if progress:
        print(
            f"    done in {log['wallclock_s']/60:.1f} min -> {log_path}",
            flush=True,
        )
    return log


def probe_run(
    dataset_id: str,
    eta_cfg: EtaConfig | None = None,
    steps: int = 2000,
    probe_at=(),
    preset: str = "smoke",
    seed: int = 0,
    cache_dir: str = "output/cache",
    batch_size: int | None = None,
    probe_batch: int = 4096,
    n_steps_fused: int = 4,
    progress: bool = True,
):
    """Train briefly, and return the per-sample guidance logits along the way.

    This is the measurement instrument the analysis uses, and it is deliberately
    *not* an experiment: it exists to obtain real values of l*dQ from a critic
    that has started to mean something, so that the effect of any temperature
    can then be computed exactly on the host (see `gfp_eta.filter`) instead of
    being swept by retraining.

    Args:
        probe_at: step counts at which to take a probe (the final step is
            always included).
        probe_batch: how many transitions to measure on.  Larger is better here
            -- it costs one forward pass and the statistics are what matter.

    Returns `(probes, info)`, where each probe is a dict of numpy arrays with
    the step it was taken at.
    """
    from .agent import EtaGFPAgent
    from .config import RunConfig, build_agent_config

    eta_cfg = EtaConfig() if eta_cfg is None else eta_cfg
    run_cfg = RunConfig(
        dataset_id=dataset_id, preset=preset, seed=seed, cache_dir=cache_dir
    )
    agent_cfg, _ = build_agent_config(run_cfg)
    if batch_size is not None:
        agent_cfg["batch_size"] = int(batch_size)

    transitions, _, ds_info = load_dataset(dataset_id, cache_dir=cache_dir)
    dataset, dataset_size = make_device_dataset(transitions)
    agent = EtaGFPAgent.create(
        seed,
        dataset["observations"][:2],
        dataset["actions"][:2],
        dict(agent_cfg),
        eta_cfg,
        total_steps=steps,
    )

    import jax.numpy as jnp

    probe_rng = jax.random.PRNGKey(seed + 12345)
    probe_idx = jax.random.randint(
        probe_rng, (min(probe_batch, dataset_size),), 0, dataset_size
    )
    probe_batch_data = {k: v[probe_idx] for k, v in dataset.items()}

    def take_probe(step):
        out = agent.guidance_probe(probe_batch_data, jax.random.PRNGKey(step + 7))
        rec = {
            k: np.asarray(v) for k, v in out.items()
        }
        rec["step"] = int(step)
        rec["eta_state"] = {
            k: float(np.asarray(v))
            for k, v in vars(agent.eta_state).items()
            if not k.startswith("_")
        }
        return rec

    targets = sorted(set(int(s) for s in probe_at if 0 < int(s) <= steps) | {steps})
    probes = [take_probe(0)]
    step = 0
    t0 = time.time()
    while step < steps:
        chunk = min(n_steps_fused, steps - step)
        agent, info = agent.multi_sample_and_update(
            chunk, dataset, dataset_size, agent_cfg["batch_size"]
        )
        step += chunk
        if targets and step >= targets[0]:
            probes.append(take_probe(step))
            targets.pop(0)
            if progress:
                print(
                    f"    probe @{step:>6d}  "
                    f"spread E|l dQ| = {np.abs(probes[-1]['lam_dq']).mean():.4f}  "
                    f"winrate = {(probes[-1]['lam_dq'] > 0).mean():.3f}  "
                    f"[{step/max(time.time()-t0, 1e-9):.0f} steps/s]",
                    flush=True,
                )
    info = dict(ds_info)
    info.update(
        steps=steps,
        alpha=agent_cfg["alpha"],
        batch_size=agent_cfg["batch_size"],
        eta_config=eta_cfg.describe(),
        probe_batch=int(len(probe_idx)),
    )
    return probes, info


def load_trained_agent(run_cfg: RunConfig, eta_cfg: EtaConfig, dataset=None):
    """The agent a finished run saved with `save_agent=True`, and its dataset.

    Rebuilds the authors' agent with the run's exact configuration, then
    restores its parameters. Returns `(agent, dataset, dataset_size, ds_info,
    make_eval_env)`, the dataset already on the device.
    """
    path = os.path.join(run_cfg.save_dir, run_name(run_cfg, eta_cfg), "agent.msgpack")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: train it with RunConfig(save_agent=True) first")
    agent_cfg, train_cfg = build_agent_config(run_cfg)
    transitions, make_eval_env, ds_info = load_dataset(
        run_cfg.dataset_id, cache_dir=run_cfg.cache_dir)
    dataset, dataset_size = make_device_dataset(transitions)
    agent = EtaGFPAgent.create(run_cfg.seed, dataset["observations"][:2],
                               dataset["actions"][:2], dict(agent_cfg), eta_cfg,
                               total_steps=train_cfg["offline_steps"])
    with open(path, "rb") as f:
        agent = flax.serialization.from_bytes(agent, f.read())
    return agent, dataset, dataset_size, ds_info, make_eval_env
