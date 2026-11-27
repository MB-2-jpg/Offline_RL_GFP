"""Latent-action GFP under the authors' protocol.

The run is `gfp_eta.train.train` -- the same loop, the same authors' agent, the
same per-task hyperparameters from their CSV, the same evaluation and final
score (mean of the last three checkpoints) -- with one change: the agent acts
in the latent box of a `vae.LatentActionSpace`, and its actions are decoded
before they reach the environment.

Runs are tagged `latent_<vae config>` so they sit next to the raw-action runs
of notebook 01 in the same directory without colliding.
"""

from __future__ import annotations

import dataclasses
import os

import jax.numpy as jnp

from gfp_eta.experiments import GROUPS, plan, release_memory
from gfp_eta.train import train

from .vae import VAEConfig, train_vae


def latent_action_space(vae_cfg: VAEConfig, vae_dir: str | None, progress=True):
    """The `action_space` hook `gfp_eta.train.train` calls once per run."""

    def hook(dataset, dataset_size, run_cfg, train_cfg):
        steps = vae_cfg.resolved_steps(train_cfg["offline_steps"])
        space = train_vae(dataset, dataset_size, vae_cfg, steps, seed=run_cfg.seed,
                          dataset_id=run_cfg.dataset_id, cache_dir=vae_dir,
                          progress=progress)
        u = space.to_latent(dataset["observations"], dataset["actions"])
        latent = dict(dataset)
        latent["actions"] = jnp.asarray(u)
        info = dict(kind="latent_vae", vae_config=dataclasses.asdict(vae_cfg),
                    **space.stats)
        return latent, space.wrap_policy, info

    return hook


def tag_for(vae_cfg: VAEConfig) -> str:
    return "latent_" + vae_cfg.describe()


def plan_latent(group, tasks, vae_cfg: VAEConfig, preset, seeds, save_dir, **overrides):
    """`gfp_eta.experiments.plan`, tagged as latent runs."""
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; expected {sorted(GROUPS)}")
    return plan(group, tasks, preset=preset, seeds=seeds, save_dir=save_dir,
                tag=tag_for(vae_cfg), **overrides)


def run_latent(pairs, vae_cfg: VAEConfig, vae_dir=None, progress=True):
    """Train every pair in the latent action space, skipping runs on disk."""
    import time

    hook = latent_action_space(vae_cfg, vae_dir, progress=progress)
    logs, t0 = [], time.time()
    for i, (run_cfg, eta_cfg) in enumerate(pairs, 1):
        print(f"\n[{i}/{len(pairs)}] LATENT {run_cfg.dataset_id} | "
              f"{eta_cfg.describe()} | seed {run_cfg.seed}", flush=True)
        log = train(run_cfg, eta_cfg, progress=False, action_space=hook)
        release_memory()
        f = log.get("final", {})
        el = time.time() - t0
        print(f"    actor {f.get('actor_final', float('nan')):6.2f} | "
              f"vabc {f.get('vabc_final', float('nan')):6.2f} | "
              f"{el/60:.1f} min in, ~{(len(pairs)-i)*el/i/60:.0f} min left", flush=True)
        logs.append(log)
    return logs


def default_vae_dir(out_dir):
    return os.path.join(out_dir, "vae")
