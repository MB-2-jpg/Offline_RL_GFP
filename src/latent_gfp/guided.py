r"""The fair test: does a latent-space pi_omega give GFP a better *actor*?

In GFP the flow policy pi_omega (VaBC) is not what is deployed. Its job is to
guide: the actor distils its samples (`alpha * ||mu_theta(s,z) - pi_omega(s,z)||^2`)
and, for tasks whose `target_agg` uses it (cube-double-play: "mean"), the
critic's Bellman target averages Q over the actor's and pi_omega's next action.
So a better pi_omega should show in the actor's score.

`LatentGuidedAgent` is the authors' agent (through `EtaGFPAgent`) in which
**only the actor's guidance** changes. `compute_flow_actions` -- the target the
actor distils, `alpha * ||mu_theta(s,z) - pi_omega(s,z)||^2` -- integrates the
latent velocity field from the same noise z and decodes,

    pi_omega(s, z) = D(s, Phi_latent(s, z)),

so the actor's noise and the latent flow's starting point are the same vector
(latent dimension = action dimension). The critic's Bellman target keeps the
authors' VaBC (`sample_flow_actions` is pinned to it): bootstrapping the critic
on a frozen policy's actions, which the critic never sees in the data, made Q
diverge to NaN within 2e4 steps in the first version of this test. Critic
training is therefore identical in both arms. The latent flow and the VAE are
frozen; `sample_latent_actions` samples the latent pi_omega for evaluation.

`continue_training` runs both arms from the same pretrained agent for the same
number of steps, so the only difference between them is pi_omega.
"""

from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gfp_eta.agent import EtaGFPAgent
from gfp_eta.upstream import nonpytree_field

from .vae import ActionVAE


class LatentGuidedAgent(EtaGFPAgent):
    latent_params: Any = None                         # dict(flow=..., vae=...), frozen
    latent_defs: Any = nonpytree_field(default=None)  # (flow_net, vae_model, flow_steps)

    def compute_flow_actions(self, observations, noises):
        """The actor's distillation target: the latent pi_omega."""
        flow_net, vae_model, flow_steps = self.latent_defs
        z = noises
        for i in range(flow_steps):
            t = jnp.full((*observations.shape[:-1], 1), i / flow_steps)
            z = z + flow_net.apply(self.latent_params["flow"], observations, z, t) / flow_steps
        a = vae_model.apply(self.latent_params["vae"], observations, z, method=ActionVAE.decode)
        return jnp.clip(a, -1, 1)

    @jax.jit
    def sample_flow_actions(self, observations, seed, temperature=1.0):
        """The authors' VaBC, unchanged -- used by the critic's Bellman target."""
        noises = self.sample_noises(observations, seed)
        return EtaGFPAgent.compute_flow_actions(self, observations, noises)

    @jax.jit
    def sample_latent_actions(self, observations, seed, temperature=1.0):
        """The latent pi_omega (what the actor is guided by), for evaluation."""
        return self.compute_flow_actions(observations, self.sample_noises(observations, seed))

    @classmethod
    def from_agent(cls, agent, flow_net, flow_params, vae_model, vae_params, flow_steps):
        """The pretrained agent, unchanged, with pi_omega swapped for the latent flow."""
        fields = {k: getattr(agent, k) for k in
                  ("rng", "network", "config", "eta_state", "eta_cfg", "total_steps")}
        return cls(**fields, latent_params=dict(flow=flow_params, vae=vae_params),
                   latent_defs=(flow_net, vae_model, int(flow_steps)))


def continue_training(agent, dataset, dataset_size, batch_size, steps, evaluate,
                      n_fused=4, eval_fractions=(0.8, 0.9, 1.0), log_every=5000,
                      label="", progress=True):
    """`steps` more updates of `agent` (the authors' fused update), evaluating
    its actor and its pi_omega at `eval_fractions` of the way. Returns
    (agent, record) with the per-eval scores and logged training metrics."""
    eval_at = sorted({max(n_fused, int(round(f * steps)) // n_fused * n_fused) for f in eval_fractions})
    rec = dict(label=label, steps=steps, evals=[], metrics=[], diverged_at=None)
    t0, done, next_log = time.time(), 0, log_every
    while done < steps:
        k = min(n_fused, steps - done)
        agent, info = agent.multi_sample_and_update(k, dataset, dataset_size, batch_size)
        done += k
        if done >= next_log:
            row = {"step": done}
            for key in ("actor/sharpness", "actor/ess", "actor/winrate", "actor/distill_loss",
                        "critic/q_mean", "actor/guidance"):
                if key in info:
                    row[key] = float(np.asarray(info[key]).reshape(-1)[0])
            rec["metrics"].append(row)
            next_log += log_every
            if not all(np.isfinite(v) for k, v in row.items() if k != "step"):
                rec["diverged_at"] = done
                print(f"    [{label}] !! non-finite training metrics at step {done}: {row}\n"
                      f"       stopping this arm; its scores would be meaningless.", flush=True)
                break
            if progress and done % (log_every * 4) < k:
                el = time.time() - t0
                print(f"    [{label}] step {done:>7d}/{steps}  distill {row.get('actor/distill_loss', float('nan')):.4f}"
                      f"  q {row.get('critic/q_mean', float('nan')):+.1f}  [{done/el:.0f} st/s, "
                      f"{(steps-done)/max(done/el,1e-9)/60:.1f} min left]", flush=True)
        if eval_at and done >= eval_at[0]:
            eval_at.pop(0)
            guide = getattr(agent, "sample_latent_actions", agent.sample_flow_actions)
            e = dict(step=done, actor=float(evaluate(agent.sample_actions)),
                     pi_omega=float(evaluate(guide)))
            rec["evals"].append(e)
            if progress:
                print(f"    [{label}] eval @{done}: actor {e['actor']:.1f}   pi_omega {e['pi_omega']:.1f}", flush=True)
    rec["actor_final"] = float(np.mean([e["actor"] for e in rec["evals"]])) if rec["evals"] else float("nan")
    rec["pi_omega_final"] = float(np.mean([e["pi_omega"] for e in rec["evals"]])) if rec["evals"] else float("nan")
    rec["wallclock_s"] = time.time() - t0
    return agent, rec
