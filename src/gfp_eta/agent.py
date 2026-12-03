r"""`EtaGFPAgent`: the authors' GFP agent with a temperature that can vary.

The agent is the authors' `GFPAgent` (upstream/agents/gfp.py), subclassed.  Only
the methods that touch `eta` are overridden; the critic loss, the networks, the
flow integration, the target update, the action sampling and `create` are
inherited unchanged.

Why a subclass is needed at all.  Upstream reads the temperature from
`self.config["eta_temperature"]`, and `config` is a `nonpytree_field`, i.e. part
of the jit *signature* rather than the traced data.  Changing it during training
would retrace and recompile the update step on every step.  So here `eta` is a
traced scalar threaded through

    update -> total_loss -> actor_loss -> compute_guidance

and the agent carries an `EtaState` (a pytree) holding the controller's step
counter and EMAs.  With `EtaConfig(mode="constant")` the result is the authors'
algorithm exactly: same formula, same random streams, same order of operations.
`scripts/selftest.py` checks that against upstream, step for step.

Everything the temperature study needs to measure is computed inside the same
forward pass and returned in the info dict (`eta/...`), and `guidance_probe`
exposes the *per-sample* logits so that the effect of eta can be mapped exactly
from one batch, without training anything.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from . import eta as eta_mod
from .eta import EtaConfig, EtaState
from .upstream import GFPAgent, GPU_dataset_sample, nonpytree_field

#: prefix under which the raw per-step statistics travel out of the loss.
_STAT_PREFIX = "_etastat/"


class EtaGFPAgent(GFPAgent):
    """GFP with a variable guidance temperature."""

    eta_state: Any = None
    eta_cfg: Any = nonpytree_field(default=None)
    total_steps: int = nonpytree_field(default=1_000_000)

    # ------------------------------------------------------------------
    # the guidance weight
    # ------------------------------------------------------------------
    def compute_guidance(self, batch, actor_acts, vabc_acts, lam, eta, baseline_acts=None):
        """Paper Eq. 10, with `eta` traced instead of read from the config.

        The weight itself is computed with the authors' expression, unchanged,
        so that a constant `eta` reproduces upstream bit for bit.  `eta` may be
        a scalar or one value per sample (see `flow_time_power`).
        """
        obs = batch["observations"]

        if baseline_acts is None:
            q_ref = self.value_with_all_options(
                self.config["guidance_agg"], obs, actor_acts, vabc_acts
            )
        else:
            q_actor = jnp.mean(jax.vmap(lambda a: self.critic_eval(obs, a))(baseline_acts), axis=0)
            agg = self.config["guidance_agg"]
            if agg == "actor":
                q_ref = q_actor
            else:
                q_vabc = self.critic_eval(obs, vabc_acts)
                q_ref = dict(
                    vabc=q_vabc,
                    min=jnp.minimum(q_actor, q_vabc),
                    max=jnp.maximum(q_actor, q_vabc),
                    mean=(q_actor + q_vabc) / 2,
                )[agg]
        q_data = self.critic_eval(obs, batch["actions"])
        scale = lam / eta

        assert self.config["guidance_fn"] in ["softmax", "advantage"]
        scl_q_data = scale * q_data
        scl_q_ref = scale * q_ref
        if self.config["guidance_fn"] == "softmax":
            log_denominator = logsumexp(
                jnp.stack([scl_q_data, scl_q_ref], axis=-1), axis=-1
            )
            guidance = jnp.exp(scl_q_data - log_denominator)
        else:
            guidance = jnp.exp(scl_q_data - scl_q_ref)

        # --- what the controllers and the logs need ---
        lam_dq = lam * (q_data - q_ref)
        stats = eta_mod.guidance_stats(guidance, lam_dq, eta)

        if self.config["log_metrics"]:
            info = {
                "q_data": q_data.mean(),
                "q_ref": q_ref.mean(),
                "scaled_q_data": scl_q_data.mean(),
                "scaled_q_ref": scl_q_ref.mean(),
                "guidance": guidance.mean(),
                "guidance_std": guidance.std(),
                # the authors' threshold diagnostics (their Fig. 4b/4d)
                "guidance_above_01": jnp.mean(guidance > 0.01),
                "guidance_above_10": jnp.mean(guidance > 0.1),
                "guidance_above_25": jnp.mean(guidance > 0.25),
                "guidance_above_40": jnp.mean(guidance > 0.4),
                "guidance_above_50": jnp.mean(guidance > 0.5),
                "guidance_above_75": jnp.mean(guidance > 0.75),
                # and the ones this project adds
                "spread": stats["spread"],
                "sharpness": stats["sharpness"],
                "ess": stats["ess"],
                "winrate": stats["winrate"],
                "logit_abs": stats["logit_abs"],
                "frac_g_exact_zero": stats["frac_g_exact_zero"],
            }
        else:
            info = dict()
        return guidance, info, stats

    # ------------------------------------------------------------------
    # the actor / VaBC loss
    # ------------------------------------------------------------------
    def actor_loss(self, batch, grad_params, rng, eta):
        """The authors' actor + VaBC loss, with the temperature threaded in."""
        cfg = self.eta_cfg
        batch_size, action_dim = batch["actions"].shape
        # the same four-way split as upstream, so the noise streams match.
        rng, distill_rng, flow_x_rng, flow_t_rng = jax.random.split(rng, 4)

        # Distillation loss
        noises = jax.random.normal(distill_rng, (batch_size, action_dim))
        target_vabc_acts = self.compute_flow_actions(
            batch["observations"], noises=noises
        )
        actor_acts = self.network.select("actor")(
            batch["observations"], noises, params=grad_params
        )
        distill_loss = jnp.mean((actor_acts - target_vabc_acts) ** 2)

        # Q loss
        actor_acts = jnp.clip(actor_acts, -1, 1)
        qs = self.network.select("critic")(batch["observations"], actions=actor_acts)
        q = getattr(jnp, self.config["q_agg"])(qs, axis=0)
        q_loss = -q.mean()
        lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
        if self.config["normalize_q_loss"]:
            q_loss = lam * q_loss

        # == VaBC loss ==
        # Noising
        x_0 = jax.random.normal(flow_x_rng, (batch_size, action_dim))
        x_1 = batch["actions"]
        t = jax.random.uniform(flow_t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        # Guidance * error
        pred = self.network.select("vabc")(
            batch["observations"], x_t, t, params=grad_params
        )
        flow_error = jnp.mean((pred - vel) ** 2, axis=1)

        stats = dict()
        if not cfg.guidance_enabled:
            # the paper's eta == 0 sentinel: plain (unweighted) flow matching.
            VaBC_loss = jnp.mean(flow_error)
            g_info = dict()
        else:
            # eta may additionally be modulated along the flow time t.
            eta_eff = eta * eta_mod.flow_time_scale(cfg, t)[:, 0]
            n_base = self.config.get("baseline_samples", 1)
            baseline_acts = None
            if n_base > 1:
                obs = batch["observations"]
                extra = jax.random.normal(
                    jax.random.fold_in(rng, 1), (n_base - 1, batch_size, action_dim)
                )
                more = jax.vmap(
                    lambda z: jnp.clip(self.network.select("actor")(obs, z), -1, 1)
                )(extra)
                baseline_acts = jax.lax.stop_gradient(
                    jnp.concatenate([actor_acts[None], more], axis=0)
                )
            guidance, g_info, stats = self.compute_guidance(
                batch,
                jax.lax.stop_gradient(actor_acts),
                target_vabc_acts,
                lam,
                eta_eff,
                baseline_acts,
            )
            VaBC_loss = jnp.mean(guidance * flow_error)

        # --- statistics of pi_theta, for the policy-driven temperatures ---
        # The actor/VaBC gap is the quantity alpha already penalises, so it is
        # free; the value-dispersion probe costs K extra evaluations.
        stats["gap"] = jax.lax.stop_gradient(distill_loss)
        if cfg.needs_policy_probe:
            probe_rng = jax.random.fold_in(rng, 0)
            obs = batch["observations"]
            probe_noises = jax.random.normal(
                probe_rng, (cfg.policy_probe_samples, batch_size, action_dim)
            )

            def probe_one(noise):
                acts = jnp.clip(self.network.select("actor")(obs, noise), -1, 1)
                return self.critic_eval(obs, acts)

            probe_qs = jax.lax.stop_gradient(jax.vmap(probe_one)(probe_noises))
            stats["dispersion"] = lam * jnp.mean(jnp.std(probe_qs, axis=0))

        # Total loss
        actor_loss = VaBC_loss + self.config["alpha"] * distill_loss + q_loss
        if self.config["log_metrics"]:
            info = dict(
                actor_loss=actor_loss,
                VaBC_loss=VaBC_loss,
                distill_loss=distill_loss,
                q_loss=q_loss,
                **g_info,
            )
            if "dispersion" in stats:
                info["policy_dispersion"] = stats["dispersion"]
        else:
            info = dict()
        return actor_loss, info, stats

    # ------------------------------------------------------------------
    # total loss
    # ------------------------------------------------------------------
    def total_loss(self, batch, grad_params, rng=None, eta=None):
        """Critic + actor/VaBC, exactly as upstream, plus the raw statistics."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f"critic/{k}"] = v

        actor_loss, actor_info, stats = self.actor_loss(
            batch, grad_params, actor_rng, eta
        )
        for k, v in actor_info.items():
            info[f"actor/{k}"] = v
        for k, v in stats.items():
            info[f"{_STAT_PREFIX}{k}"] = jax.lax.stop_gradient(v)

        loss = critic_loss + actor_loss
        return loss, info

    # ------------------------------------------------------------------
    # the update step
    # ------------------------------------------------------------------
    def _split_stats(self, info, eta):
        """Pull the controller's statistics out of the loss's info dict."""
        stats, clean = {}, {}
        for k, v in info.items():
            if k.startswith(_STAT_PREFIX):
                stats[k[len(_STAT_PREFIX) :]] = v
            else:
                clean[k] = v
        # a guidance-free step (eta == 0) measures nothing; zeros keep the
        # controller well defined and the step counter moving.
        for key in ("spread", "sharpness", "ess", "mass", "winrate"):
            stats.setdefault(key, jnp.zeros((), jnp.float32))
        clean["eta/eta"] = eta
        return clean, stats

    def _one_update(self, batch, rng):
        """One gradient step at the temperature the schedule asks for.

        `rng` is consumed exactly as upstream consumes it -- one split into the
        key carried forward and the key the loss uses -- so the noise streams
        of a constant-eta run match the reference implementation's step for
        step.
        """
        # A constant temperature is passed as the Python constant it is, so the
        # compiled expression matches upstream's exactly; everything else is a
        # traced scalar coming out of the schedule or the controller.
        eta = eta_mod.static_eta(self.eta_cfg)
        if eta is None:
            eta = eta_mod.eta_for_step(self.eta_cfg, self.eta_state, self.total_steps)
        rng, loss_rng = jax.random.split(rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=loss_rng, eta=eta)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, "critic")

        info, stats = self._split_stats(info, eta)
        new_eta_state = eta_mod.update_eta_state(self.eta_cfg, self.eta_state, stats)
        info.update(eta_mod.state_log(new_eta_state))
        return (
            self.replace(network=new_network, rng=rng, eta_state=new_eta_state),
            info,
        )

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with an information dict."""
        return self._one_update(batch, self.rng)

    @partial(jax.jit, static_argnames=("n_steps_fused", "dataset_size", "batch_size"))
    def multi_sample_and_update(
        self,
        n_steps_fused,
        dataset,
        dataset_size,
        batch_size,
    ):
        """The authors' fused sample+update, with eta recomputed per inner step.

        The controller therefore runs inside the compiled region: an adaptive
        temperature costs no host synchronisation and no extra forward pass.
        """
        _agent = self
        for _ in range(n_steps_fused):
            batch, rng = GPU_dataset_sample(
                _agent.rng, dataset, batch_size, dataset_size
            )
            _agent, info = _agent._one_update(batch, rng)
        return _agent, info

    # ------------------------------------------------------------------
    # analysis hook
    # ------------------------------------------------------------------
    @partial(jax.jit, static_argnames=("n_policy_samples",))
    def guidance_probe(self, batch, seed, n_policy_samples=8):
        """Per-sample guidance logits for one batch, without taking a step.

        Returns the pieces the guidance is built from, so that the effect of
        *any* eta can be computed afterwards on the host from one forward pass
        (see `gfp_eta.filter`).  This reproduces exactly what `actor_loss` would
        see: `lam` from the online critic on the actor's actions, `q_data` and
        `q_ref` from the target critic, and the same clipping.

        Also returns the two statistics of pi_theta used by the policy-driven
        temperatures: the actor/VaBC distillation gap, and the dispersion of
        lam*Q over `n_policy_samples` draws of the actor's input noise.
        """
        obs = batch["observations"]
        batch_size, action_dim = batch["actions"].shape
        noise_rng, probe_rng = jax.random.split(seed)

        noises = jax.random.normal(noise_rng, (batch_size, action_dim))
        vabc_acts = self.compute_flow_actions(obs, noises=noises)
        actor_acts = self.network.select("actor")(obs, noises)
        gap = jnp.mean((actor_acts - vabc_acts) ** 2)
        actor_acts = jnp.clip(actor_acts, -1, 1)

        qs = self.network.select("critic")(obs, actions=actor_acts)
        q_online = getattr(jnp, self.config["q_agg"])(qs, axis=0)
        lam = 1 / jnp.abs(q_online).mean()

        q_data = self.critic_eval(obs, batch["actions"])
        q_ref = self.value_with_all_options(
            self.config["guidance_agg"], obs, actor_acts, vabc_acts
        )

        probe_noises = jax.random.normal(
            probe_rng, (n_policy_samples, batch_size, action_dim)
        )

        def probe_one(noise):
            acts = jnp.clip(self.network.select("actor")(obs, noise), -1, 1)
            return self.critic_eval(obs, acts)

        probe_qs = jax.vmap(probe_one)(probe_noises)

        return dict(
            lam=lam,
            q_data=q_data,
            q_ref=q_ref,
            lam_dq=lam * (q_data - q_ref),
            q_online_actor=q_online,
            policy_gap=gap,
            policy_q_std=lam * jnp.std(probe_qs, axis=0),
        )

    # ------------------------------------------------------------------
    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
        eta_cfg: EtaConfig | None = None,
        total_steps: int = 1_000_000,
    ):
        """The authors' `create`, plus the temperature controller's state."""
        eta_cfg = EtaConfig() if eta_cfg is None else eta_cfg
        # keep the config's own eta meaningful for provenance and for the
        # inherited `switch_config_to_online`.
        config = dict(config)
        config["eta_temperature"] = float(eta_cfg.nominal_eta())
        agent = super().create(seed, ex_observations, ex_actions, config)
        return agent.replace(
            eta_state=EtaState.create(eta_cfg),
            eta_cfg=eta_cfg,
            total_steps=int(total_steps),
        )
