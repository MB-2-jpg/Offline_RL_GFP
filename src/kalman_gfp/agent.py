from __future__ import annotations

from typing import Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from gfp_eta.upstream import GFPAgent, ensure_distrax, ensure_on_path

ensure_on_path()
ensure_distrax()

from utils.flax_utils import ModuleDict, TrainState
from utils.networks import MLP, SinusoidalPosEmb

from . import covariance as C

METRICS = ("iso", "ens", "ens_diag", "affine")

DEFAULTS = dict(
    metric="iso",
    metric_k=16,
    metric_eps=1e-3,
    metric_shrink=True,
    affine_hidden_dims=(256, 256),
    affine_moments="discrete",
)


class AffineVelocity(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    encode_time_dim: int = 64

    @nn.compact
    def __call__(self, observations, times):
        d = self.action_dim
        te = SinusoidalPosEmb(dim=self.encode_time_dim)(times)
        h = MLP(tuple(self.hidden_dims), activate_final=True)(
            jnp.concatenate([observations, te], axis=-1)
        )
        a = nn.Dense(d * d, kernel_init=nn.initializers.normal(1e-3),
                     bias_init=nn.initializers.zeros)(h)
        b = nn.Dense(d, kernel_init=nn.initializers.normal(1e-3),
                     bias_init=nn.initializers.zeros)(h)
        a = a.reshape((*a.shape[:-1], d, d))
        return a, b

    def velocity(self, observations, x, times):
        a, b = self(observations, times)
        return jnp.einsum("...ij,...j->...i", a, x) + b


def with_defaults(config):
    out = dict(DEFAULTS)
    out.update(dict(config))
    assert out["metric"] in METRICS, out["metric"]
    return out


class KalmanGFPAgent(GFPAgent):

    def flow_actions_unclipped(self, observations, noises):
        actions = noises
        steps = self.config["flow_steps"]
        for i in range(steps):
            t = jnp.full((*observations.shape[:-1], 1), i / steps)
            vels = self.network.select("vabc")(observations, actions, t, is_encoded=True)
            actions = actions + vels / steps
        return actions

    def ensemble_cov(self, observations, rng):
        k = self.config["metric_k"]
        b = observations.shape[0]
        d = self.config["action_dim"]
        noises = jax.random.normal(rng, (b, k, d))
        obs_rep = jnp.broadcast_to(observations[:, None, :], (b, k, observations.shape[-1]))
        acts = self.flow_actions_unclipped(obs_rep, noises)
        if self.config["metric_shrink"]:
            cov, shrink = C.ledoit_wolf(acts)
        else:
            cov, _ = C.empirical_cov(acts)
            shrink = jnp.zeros(cov.shape[:-2])
        return cov, shrink

    def affine_seq(self, observations, params=None):
        steps = self.config["flow_steps"]
        b = observations.shape[0]
        ts = jnp.arange(steps, dtype=observations.dtype) / steps
        obs_rep = jnp.broadcast_to(observations[:, None, :], (b, steps, observations.shape[-1]))
        t_rep = jnp.broadcast_to(ts[None, :, None], (b, steps, 1))
        return self.network.select("affine")(obs_rep, t_rep, params=params)

    def affine_cov(self, observations):
        a_seq, b_seq = self.affine_seq(observations)
        if self.config["affine_moments"] == "ode":
            _, cov = C.affine_moments_ode(a_seq, b_seq)
        else:
            _, cov = C.affine_moments(a_seq, b_seq)
        return cov

    def metric_cov(self, observations, rng):
        metric = self.config["metric"]
        shrink = jnp.zeros((observations.shape[0],))
        if metric in ("ens", "ens_diag"):
            cov, shrink = self.ensemble_cov(observations, rng)
            if metric == "ens_diag":
                cov = C.diagonal(cov)
        else:
            cov = self.affine_cov(observations)
        cov = jax.lax.stop_gradient(cov)
        return C.normalize(cov, eps=self.config["metric_eps"]), shrink

    def affine_fm_loss(self, batch, grad_params, rng, weights):
        b, d = batch["actions"].shape
        x_rng, t_rng = jax.random.split(rng)
        x_0 = jax.random.normal(x_rng, (b, d))
        x_1 = batch["actions"]
        t = jax.random.uniform(t_rng, (b, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0
        a, bb = self.network.select("affine")(batch["observations"], t, params=grad_params)
        pred = jnp.einsum("...ij,...j->...i", a, x_t) + bb
        err = jnp.mean((pred - vel) ** 2, axis=1)
        if weights is None:
            return jnp.mean(err)
        return jnp.mean(weights * err)

    def actor_loss(self, batch, grad_params, rng):
        if self.config["metric"] == "iso":
            return super().actor_loss(batch, grad_params, rng)

        batch_size, action_dim = batch["actions"].shape
        rng, distill_rng, flow_x_rng, flow_t_rng = jax.random.split(rng, 4)
        cov_rng = jax.random.fold_in(distill_rng, 1)
        aff_rng = jax.random.fold_in(distill_rng, 2)

        noises = jax.random.normal(distill_rng, (batch_size, action_dim))
        target_vabc_acts = self.compute_flow_actions(batch["observations"], noises=noises)
        actor_acts = self.network.select("actor")(batch["observations"], noises, params=grad_params)
        cov_n, shrink = self.metric_cov(batch["observations"], cov_rng)
        diff = actor_acts - target_vabc_acts
        maha = C.mahalanobis_sq(diff, cov_n) / action_dim
        distill_loss = jnp.mean(maha)

        actor_acts = jnp.clip(actor_acts, -1, 1)
        qs = self.network.select("critic")(batch["observations"], actions=actor_acts)
        q = getattr(jnp, self.config["q_agg"])(qs, axis=0)
        q_loss = -q.mean()
        lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
        if self.config["normalize_q_loss"]:
            q_loss = lam * q_loss

        x_0 = jax.random.normal(flow_x_rng, (batch_size, action_dim))
        x_1 = batch["actions"]
        t = jax.random.uniform(flow_t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0
        pred = self.network.select("vabc")(batch["observations"], x_t, t, params=grad_params)
        flow_error = jnp.mean((pred - vel) ** 2, axis=1)
        if self.config["eta_temperature"] == 0:
            guidance = None
            VaBC_loss = jnp.mean(flow_error)
            g_info = dict()
        else:
            guidance, g_info = self.compute_guidance(
                batch, jax.lax.stop_gradient(actor_acts), target_vabc_acts, lam
            )
            VaBC_loss = jnp.mean(guidance * flow_error)

        actor_loss = VaBC_loss + self.config["alpha"] * distill_loss + q_loss
        extra = dict()
        if self.config["metric"] == "affine":
            aff_loss = self.affine_fm_loss(batch, grad_params, aff_rng, guidance)
            actor_loss = actor_loss + aff_loss
            extra["affine_loss"] = aff_loss
        if self.config["log_metrics"]:
            info = dict(
                actor_loss=actor_loss,
                VaBC_loss=VaBC_loss,
                distill_loss=distill_loss,
                q_loss=q_loss,
                iso_sq=jnp.mean(diff ** 2),
                shrinkage=shrink.mean(),
                **extra,
                **g_info,
            )
        else:
            info = dict()
        return actor_loss, info

    @jax.jit
    def probe(self, batch, rng):
        obs = batch["observations"]
        b, d = batch["actions"].shape
        r1, r2, r3 = jax.random.split(rng, 3)
        noises = jax.random.normal(r1, (b, d))
        a_omega = self.compute_flow_actions(obs, noises)
        a_theta = jnp.clip(self.network.select("actor")(obs, noises), -1, 1)
        q_actor = self.critic_eval(obs, a_theta)
        q_data = self.critic_eval(obs, batch["actions"])
        q_vabc = self.critic_eval(obs, a_omega)
        lam = 1 / jnp.abs(q_actor).mean()
        g, _ = self.compute_guidance(batch, a_theta, a_omega, lam)
        ens_cov, shrink = self.ensemble_cov(obs, r2)
        ens_n = C.normalize(ens_cov, eps=self.config["metric_eps"])
        out = dict(
            q_actor=q_actor.mean(),
            q_data=q_data.mean(),
            q_vabc=q_vabc.mean(),
            overest=(q_actor - q_data).mean(),
            dist=jnp.linalg.norm(a_theta - a_omega, axis=-1).mean(),
            g_mean=g.mean(),
            g_q10=jnp.quantile(g, 0.1),
            g_q50=jnp.quantile(g, 0.5),
            g_q90=jnp.quantile(g, 0.9),
            g_above_50=jnp.mean(g > 0.5),
            ens_shrink=shrink.mean(),
        )
        for k, v in C.spectrum_stats(ens_n).items():
            out[f"ens_{k}"] = v
        if self.config["metric"] == "affine":
            aff_n = C.normalize(self.affine_cov(obs), eps=self.config["metric_eps"])
            for k, v in C.spectrum_stats(aff_n).items():
                out[f"aff_{k}"] = v
        return out

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        config = with_defaults(config)
        base = super(KalmanGFPAgent, cls).create(seed, ex_observations, ex_actions, dict(config))
        if config["metric"] != "affine":
            return base
        assert base.config["encoder"] is None
        action_dim = ex_actions.shape[-1]
        aff_def = AffineVelocity(
            hidden_dims=tuple(config["affine_hidden_dims"]),
            action_dim=action_dim,
            encode_time_dim=base.config["encode_time_dim"],
        )
        aff_rng = jax.random.fold_in(jax.random.PRNGKey(seed), 7)
        aff_params = aff_def.init(aff_rng, ex_observations, ex_actions[..., :1])["params"]
        modules = dict(base.network.model_def.modules)
        modules["affine"] = aff_def
        params = dict(base.network.params)
        params["modules_affine"] = aff_params
        network = TrainState.create(ModuleDict(modules), params, tx=base.network.tx)
        return base.replace(network=network)
