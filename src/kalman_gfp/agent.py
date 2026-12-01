from __future__ import annotations

import jax
import jax.numpy as jnp

from gfp_eta.upstream import GFPAgent, ensure_distrax, ensure_on_path

ensure_on_path()
ensure_distrax()

from . import covariance as C

METRICS = ("iso", "ens", "ens_diag", "ens_local", "ens_kernel")

DEFAULTS = dict(
    metric="iso",
    metric_k=16,
    metric_eps=1e-3,
    metric_shrink=True,
    metric_r=0.25,
)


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

    def _samples(self, observations, noises_k):
        b, k = noises_k.shape[:2]
        obs_rep = jnp.broadcast_to(observations[:, None, :], (b, k, observations.shape[-1]))
        return self.flow_actions_unclipped(obs_rep, noises_k)

    def _shrunk(self, acts):
        if self.config["metric_shrink"]:
            return C.ledoit_wolf(acts)
        cov, _ = C.empirical_cov(acts)
        return cov, jnp.zeros(cov.shape[:-2])

    def metric_cov(self, observations, noises, rng):
        metric = self.config["metric"]
        k = self.config["metric_k"]
        b, d = noises.shape
        eps_k = jax.random.normal(rng, (b, k, d))
        if metric == "ens_local":
            acts = self._samples(observations, noises[:, None, :] + self.config["metric_r"] * eps_k)
            cov, shrink = self._shrunk(acts)
        elif metric == "ens_kernel":
            acts = self._samples(observations, eps_k)
            center = self.flow_actions_unclipped(observations, noises)
            cov, shrink, _ = C.kernel_cov(acts, center, shrink=self.config["metric_shrink"])
        else:
            acts = self._samples(observations, eps_k)
            cov, shrink = self._shrunk(acts)
            if metric == "ens_diag":
                cov = C.diagonal(cov)
        cov = jax.lax.stop_gradient(cov)
        return C.normalize(cov, eps=self.config["metric_eps"]), shrink

    def actor_loss(self, batch, grad_params, rng):
        if self.config["metric"] == "iso":
            return super().actor_loss(batch, grad_params, rng)

        batch_size, action_dim = batch["actions"].shape
        rng, distill_rng, flow_x_rng, flow_t_rng = jax.random.split(rng, 4)
        cov_rng = jax.random.fold_in(distill_rng, 1)

        noises = jax.random.normal(distill_rng, (batch_size, action_dim))
        target_vabc_acts = self.compute_flow_actions(batch["observations"], noises=noises)
        actor_acts = self.network.select("actor")(batch["observations"], noises, params=grad_params)
        cov_n, shrink = self.metric_cov(batch["observations"], noises, cov_rng)
        diff = actor_acts - target_vabc_acts
        distill_loss = jnp.mean(C.mahalanobis_sq(diff, cov_n) / action_dim)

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
            VaBC_loss = jnp.mean(flow_error)
            g_info = dict()
        else:
            guidance, g_info = self.compute_guidance(
                batch, jax.lax.stop_gradient(actor_acts), target_vabc_acts, lam
            )
            VaBC_loss = jnp.mean(guidance * flow_error)

        actor_loss = VaBC_loss + self.config["alpha"] * distill_loss + q_loss
        if self.config["log_metrics"]:
            info = dict(
                actor_loss=actor_loss,
                VaBC_loss=VaBC_loss,
                distill_loss=distill_loss,
                q_loss=q_loss,
                iso_sq=jnp.mean(diff ** 2),
                shrinkage=shrink.mean(),
                **g_info,
            )
        else:
            info = dict()
        return actor_loss, info

    @jax.jit
    def probe(self, batch, rng):
        obs = batch["observations"]
        b, d = batch["actions"].shape
        r1, r2 = jax.random.split(rng)
        noises = jax.random.normal(r1, (b, d))
        a_omega = self.compute_flow_actions(obs, noises)
        a_theta = jnp.clip(self.network.select("actor")(obs, noises), -1, 1)
        q_actor = self.critic_eval(obs, a_theta)
        q_data = self.critic_eval(obs, batch["actions"])
        q_vabc = self.critic_eval(obs, a_omega)
        lam = 1 / jnp.abs(q_actor).mean()
        g, _ = self.compute_guidance(batch, a_theta, a_omega, lam)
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
        )
        if self.config["metric"] != "iso":
            cov_n, shrink = self.metric_cov(obs, noises, r2)
            out["shrink"] = shrink.mean()
            for k, v in C.spectrum_stats(cov_n).items():
                out[f"sig_{k}"] = v
        return out

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        return super(KalmanGFPAgent, cls).create(seed, ex_observations, ex_actions, with_defaults(config))
