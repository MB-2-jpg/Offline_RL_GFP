from __future__ import annotations

import copy

import jax
import jax.numpy as jnp

from gfp_eta.upstream import GFPAgent, ensure_distrax, ensure_on_path

ensure_on_path()
ensure_distrax()

from utils.flax_utils import ModuleDict, TrainState
from utils.networks import Value

DEFAULTS = dict(
    value_target="upstream",
    n_critics=2,
    kalman_clip=(0.05, 0.95),
    kalman_eps_rel=1e-6,
    pess_beta=0.0,
)

VARIANTS = dict(
    B0=dict(target_agg="actor", target_use_next=False, value_target="upstream", n_critics=2),
    B1=dict(target_agg="mean", target_use_next=True, value_target="upstream", n_critics=2),
    B1orig=dict(target_agg="mean", target_use_next=False, value_target="upstream", n_critics=2),
    B2=dict(value_target="kalman", n_critics=2),
    B3=dict(target_agg="mean", target_use_next=True, value_target="upstream", n_critics=5),
    B4=dict(value_target="kalman", n_critics=5),
    B4noclip=dict(value_target="kalman", n_critics=5, kalman_clip=None),
    B5b05=dict(value_target="kalman", n_critics=5, pess_beta=0.5),
    B5b1=dict(value_target="kalman", n_critics=5, pess_beta=1.0),
)


def with_defaults(config):
    out = dict(DEFAULTS)
    out.update(dict(config))
    assert out["value_target"] in ("upstream", "kalman"), out["value_target"]
    return out


def kalman_fuse(m_th, m_om, v_th, v_om, clip=None):
    w_raw = v_om / (v_th + v_om)
    w = w_raw if clip is None else jnp.clip(w_raw, clip[0], clip[1])
    m = w * m_th + (1.0 - w) * m_om
    v = v_th * v_om / (v_th + v_om)
    return m, v, w, w_raw


def weight_stats(prefix, w):
    return {
        f"{prefix}_mean": w.mean(),
        f"{prefix}_q10": jnp.quantile(w, 0.1),
        f"{prefix}_q50": jnp.quantile(w, 0.5),
        f"{prefix}_q90": jnp.quantile(w, 0.9),
    }


class KalmanValueGFPAgent(GFPAgent):

    def target_moments(self, next_obs, rng):
        actor_acts = self.sample_actions(next_obs, rng)
        vabc_acts = self.sample_flow_actions(next_obs, rng)
        q_th = self.network.select("target_critic")(next_obs, actor_acts)
        q_om = self.network.select("target_critic")(next_obs, vabc_acts)
        agg = getattr(jnp, self.config["q_agg"])
        m_th = agg(q_th, axis=0)
        m_om = agg(q_om, axis=0)
        eps = self.config["kalman_eps_rel"] * 0.5 * (jnp.abs(m_th).mean() + jnp.abs(m_om).mean())
        v_th = q_th.var(axis=0) + eps
        v_om = q_om.var(axis=0) + eps
        return m_th, m_om, v_th, v_om

    def critic_loss(self, batch, grad_params, rng):
        if self.config["value_target"] == "upstream":
            return super().critic_loss(batch, grad_params, rng)
        rng, sample_rng = jax.random.split(rng)
        next_obs = batch["next_observations"]
        m_th, m_om, v_th, v_om = self.target_moments(next_obs, sample_rng)
        clip = self.config["kalman_clip"]
        m, v, w, w_raw = kalman_fuse(m_th, m_om, v_th, v_om, clip)
        next_q = jax.lax.stop_gradient(m - self.config["pess_beta"] * jnp.sqrt(v))
        target_q = batch["rewards"] + self.config["discount"] * batch["masks"] * next_q

        q = self.network.select("critic")(batch["observations"], actions=batch["actions"], params=grad_params)
        critic_loss = jnp.square(q - target_q).mean()

        if self.config["log_metrics"]:
            m_raw, _, _, _ = kalman_fuse(m_th, m_om, v_th, v_om, None)
            info = {
                "critic_loss": critic_loss,
                "q_mean": q.mean(),
                "tgt_q_mean": next_q.mean(),
                "q_max": q.max(),
                "q_min": q.min(),
                "v_theta": v_th.mean(),
                "v_omega": v_om.mean(),
                "m_theta": m_th.mean(),
                "m_omega": m_om.mean(),
                "noclip_target_shift": jnp.abs(m_raw - m).mean(),
                **weight_stats("w", w),
                **weight_stats("w_raw", w_raw),
            }
            if clip is not None:
                info["frac_at_lo"] = jnp.mean(w_raw <= clip[0])
                info["frac_at_hi"] = jnp.mean(w_raw >= clip[1])
        else:
            info = dict()
        return critic_loss, info

    @jax.jit
    def value_probe(self, batch, rng):
        m_th, m_om, v_th, v_om = self.target_moments(batch["next_observations"], rng)
        clip = self.config["kalman_clip"] or (0.05, 0.95)
        _, _, w, w_raw = kalman_fuse(m_th, m_om, v_th, v_om, clip)
        return dict(
            v_theta=v_th.mean(),
            v_omega=v_om.mean(),
            v_theta_med=jnp.median(v_th),
            v_omega_med=jnp.median(v_om),
            m_theta=m_th.mean(),
            m_omega=m_om.mean(),
            frac_at_lo=jnp.mean(w_raw <= clip[0]),
            frac_at_hi=jnp.mean(w_raw >= clip[1]),
            **weight_stats("w", w),
            **weight_stats("w_raw", w_raw),
        )

    @jax.jit
    def q_values(self, observations, actions):
        q = self.network.select("critic")(observations, actions)
        return getattr(jnp, self.config["q_agg"])(q, axis=0)

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        config = with_defaults(config)
        base = super(KalmanValueGFPAgent, cls).create(seed, ex_observations, ex_actions, dict(config))
        n = int(config["n_critics"])
        if n == 2:
            return base
        assert base.config["encoder"] is None
        critic_def = Value(
            hidden_dims=base.config["value_hidden_dims"],
            layer_norm=base.config["layer_norm"],
            num_ensembles=n,
        )
        crit_rng = jax.random.fold_in(jax.random.PRNGKey(seed), 11)
        crit_params = critic_def.init(crit_rng, ex_observations, ex_actions)["params"]
        modules = dict(base.network.model_def.modules)
        modules["critic"] = critic_def
        modules["target_critic"] = copy.deepcopy(critic_def)
        params = dict(base.network.params)
        params["modules_critic"] = crit_params
        params["modules_target_critic"] = crit_params
        network = TrainState.create(ModuleDict(modules), params, tx=base.network.tx)
        return base.replace(network=network)
