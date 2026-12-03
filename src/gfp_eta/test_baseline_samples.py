from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gfp_eta import config as C
from gfp_eta.agent import EtaGFPAgent
from gfp_eta.eta import EtaConfig
from gfp_eta.upstream import GFPAgent

B, OB, AC = 32, 5, 3
TINY = dict(
    C.AGENT_DEFAULTS,
    batch_size=B,
    actor_hidden_dims=[32, 32],
    value_hidden_dims=[32, 32],
    alpha=1.0,
    eta_temperature=1e-2,
)


def batches(n=4, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda *s: jnp.asarray(rng.standard_normal(s), jnp.float32)
    return [
        dict(
            observations=f(B, OB),
            next_observations=f(B, OB),
            actions=jnp.clip(f(B, AC), -0.999, 0.999),
            rewards=f(B),
            masks=jnp.asarray((rng.random(B) > 0.1).astype(np.float32)),
        )
        for _ in range(n)
    ]


def make(cfg):
    b = batches(1)[0]
    return EtaGFPAgent.create(0, b["observations"], b["actions"], cfg, EtaConfig(mode="constant", eta=1e-2))


def leaves_equal(a, b):
    return all(bool(jnp.all(x == y)) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def test_k1_is_bit_identical_to_upstream():
    bs = batches()
    up = GFPAgent.create(0, bs[0]["observations"], bs[0]["actions"], dict(TINY))
    k1 = make(dict(TINY, baseline_samples=1))
    for b in bs:
        up, _ = up.update(b)
        k1, _ = k1.update(b)
    assert leaves_equal(up.network.params, k1.network.params)


@pytest.mark.parametrize("agg", ["actor", "min", "mean"])
def test_mean_baseline_matches_manual(agg):
    agent = make(dict(TINY, guidance_agg=agg))
    b = batches(1, 3)[0]
    obs = b["observations"]
    keys = jax.random.split(jax.random.PRNGKey(1), 5)
    acts = jnp.stack([jnp.clip(agent.network.select("actor")(obs, jax.random.normal(k, (B, AC))), -1, 1) for k in keys])
    vabc = agent.sample_flow_actions(obs, jax.random.PRNGKey(2))
    lam, eta = 0.01, 1e-2
    g, info, _ = agent.compute_guidance(b, acts[0], vabc, lam, eta, acts)
    q_act = jnp.mean(jnp.stack([agent.critic_eval(obs, a) for a in acts]), axis=0)
    q_v = agent.critic_eval(obs, vabc)
    q_ref = dict(actor=q_act, min=jnp.minimum(q_act, q_v), mean=(q_act + q_v) / 2)[agg]
    q_data = agent.critic_eval(obs, b["actions"])
    want = jax.nn.sigmoid(lam / eta * (q_data - q_ref))
    np.testing.assert_allclose(g, want, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(info["guidance_std"], jnp.std(g), rtol=1e-5)
    g1, _, _ = agent.compute_guidance(b, acts[0], vabc, lam, eta)
    gk, _, _ = agent.compute_guidance(b, acts[0], vabc, lam, eta, jnp.stack([acts[0]] * 4))
    np.testing.assert_allclose(gk, g1, rtol=1e-6)


def test_k16_trains_and_logs_std():
    agent = make(dict(TINY, baseline_samples=16))
    for b in batches():
        agent, info = agent.update(b)
    assert np.isfinite(float(info["actor/guidance_std"]))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree_util.tree_leaves(agent.network.params))


def test_actor_gets_no_gradient_through_the_baseline():
    b = batches(1, 4)[0]
    agent = make(dict(TINY, baseline_samples=4))
    eta = jnp.asarray(1e-2)

    def vabc_part(p):
        loss, info, _ = agent.actor_loss(b, p, jax.random.PRNGKey(0), eta)
        return info["VaBC_loss"]

    g = jax.grad(vabc_part)(agent.network.params)
    assert all(float(jnp.max(jnp.abs(x))) == 0.0 for x in jax.tree_util.tree_leaves(g["modules_actor"]))


def test_config_and_run_name():
    task = "cube-double-noisy-singletask-task2-v0"
    eta = EtaConfig(mode="constant", eta=1e-4)
    assert C.build_agent_config(C.RunConfig(dataset_id=task, preset="paper"))[0]["baseline_samples"] == 1
    assert C.build_agent_config(C.RunConfig(dataset_id=task, preset="paper", baseline_samples=4))[0]["baseline_samples"] == 4
    with pytest.raises(ValueError):
        C.build_agent_config(C.RunConfig(dataset_id=task, preset="paper", baseline_samples=0))
    base = C.run_name(C.RunConfig(dataset_id=task, preset="paper"), eta)
    assert base == "__".join([task, "paper", eta.describe(), "seed0"])
    assert "__K16__" in C.run_name(C.RunConfig(dataset_id=task, preset="paper", baseline_samples=16), eta)
