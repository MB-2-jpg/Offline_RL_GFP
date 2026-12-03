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

B, OB, AC = 64, 7, 4
TINY = dict(
    C.AGENT_DEFAULTS,
    batch_size=B,
    actor_hidden_dims=[32, 32],
    value_hidden_dims=[32, 32],
    alpha=1.0,
    eta_temperature=1e-3,
    target_agg="mean",
)


def make_batch(seed=0):
    rng = np.random.default_rng(seed)
    f = lambda *s: jnp.asarray(rng.standard_normal(s), jnp.float32)
    return dict(
        observations=f(B, OB),
        next_observations=3.0 * f(B, OB) + 2.0,
        actions=jnp.clip(f(B, AC), -0.999, 0.999),
        rewards=f(B),
        masks=jnp.asarray((rng.random(B) > 0.3).astype(np.float32)),
    )


def make_agent(cls, vabc_target_obs, target_agg="mean"):
    batch = make_batch()
    cfg = dict(TINY, target_agg=target_agg, target_use_next=C.VABC_TARGET_OBS[vabc_target_obs])
    if cls is GFPAgent:
        agent = GFPAgent.create(0, batch["observations"], batch["actions"], cfg)
    else:
        agent = EtaGFPAgent.create(
            0, batch["observations"], batch["actions"], cfg, EtaConfig(mode="constant", eta=1e-3)
        )
    for s in range(3):
        agent, _ = agent.update(make_batch(100 + s))
    return agent


def manual_euler(agent, obs, noise):
    m = agent.config["flow_steps"]
    acts = noise
    for i in range(m):
        t = jnp.full((obs.shape[0], 1), i / m)
        acts = acts + agent.network.select("vabc")(obs, acts, t, is_encoded=True) / m
    return jnp.clip(acts, -1, 1)


def manual_critic_loss(agent, batch, rng, flow_obs_key, target_agg="mean"):
    _, sample_rng = jax.random.split(rng)
    next_obs = batch["next_observations"]
    noise = jax.random.normal(sample_rng, (B, AC))
    a_actor = jnp.clip(agent.network.select("actor")(next_obs, noise), -1, 1)
    a_flow = manual_euler(agent, batch[flow_obs_key], noise)
    assert a_actor.shape == (B, AC) and a_flow.shape == (B, AC)
    qbar = lambda a: jnp.mean(agent.network.select("target_critic")(next_obs, a), axis=0)
    if target_agg == "actor":
        next_q = qbar(a_actor)
    else:
        next_q = 0.5 * (qbar(a_actor) + qbar(a_flow))
    target = batch["rewards"] + agent.config["discount"] * batch["masks"] * next_q
    q = agent.network.select("critic")(batch["observations"], actions=batch["actions"])
    return jnp.mean((q - target) ** 2)


@pytest.mark.parametrize("cls", [GFPAgent, EtaGFPAgent])
@pytest.mark.parametrize("variant,flow_obs_key", [("next", "next_observations"), ("current", "observations")])
def test_flow_target_uses_the_selected_observation(cls, variant, flow_obs_key):
    agent = make_agent(cls, variant)
    batch = make_batch(7)
    rng = jax.random.PRNGKey(3)
    loss, _ = agent.critic_loss(batch, agent.network.params, rng)
    want = manual_critic_loss(agent, batch, rng, flow_obs_key)
    other = manual_critic_loss(
        agent, batch, rng, "observations" if flow_obs_key == "next_observations" else "next_observations"
    )
    np.testing.assert_allclose(loss, want, rtol=1e-5)
    assert abs(float(want) - float(other)) > 1e-4 * abs(float(want))


@pytest.mark.parametrize("variant", ["next", "current"])
def test_flow_and_actor_get_no_gradient_from_the_critic_loss(variant):
    agent = make_agent(GFPAgent, variant)
    batch = make_batch(8)
    grads = jax.grad(lambda p: agent.critic_loss(batch, p, jax.random.PRNGKey(0))[0])(agent.network.params)
    for module in ("modules_vabc", "modules_actor", "modules_target_critic"):
        leaves = jax.tree_util.tree_leaves(grads[module])
        assert all(float(jnp.max(jnp.abs(g))) == 0.0 for g in leaves), module
    assert any(float(jnp.max(jnp.abs(g))) > 0 for g in jax.tree_util.tree_leaves(grads["modules_critic"]))


def test_standard_target_ignores_the_flag():
    batch = make_batch(9)
    rng = jax.random.PRNGKey(5)
    losses = []
    for variant in ("current", "next"):
        agent = make_agent(GFPAgent, variant, target_agg="actor")
        losses.append(float(agent.critic_loss(batch, agent.network.params, rng)[0]))
        np.testing.assert_allclose(
            losses[-1], manual_critic_loss(agent, batch, rng, "observations", "actor"), rtol=1e-5
        )
    assert losses[0] == losses[1]


def test_run_config_maps_to_the_authors_flag():
    task = "cube-double-play-singletask-task2-v0"
    eta = EtaConfig(mode="constant", eta=1e-2)
    base = C.RunConfig(dataset_id=task, preset="paper")
    agent, _ = C.build_agent_config(base)
    assert agent["target_agg"] == "mean" and agent["target_use_next"] is False
    agent, _ = C.build_agent_config(C.RunConfig(dataset_id=task, preset="paper", vabc_target_obs="next"))
    assert agent["target_use_next"] is True
    agent, _ = C.build_agent_config(C.RunConfig(dataset_id=task, preset="paper", target_agg="actor"))
    assert agent["target_agg"] == "actor"
    with pytest.raises(ValueError):
        C.build_agent_config(C.RunConfig(dataset_id=task, preset="paper", vabc_target_obs="s_prime"))
    names = {
        C.run_name(C.RunConfig(dataset_id=task, preset="paper", **kw), eta)
        for kw in ({}, dict(vabc_target_obs="next"), dict(target_agg="actor"))
    }
    assert len(names) == 3
    assert C.run_name(base, eta) == "__".join([task, "paper", eta.describe(), "seed0"])
