from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kalman_value.agent import VARIANTS, KalmanValueGFPAgent, kalman_fuse


def make_batch(n=64, od=7, ad=3, seed=0):
    rs = np.random.RandomState(seed)
    return dict(
        observations=jnp.asarray(rs.normal(size=(n, od)), jnp.float32),
        actions=jnp.asarray(rs.uniform(-1, 1, size=(n, ad)), jnp.float32),
        next_observations=jnp.asarray(rs.normal(size=(n, od)), jnp.float32),
        rewards=jnp.asarray(rs.normal(size=(n,)), jnp.float32),
        masks=jnp.asarray(rs.uniform(size=(n,)) > 0.1, jnp.float32),
    )


def base_cfg(**kw):
    from gfp_eta.config import AGENT_DEFAULTS

    cfg = dict(AGENT_DEFAULTS)
    cfg.update(actor_hidden_dims=[32, 32], value_hidden_dims=[32, 32], eta_temperature=1e-3)
    cfg.update(kw)
    return cfg


def test_equal_variances_give_the_fifty_fifty_target():
    rs = np.random.RandomState(0)
    m_th = jnp.asarray(rs.normal(size=100))
    m_om = jnp.asarray(rs.normal(size=100))
    v = jnp.asarray(rs.uniform(0.1, 2.0, size=100))
    for clip in (None, (0.05, 0.95)):
        m, _, w, _ = kalman_fuse(m_th, m_om, v, v, clip)
        np.testing.assert_allclose(w, 0.5, rtol=0, atol=1e-7)
        np.testing.assert_allclose(m, 0.5 * (m_th + m_om), rtol=1e-6)


@pytest.mark.parametrize("which", ["theta", "omega"])
def test_vanishing_variance_selects_that_estimate(which):
    m_th = jnp.asarray([3.0, -1.0, 10.0])
    m_om = jnp.asarray([-2.0, 4.0, 0.5])
    big = jnp.ones(3)
    errs = []
    for small in (1e-1, 1e-3, 1e-5, 1e-7):
        v_th = small * big if which == "theta" else big
        v_om = big if which == "theta" else small * big
        m, v, _, _ = kalman_fuse(m_th, m_om, v_th, v_om, None)
        target = m_th if which == "theta" else m_om
        errs.append(float(jnp.abs(m - target).max()))
        assert float(v.max()) <= small * 1.0001
    assert errs == sorted(errs, reverse=True)
    assert errs[-1] < 1e-5
    m, _, w, _ = kalman_fuse(m_th, m_om, 1e-7 * big if which == "theta" else big,
                             big if which == "theta" else 1e-7 * big, (0.05, 0.95))
    np.testing.assert_allclose(w, 0.95 if which == "theta" else 0.05, rtol=1e-6)


@pytest.mark.parametrize("variant", ["B0", "B1", "B1orig"])
def test_upstream_variants_are_bit_identical(variant):
    from gfp_eta.upstream import GFPAgent

    batch = make_batch()
    flags = {k: v for k, v in VARIANTS[variant].items() if k in ("target_agg", "target_use_next")}
    cfg = base_cfg(**flags)
    up = GFPAgent.create(0, batch["observations"][:2], batch["actions"][:2], dict(cfg))
    ours = KalmanValueGFPAgent.create(0, batch["observations"][:2], batch["actions"][:2],
                                      dict(cfg, **VARIANTS[variant]))
    for _ in range(5):
        up, _ = up.update(batch)
        ours, _ = ours.update(batch)
    for p, q in zip(jax.tree_util.tree_leaves(up.network.params), jax.tree_util.tree_leaves(ours.network.params)):
        assert np.array_equal(np.asarray(p), np.asarray(q))


def test_kalman_with_weights_pinned_at_half_matches_b1():
    batch = make_batch(seed=3)
    cfg = base_cfg()
    b1 = KalmanValueGFPAgent.create(0, batch["observations"][:2], batch["actions"][:2], dict(cfg, **VARIANTS["B1"]))
    kal = KalmanValueGFPAgent.create(0, batch["observations"][:2], batch["actions"][:2],
                                     dict(cfg, **dict(VARIANTS["B2"], kalman_clip=(0.5, 0.5))))
    rng = jax.random.PRNGKey(4)
    l1, _ = b1.critic_loss(batch, b1.network.params, rng)
    l2, _ = kal.critic_loss(batch, kal.network.params, rng)
    np.testing.assert_allclose(float(l1), float(l2), rtol=1e-5)


def test_five_critics_shapes_and_update():
    batch = make_batch(seed=5)
    agent = KalmanValueGFPAgent.create(0, batch["observations"][:2], batch["actions"][:2],
                                       dict(base_cfg(), **VARIANTS["B4"]))
    q = agent.network.select("critic")(batch["observations"], batch["actions"])
    assert q.shape == (5, batch["observations"].shape[0])
    agent, info = agent.update(batch)
    for k in ("critic/w_mean", "critic/v_theta", "critic/frac_at_lo"):
        assert np.isfinite(float(info[k]))
    probe = agent.value_probe(batch, jax.random.PRNGKey(0))
    assert 0.05 <= float(probe["w_mean"]) <= 0.95
