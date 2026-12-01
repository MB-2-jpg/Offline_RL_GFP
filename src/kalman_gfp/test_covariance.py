from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kalman_gfp import covariance as C


def fixed_affine(steps, d=3, seed=0):
    rs = np.random.RandomState(seed)
    a0 = rs.normal(size=(d, d)) * 0.8
    a1 = rs.normal(size=(d, d)) * 0.8
    b0 = rs.normal(size=d)
    b1 = rs.normal(size=d)
    ts = np.arange(steps) / steps
    a_seq = np.stack([a0 * np.cos(2 * t) + a1 * t ** 2 for t in ts])
    b_seq = np.stack([b0 + b1 * np.sin(3 * t) for t in ts])
    return jnp.asarray(a_seq), jnp.asarray(b_seq)


def euler_samples(a_seq, b_seq, n, seed=1):
    steps, d = a_seq.shape[0], a_seq.shape[-1]
    z = jax.random.normal(jax.random.PRNGKey(seed), (n, d), dtype=a_seq.dtype)
    x = z
    for i in range(steps):
        x = x + (x @ a_seq[i].T + b_seq[i]) / steps
    return x


def test_affine_discrete_moments_match_monte_carlo():
    a_seq, b_seq = fixed_affine(10)
    m, cov = C.affine_moments(a_seq, b_seq)
    x = np.asarray(euler_samples(a_seq, b_seq, 400_000))
    mc_m = x.mean(0)
    mc_cov = np.cov(x.T, bias=True)
    scale = np.sqrt(np.diag(np.asarray(cov)))
    np.testing.assert_allclose(mc_m, m, atol=0.01 * scale.max())
    np.testing.assert_allclose(mc_cov / np.outer(scale, scale),
                               np.asarray(cov) / np.outer(scale, scale), atol=0.01)


def test_affine_ode_moments_match_monte_carlo_fine_grid():
    a_seq, b_seq = fixed_affine(2000)
    m_ode, cov_ode = C.affine_moments_ode(a_seq, b_seq)
    m_dis, cov_dis = C.affine_moments(a_seq, b_seq)
    x = np.asarray(euler_samples(a_seq, b_seq, 200_000))
    mc_cov = np.cov(x.T, bias=True)
    scale = np.sqrt(np.diag(np.asarray(cov_ode)))
    norm = np.outer(scale, scale)
    np.testing.assert_allclose(mc_cov / norm, np.asarray(cov_ode) / norm, atol=0.015)
    np.testing.assert_allclose(np.asarray(cov_dis) / norm, np.asarray(cov_ode) / norm, atol=0.01)
    np.testing.assert_allclose(x.mean(0), m_ode, atol=0.02 * scale.max())


def test_affine_ode_can_lose_definiteness_on_coarse_grid():
    d = 2
    a_seq = jnp.zeros((10, d, d)).at[9].set(-12.0 * jnp.eye(d))
    b_seq = jnp.zeros((10, d))
    _, cov_ode = C.affine_moments_ode(a_seq, b_seq)
    _, cov_dis = C.affine_moments(a_seq, b_seq)
    assert np.linalg.eigvalsh(np.asarray(cov_dis)).min() >= 0
    assert np.linalg.eigvalsh(np.asarray(cov_ode)).min() < 0


def test_ledoit_wolf_matches_sklearn():
    sk = pytest.importorskip("sklearn.covariance")
    rs = np.random.RandomState(0)
    with jax.enable_x64(True):
        for k, d in [(16, 5), (16, 21), (200, 3)]:
            x = rs.normal(size=(k, d)) @ rs.normal(size=(d, d))
            ours, shrink = C.ledoit_wolf(jnp.asarray(x, jnp.float64))
            ref, ref_shrink = sk.ledoit_wolf(x)
            np.testing.assert_allclose(np.asarray(ours), ref, rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(float(shrink), ref_shrink, rtol=1e-8, atol=1e-12)


def test_ledoit_wolf_centered_matches_sklearn():
    sk = pytest.importorskip("sklearn.covariance")
    rs = np.random.RandomState(1)
    with jax.enable_x64(True):
        x = rs.normal(size=(16, 4)) @ rs.normal(size=(4, 4))
        ours, shrink = C.ledoit_wolf(jnp.asarray(x, jnp.float64), assume_centered=True)
        ref, ref_shrink = sk.ledoit_wolf(x, assume_centered=True)
        np.testing.assert_allclose(np.asarray(ours), ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(float(shrink), ref_shrink, rtol=1e-8, atol=1e-12)


def test_kernel_cov_matches_direct_weighted_sum():
    rs = np.random.RandomState(2)
    with jax.enable_x64(True):
        x = rs.normal(size=(16, 3))
        c = rs.normal(size=3) * 0.3
        cov, _, ess = C.kernel_cov(jnp.asarray(x), jnp.asarray(c), shrink=False)
        dist = np.linalg.norm(x[:, None] - x[None], axis=-1)
        h = np.median(dist[np.triu_indices(16, 1)])
        w = np.exp(-((x - c) ** 2).sum(1) / h ** 2)
        w = w / w.sum()
        ref = np.einsum("k,ki,kj->ij", w, x - c, x - c)
        np.testing.assert_allclose(np.asarray(cov), ref, rtol=1e-8)
        np.testing.assert_allclose(float(ess), 1 / (w ** 2).sum(), rtol=1e-8)


def test_normalize_and_mahalanobis():
    rs = np.random.RandomState(0)
    d = 4
    m = rs.normal(size=(d, d))
    cov = jnp.asarray(m @ m.T * 7.0)
    cov_n = C.normalize(cov, eps=0.0)
    np.testing.assert_allclose(float(jnp.trace(cov_n)), d, rtol=1e-5)
    delta = jnp.asarray(rs.normal(size=(5, d)))
    eye = C.normalize(jnp.eye(d) * 3.0, eps=0.0)
    np.testing.assert_allclose(C.mahalanobis_sq(delta, eye), (delta ** 2).sum(-1), rtol=1e-5)
    ref = np.einsum("bi,ij,bj->b", np.asarray(delta), np.linalg.inv(np.asarray(cov_n)), np.asarray(delta))
    np.testing.assert_allclose(C.mahalanobis_sq(delta, cov_n), ref, rtol=1e-4)


def test_iso_is_bit_identical_to_upstream():
    from gfp_eta.config import AGENT_DEFAULTS
    from gfp_eta.upstream import GFPAgent
    from kalman_gfp.agent import KalmanGFPAgent

    cfg = dict(AGENT_DEFAULTS)
    cfg.update(actor_hidden_dims=[32, 32], value_hidden_dims=[32, 32], eta_temperature=1e-3, target_agg="mean")
    rs = np.random.RandomState(0)
    n, od, ad = 64, 7, 3
    batch = dict(
        observations=jnp.asarray(rs.normal(size=(n, od)), jnp.float32),
        actions=jnp.asarray(rs.uniform(-1, 1, size=(n, ad)), jnp.float32),
        next_observations=jnp.asarray(rs.normal(size=(n, od)), jnp.float32),
        rewards=jnp.asarray(rs.normal(size=(n,)), jnp.float32),
        masks=jnp.ones((n,), jnp.float32),
    )
    up = GFPAgent.create(0, batch["observations"][:2], batch["actions"][:2], dict(cfg))
    ours = KalmanGFPAgent.create(0, batch["observations"][:2], batch["actions"][:2], dict(cfg, metric="iso"))
    for _ in range(5):
        up, _ = up.update(batch)
        ours, _ = ours.update(batch)
    for p, q in zip(jax.tree_util.tree_leaves(up.network.params), jax.tree_util.tree_leaves(ours.network.params)):
        assert np.array_equal(np.asarray(p), np.asarray(q))
