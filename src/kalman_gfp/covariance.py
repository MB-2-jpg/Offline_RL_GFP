from __future__ import annotations

import jax
import jax.numpy as jnp


def empirical_cov(x):
    k = x.shape[-2]
    xc = x - x.mean(axis=-2, keepdims=True)
    return jnp.einsum("...ki,...kj->...ij", xc, xc) / k, xc


def ledoit_wolf(x, assume_centered=False):
    k, d = x.shape[-2], x.shape[-1]
    if assume_centered:
        xc = x
        s = jnp.einsum("...ki,...kj->...ij", xc, xc) / k
    else:
        s, xc = empirical_cov(x)
    var = jnp.einsum("...ii->...i", s)
    mu = var.sum(-1) / d
    x2 = xc ** 2
    beta_raw = jnp.einsum("...ki,...kj->...ij", x2, x2).sum((-2, -1))
    delta_raw = (s ** 2).sum((-2, -1))
    beta = (beta_raw / k - delta_raw) / (d * k)
    delta = (delta_raw - 2.0 * mu * var.sum(-1) + d * mu ** 2) / d
    beta = jnp.minimum(beta, delta)
    shrink = jnp.where(delta > 0, beta / jnp.where(delta > 0, delta, 1.0), 0.0)
    shrink = jnp.clip(shrink, 0.0, 1.0)
    eye = jnp.eye(d, dtype=x.dtype)
    out = (1.0 - shrink)[..., None, None] * s + (shrink * mu)[..., None, None] * eye
    return out, shrink


def median_pairwise_distance(x):
    k = x.shape[-2]
    diff = x[..., :, None, :] - x[..., None, :, :]
    dist = jnp.sqrt((diff ** 2).sum(-1) + 1e-12)
    iu = jnp.triu_indices(k, 1)
    return jnp.median(dist[..., iu[0], iu[1]], axis=-1)


def kernel_cov(x, center, shrink=True):
    k = x.shape[-2]
    h = median_pairwise_distance(x)
    dev = x - center[..., None, :]
    logw = -(dev ** 2).sum(-1) / (h[..., None] ** 2 + 1e-12)
    w = jax.nn.softmax(logw, axis=-1)
    xw = jnp.sqrt(k * w)[..., None] * dev
    if shrink:
        cov, s = ledoit_wolf(xw, assume_centered=True)
    else:
        cov = jnp.einsum("...ki,...kj->...ij", xw, xw) / k
        s = jnp.zeros(cov.shape[:-2])
    ess = 1.0 / (w ** 2).sum(-1)
    return cov, s, ess


def diagonal(cov):
    d = cov.shape[-1]
    return cov * jnp.eye(d, dtype=cov.dtype)


def normalize(cov, eps=1e-3, tiny=1e-12):
    d = cov.shape[-1]
    scale = jnp.trace(cov, axis1=-2, axis2=-1) / d
    cov_n = cov / (scale[..., None, None] + tiny)
    return cov_n + eps * jnp.eye(d, dtype=cov.dtype)


def mahalanobis_sq(delta, cov):
    chol = jnp.linalg.cholesky(cov)
    y = jax.scipy.linalg.solve_triangular(chol, delta[..., None], lower=True)[..., 0]
    return (y ** 2).sum(-1)


def affine_moments(a_seq, b_seq):
    steps = a_seq.shape[-3]
    d = a_seq.shape[-1]
    h = 1.0 / steps
    batch = a_seq.shape[:-3]
    eye = jnp.eye(d, dtype=a_seq.dtype)
    m = jnp.zeros((*batch, d), dtype=a_seq.dtype)
    cov = jnp.broadcast_to(eye, (*batch, d, d))
    for i in range(steps):
        trans = eye + h * a_seq[..., i, :, :]
        m = jnp.einsum("...ij,...j->...i", trans, m) + h * b_seq[..., i, :]
        cov = trans @ cov @ jnp.swapaxes(trans, -1, -2)
    return m, cov


def affine_moments_ode(a_seq, b_seq):
    steps = a_seq.shape[-3]
    d = a_seq.shape[-1]
    h = 1.0 / steps
    batch = a_seq.shape[:-3]
    eye = jnp.eye(d, dtype=a_seq.dtype)
    m = jnp.zeros((*batch, d), dtype=a_seq.dtype)
    cov = jnp.broadcast_to(eye, (*batch, d, d))
    for i in range(steps):
        a = a_seq[..., i, :, :]
        m = m + h * (jnp.einsum("...ij,...j->...i", a, m) + b_seq[..., i, :])
        cov = cov + h * (a @ cov + cov @ jnp.swapaxes(a, -1, -2))
    return m, cov


def spectrum_stats(cov):
    ev = jnp.linalg.eigvalsh(cov)
    ev_min = ev[..., 0]
    ev_max = ev[..., -1]
    cond = ev_max / jnp.maximum(ev_min, 1e-12)
    return dict(
        eig_min=ev_min.mean(),
        eig_max=ev_max.mean(),
        eig_min_min=ev_min.min(),
        eig_max_max=ev_max.max(),
        cond_mean=cond.mean(),
        cond_median=jnp.median(cond),
        cond_max=cond.max(),
    )
