r"""Is flow matching biased toward the convex hull of the action support?

A controlled check of the premise of `latent_gfp`, on a CPU in a minute or two.
One state, 2-D actions drawn from a support that is *not* convex:

  * ``ring``      -- a thin annulus (connected, with a hole);
  * ``clusters``  -- four separated blobs at the corners of a square.

Two generative models, both trained by the authors' recipe for VaBC
(unweighted here: g = 1, i.e. plain behaviour cloning, which is what GFP's flow
reduces to at high temperature), with their `ActorVectorField` and their
10-step Euler integration and final clip to [-1, 1]:

  * ``raw``     -- flow matching directly on the actions;
  * ``latent``  -- a `vae.ActionVAE` first, then the same flow matching on the
                   latent box [-1, 1]^L, decoded back to actions.

Measured: the fraction of generated actions farther than `tol` from every
dataset action (mass off the support), and the fraction landing in the hole /
between the clusters -- the convex-hull leakage the hypothesis predicts.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from gfp_eta.upstream import ActorVectorField

from .vae import VAEConfig, train_vae


def sample_support(kind, n, rng):
    if kind == "ring":
        th = rng.uniform(0, 2 * np.pi, n)
        r = 0.7 + 0.03 * rng.standard_normal(n)
        return np.stack([r * np.cos(th), r * np.sin(th)], -1).astype(np.float32)
    if kind == "clusters":
        c = np.array([[-0.6, -0.6], [-0.6, 0.6], [0.6, -0.6], [0.6, 0.6]])
        return (c[rng.integers(0, 4, n)] + 0.05 * rng.standard_normal((n, 2))).astype(np.float32)
    raise ValueError(kind)


def in_hull_gap(kind, a):
    """Mass in the region the convex hull adds: the ring's hole, the gaps."""
    if kind == "ring":
        return np.linalg.norm(a, axis=-1) < 0.55
    return np.min(np.abs(a), axis=-1) < 0.35          # the cross between blobs


def train_flow(data, steps=3000, hidden=(256, 256, 256), batch=256, seed=0, flow_steps=10):
    """Unweighted VaBC: the authors' flow-matching loss and Euler sampler."""
    d = data.shape[-1]
    net = ActorVectorField(hidden_dims=hidden, action_dim=d)
    rng = jax.random.PRNGKey(seed)
    obs0 = jnp.zeros((1, 1))
    params = net.init(rng, obs0, jnp.zeros((1, d)), jnp.zeros((1, 1)))
    tx = optax.adam(3e-4)
    opt = tx.init(params)
    data = jnp.asarray(data)

    @jax.jit
    def step(params, opt, rng):
        rng, i_rng, x_rng, t_rng = jax.random.split(rng, 4)
        x1 = data[jax.random.randint(i_rng, (batch,), 0, len(data))]
        x0 = jax.random.normal(x_rng, x1.shape)
        t = jax.random.uniform(t_rng, (batch, 1))
        xt = (1 - t) * x0 + t * x1

        def loss(p):
            v = net.apply(p, jnp.zeros((batch, 1)), xt, t)
            return jnp.mean((v - (x1 - x0)) ** 2)

        l, g = jax.value_and_grad(loss)(params)
        upd, opt = tx.update(g, opt, params)
        return optax.apply_updates(params, upd), opt, rng, l

    for _ in range(steps):
        params, opt, rng, _ = step(params, opt, rng)

    @partial(jax.jit, static_argnums=(1,))
    def sample(rng, n):
        x = jax.random.normal(rng, (n, d))
        for i in range(flow_steps):
            t = jnp.full((n, 1), i / flow_steps)
            x = x + net.apply(params, jnp.zeros((n, 1)), x, t) / flow_steps
        return jnp.clip(x, -1, 1)

    return sample


def nearest_dist(samples, data, chunk=2048):
    data = jnp.asarray(data)
    out = []
    for i in range(0, len(samples), chunk):
        s = jnp.asarray(samples[i:i + chunk])
        out.append(np.asarray(jnp.min(jnp.sum((s[:, None] - data[None]) ** 2, -1), -1)))
    return np.sqrt(np.concatenate(out))


def run(kind, n_data=20000, n_samples=4000, steps=3000, tol=0.08, seed=0,
        vae_cfg=VAEConfig(hidden_dims=(256, 256), steps=6000, n_steps_fused=50)):
    """Both models on one support; returns samples and the off-support metrics."""
    rng = np.random.default_rng(seed)
    data = sample_support(kind, n_data, rng)

    raw = np.asarray(train_flow(data, steps=steps, seed=seed)(jax.random.PRNGKey(1), n_samples))

    dev = dict(observations=jnp.zeros((n_data, 1)), actions=jnp.asarray(data))
    space = train_vae(dev, n_data, vae_cfg, vae_cfg.resolved_steps(steps), seed=seed,
                      progress=False)
    u = space.to_latent(dev["observations"], dev["actions"])
    z = np.asarray(train_flow(u, steps=steps, seed=seed)(jax.random.PRNGKey(1), n_samples))
    lat = np.asarray(space.decode(jnp.zeros((n_samples, 1)), jnp.asarray(z)))

    ref = data[:5000]
    out = dict(kind=kind, data=data, raw=raw, latent=lat, latent_codes=u, vae=space.stats)
    for name, s in (("raw", raw), ("latent", lat)):
        dist = nearest_dist(s, ref)
        out[f"{name}_off_support"] = float(np.mean(dist > tol))
        out[f"{name}_in_hull_gap"] = float(np.mean(in_hull_gap(kind, s)))
        out[f"{name}_mean_dist"] = float(dist.mean())
    out["data_in_hull_gap"] = float(np.mean(in_hull_gap(kind, data)))
    return out


def plot(results, path=None):
    import matplotlib.pyplot as plt

    from gfp_eta import plotting as P

    fig, axes = plt.subplots(len(results), 3, figsize=(10.5, 3.5 * len(results)),
                             squeeze=False)
    for i, r in enumerate(results):
        for j, (key, title) in enumerate((("data", "dataset actions"),
                                          ("raw", "flow matching on actions"),
                                          ("latent", "flow matching in the latent box"))):
            ax = axes[i][j]
            pts = r[key][:4000]
            color = P.INK_MUTED if key == "data" else (
                P.ROLE["vabc"] if key == "raw" else P.CATEGORICAL[2])
            ax.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.35, color=color, lw=0)
            ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal")
            sub = "" if key == "data" else (
                f"\noff-support {r[f'{key}_off_support']:.1%}, "
                f"in hull gap {r[f'{key}_in_hull_gap']:.1%}")
            P.finish(ax, title=f"{r['kind']}: {title}{sub}", legend=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig
