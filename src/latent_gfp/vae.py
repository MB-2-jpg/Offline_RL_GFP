r"""A conditional action VAE whose latent actions live in a convex box.

Why. GFP's VaBC policy is a flow-matching model on raw actions: noise
x0 ~ N(0, I) is carried along the straight line x_t = (1-t) x0 + t a to a
dataset action a. The learned velocity at a point is the *average* over all
the lines through it, so where the action distribution a|s has a non-convex
support (two separated modes, a ring, an L), mass integrates into the space
*between* modes: the model is biased toward the convex hull of the support.
Those in-between actions are exactly the out-of-distribution ones offline RL
must avoid.

What. Learn an encoder q(z|s,a) and a decoder a = D(s, z) such that the latent
actions of the dataset fill a convex set -- the box [-c, c]^L -- and every
point of that box decodes to an in-support action. The KL term pulls the
aggregate posterior onto the N(0, I) prior, i.e. it spreads the data over the
whole box rather than leaving holes, so the box can be treated as the support.
This is the latent action space of PLAS (Zhou, Bajracharya & Held, CoRL 2020),
with GFP's flow policy inside it instead of a deterministic actor.

The RL agent then sees the *latent* action u = mu(s, a) / c in [-1, 1]^L,
which is also the box GFP already clips to, so the authors' agent runs on it
unchanged. Only at the environment boundary is u decoded: a = D(s, c u).

Networks are the authors' `MLP` (upstream/utils/networks.py).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from functools import partial

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from gfp_eta.upstream import MLP


@dataclass(frozen=True)
class VAEConfig:
    """The latent space. Defaults follow PLAS where it has one."""

    latent_mult: int = 2          # latent dim = latent_mult * action_dim (PLAS: 2)
    hidden_dims: tuple = (512, 512, 512)
    layer_norm: bool = True
    # KL weight. PLAS uses 0.5; on actions in [-1, 1] that collapses the
    # posterior (the decoder outputs the mean and every sample lands inside the
    # convex hull -- measured in notebook 02, Sec. 1). Reading the summed-MSE
    # reconstruction as a Gaussian likelihood with sigma ~ 0.07 gives
    # beta ~ 0.01; the toy sweep there confirms it (0.05 under-fits the
    # supports, 0.002 leaves holes in the box).
    beta: float = 0.01
    # c: latent actions live in [-c, c]^L. PLAS fixes c = 2, which assumes the
    # posterior means are ~N(0, 1); at the beta used here they are wider, and
    # a fixed box would clip real data onto its faces. None = set c from the
    # data, as the 99.5th percentile of |mu| -- still a convex box.
    box: float | None = None
    box_quantile: float = 0.995
    lr: float = 3e-4
    batch_size: int = 256
    steps: int | None = None      # None -> 10% of the RL budget, >= 1000
    n_steps_fused: int = 50

    def resolved_steps(self, rl_steps: int) -> int:
        return int(self.steps) if self.steps else max(1000, int(0.1 * rl_steps))

    def describe(self) -> str:
        c = f"{self.box:g}" if self.box else f"q{self.box_quantile:g}"
        return f"vae_L{self.latent_mult}x_b{self.beta:g}_c{c}"


class ActionVAE(nn.Module):
    action_dim: int
    latent_dim: int
    hidden_dims: tuple
    layer_norm: bool

    def setup(self):
        self.enc = MLP((*self.hidden_dims, 2 * self.latent_dim), activate_final=False,
                       layer_norm=self.layer_norm)
        self.dec = MLP((*self.hidden_dims, self.action_dim), activate_final=False,
                       layer_norm=self.layer_norm)

    def encode(self, obs, actions):
        h = self.enc(jnp.concatenate([obs, actions], -1))
        mu, log_std = jnp.split(h, 2, axis=-1)
        return mu, jnp.clip(log_std, -4.0, 15.0)

    def decode(self, obs, z):
        return jnp.tanh(self.dec(jnp.concatenate([obs, z], -1)))

    def __call__(self, obs, actions, rng):
        mu, log_std = self.encode(obs, actions)
        z = mu + jnp.exp(log_std) * jax.random.normal(rng, mu.shape)
        return self.decode(obs, z), mu, log_std


def _loss(params, model, beta, batch, rng):
    recon, mu, log_std = model.apply(params, batch["observations"], batch["actions"], rng)
    rec = jnp.mean(jnp.sum((recon - batch["actions"]) ** 2, -1))
    kl = jnp.mean(jnp.sum(0.5 * (mu**2 + jnp.exp(2 * log_std) - 1) - log_std, -1))
    return rec + beta * kl, dict(recon=rec, kl=kl)


class LatentActionSpace:
    """A trained VAE plus the encode / decode maps the RL agent needs."""

    def __init__(self, model: ActionVAE, params, cfg: VAEConfig, stats: dict):
        self.model, self.params, self.cfg, self.stats = model, params, cfg, stats
        self.box = float(stats["box"])
        self._enc = jax.jit(lambda p, o, a: model.apply(p, o, a, method=ActionVAE.encode)[0])
        self._dec = jax.jit(lambda p, o, z: model.apply(p, o, z, method=ActionVAE.decode))

    @property
    def latent_dim(self):
        return self.model.latent_dim

    def to_latent(self, obs, actions, eps=1e-5, chunk=65536):
        """Dataset actions -> latent actions u = clip(mu / c) in the open box."""
        out = []
        for i in range(0, len(obs), chunk):
            mu = self._enc(self.params, jnp.asarray(obs[i:i + chunk]),
                           jnp.asarray(actions[i:i + chunk]))
            out.append(np.asarray(mu) / self.box)
        u = np.concatenate(out)
        self.stats["frac_latent_clipped"] = float(np.mean(np.abs(u) > 1 - eps))
        return np.clip(u, -1 + eps, 1 - eps).astype(np.float32)

    def decode(self, obs, u):
        """Latent action u in [-1, 1]^L -> environment action."""
        return jnp.clip(self._dec(self.params, obs, self.box * u), -1, 1)

    def wrap_policy(self, agent_fn):
        """Turn an agent's latent-action sampler into an environment policy.

        Keeps the call signature the authors' evaluators use
        (`agent_fn(observations=..., seed=..., temperature=...)`).
        """
        def policy(observations, seed=None, temperature=1.0, **kw):
            u = agent_fn(observations=observations, seed=seed, temperature=temperature)
            return self.decode(jnp.asarray(observations), u)
        return policy


def _cache_key(dataset_id, seed, cfg, steps):
    blob = json.dumps(dict(d=dataset_id, s=seed, c=asdict(cfg), n=steps), sort_keys=True)
    return f"{dataset_id}__{cfg.describe()}__n{steps}__seed{seed}__" + \
        hashlib.md5(blob.encode()).hexdigest()[:8]


def train_vae(dataset, dataset_size, cfg: VAEConfig, steps: int, seed=0,
              dataset_id="", cache_dir=None, progress=True) -> LatentActionSpace:
    """Fit the VAE on the device-resident dataset (cached per task/seed/config).

    One VAE serves every temperature of a sweep, as one latent space should:
    the comparison across eta is then on a fixed action representation.
    """
    obs_dim = dataset["observations"].shape[-1]
    action_dim = dataset["actions"].shape[-1]
    model = ActionVAE(action_dim, cfg.latent_mult * action_dim,
                      tuple(cfg.hidden_dims), cfg.layer_norm)
    rng = jax.random.PRNGKey(seed + 7919)
    rng, init_rng = jax.random.split(rng)
    params = model.init(init_rng, jnp.zeros((1, obs_dim)), jnp.zeros((1, action_dim)),
                        init_rng)

    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, _cache_key(dataset_id, seed, cfg, steps))
        if os.path.exists(path + ".msgpack"):
            with open(path + ".msgpack", "rb") as f:
                params = flax.serialization.from_bytes(params, f.read())
            with open(path + ".json") as f:
                stats = json.load(f)
            if progress:
                print(f"    [vae] loaded {os.path.basename(path)}")
            return LatentActionSpace(model, params, cfg, stats)

    tx = optax.adam(cfg.lr)
    opt_state = tx.init(params)

    data = {k: dataset[k] for k in ("observations", "actions")}

    @partial(jax.jit, static_argnums=(4,))
    def fused(params, opt_state, rng, data, n):
        def body(carry, _):
            params, opt_state, rng = carry
            rng, i_rng, l_rng = jax.random.split(rng, 3)
            idx = jax.random.randint(i_rng, (cfg.batch_size,), 0, dataset_size)
            batch = {k: v[idx] for k, v in data.items()}
            (_, info), grads = jax.value_and_grad(_loss, has_aux=True)(
                params, model, cfg.beta, batch, l_rng)
            updates, opt_state = tx.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state, rng), info
        (params, opt_state, rng), infos = jax.lax.scan(
            body, (params, opt_state, rng), None, length=n)
        return params, opt_state, rng, jax.tree_util.tree_map(jnp.mean, infos)

    n = cfg.n_steps_fused
    done, info = 0, {}
    while done < steps:
        k = min(n, steps - done)
        params, opt_state, rng, info = fused(params, opt_state, rng, data, k)
        done += k
        if progress and (done % max(steps // 5, 1) < k or done == steps):
            print(f"    [vae] step {done:>7d}/{steps}  recon {float(info['recon']):.4f}"
                  f"  kl {float(info['kl']):.3f}", flush=True)

    # how well the box is covered and how well it decodes
    rng, e_rng, p_rng = jax.random.split(rng, 3)
    idx = jax.random.randint(e_rng, (min(8192, dataset_size),), 0, dataset_size)
    obs, act = dataset["observations"][idx], dataset["actions"][idx]
    mu, _ = model.apply(params, obs, act, method=ActionVAE.encode)
    rec = model.apply(params, obs, mu, method=ActionVAE.decode)
    box = float(cfg.box) if cfg.box else float(jnp.quantile(jnp.abs(mu), cfg.box_quantile))
    stats = dict(
        box=box,
        steps=int(steps), recon_final=float(info["recon"]), kl_final=float(info["kl"]),
        recon_mse_at_mean=float(jnp.mean(jnp.sum((rec - act) ** 2, -1))),
        frac_mu_outside_box=float(jnp.mean(jnp.any(jnp.abs(mu) > box, -1))),
        frac_coords_outside_box=float(jnp.mean(jnp.abs(mu) > box)),
        latent_dim=int(model.latent_dim),
    )
    if path:
        with open(path + ".msgpack", "wb") as f:
            f.write(flax.serialization.to_bytes(params))
        with open(path + ".json", "w") as f:
            json.dump(stats, f)
    return LatentActionSpace(model, params, cfg, stats)
