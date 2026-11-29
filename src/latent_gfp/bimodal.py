r"""Latent GFP with a two-mode prior: post-training on top of the authors' GFP.

Stage 1 (pretraining) is the authors' GFP, unchanged (`gfp_eta.train`, their
tuned constant eta*). It provides a critic Q and an actor mu_theta.

Stage 2 -- the VAE. Every dataset action is labelled by the frozen critic:

    y(s, a) = 1  if  g(s, a) > 1/2,  i.e.  Q(s, a) > Q(s, mu_theta(s, z)),

the dataset action beats the actor's proposal ("good"); y = 0 otherwise. A
conditional VAE q(z | s, a), a = D(s, z) is trained with a prior that depends
on the label: z ~ N(+x1, I) for good actions and N(-x1, I) for the others. The
latent space is thereby split into a "good" half and a "bad" half, each one
Gaussian -- unimodal and convex -- whatever shape the actions had.

Stage 3 -- the latent guiding policy. A velocity field v(s, z_t, t) (the
authors' `ActorVectorField`) is trained by flow matching from N(0, I) to the
latent codes of the dataset actions, weighted exactly like the authors' VaBC
loss, mean(g * ||v - (z1 - z0)||^2), with g from the frozen critic at eta*.
To act: z0 ~ N(0, I), Euler-integrate v for `flow_steps` steps, decode.

Why it could help: flow matching regresses a velocity that is the *average*
over all noise-to-data paths through a point. Where a|s has two separated good
modes a1, a2, the averaged paths drift between them and a few Euler steps
land part of the mass near (a1 + a2) / 2. In the latent space the good actions
were pushed into one Gaussian blob, so the paths are nearly straight and the
decoder -- not the flow -- carries the multimodality.

What it cannot do: a continuous decoder maps the connected blob onto the
actions, so it must cross the gap between a1 and a2 *somewhere*; it can only
make that crossing thin (low probability). Notebook 05 measures how thin.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from functools import partial

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from gfp_eta.upstream import ActorVectorField

from .vae import ActionVAE


# ---------------------------------------------------------------------------
# labels from the frozen critic
# ---------------------------------------------------------------------------
def critic_labels(agent, dataset, dataset_size, chunk=8192, seed=0):
    """lam * dQ for every transition, from the pretrained agent (frozen).

    The same quantity the authors' guidance divides by eta: positive when the
    dataset action beats the actor's proposal. Returns a float32 numpy array.
    """
    probe = jax.jit(lambda b, k: agent.guidance_probe(b, k, n_policy_samples=2)["lam_dq"])
    out = []
    for i, s in enumerate(range(0, dataset_size, chunk)):
        b = {k: dataset[k][s:s + chunk] for k in ("observations", "actions")}
        out.append(np.asarray(probe(b, jax.random.PRNGKey(seed * 7919 + i))))
    return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------------------
# stage 2: the VAE with a label-conditional two-Gaussian prior
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BimodalVAEConfig:
    latent_dim: int | None = None       # None -> the action dimension
    hidden_dims: tuple = (512, 512, 512)
    layer_norm: bool = True
    center_norm: float = 3.0            # ||x1||: the two prior means are 2*3 = 6 sd apart
    beta: float = 0.01                  # KL weight (0.5 collapses the posterior, see notebook 03)
    # weight of the KL's mean term, 0.5 ||mu - c_y||^2, which is what pulls good
    # actions to +x1 and bad ones to -x1. None = beta. At beta = 0.01 the pull
    # loses to reconstruction and the halves do not separate (notebook 05).
    beta_mean: float | None = None
    lr: float = 3e-4
    batch_size: int = 256
    steps: int = 100_000
    n_steps_fused: int = 50
    val_frac: float = 0.05

    def describe(self):
        bm = "" if self.beta_mean is None else f"_bm{self.beta_mean:g}"
        return f"bvae_L{self.latent_dim or 'a'}_m{self.center_norm:g}_b{self.beta:g}{bm}_n{self.steps}"


def _center(L, norm):
    return jnp.full((L,), norm / np.sqrt(L), jnp.float32)


def train_bimodal_vae(dataset, dataset_size, labels, cfg: BimodalVAEConfig, seed=0,
                      cache_dir=None, cache_key="", progress=True):
    """Fit the VAE on a train split; return (model, params, x1, split, history)."""
    obs_dim = dataset["observations"].shape[-1]
    action_dim = dataset["actions"].shape[-1]
    L = cfg.latent_dim or action_dim
    model = ActionVAE(action_dim, L, tuple(cfg.hidden_dims), cfg.layer_norm)
    x1 = _center(L, cfg.center_norm)

    rng_np = np.random.default_rng(seed)
    perm = rng_np.permutation(dataset_size)
    n_val = max(1, int(cfg.val_frac * dataset_size))
    split = dict(val=np.sort(perm[:n_val]), train=np.sort(perm[n_val:]))

    key = jax.random.PRNGKey(seed + 104729)
    key, init_key = jax.random.split(key)
    params = model.init(init_key, jnp.zeros((1, obs_dim)), jnp.zeros((1, action_dim)), init_key)

    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        tag = hashlib.md5(json.dumps([cache_key, asdict(cfg), seed], sort_keys=True,
                                     default=str).encode()).hexdigest()[:10]
        path = os.path.join(cache_dir, f"{cfg.describe()}_{tag}")
        if os.path.exists(path + ".msgpack"):
            with open(path + ".msgpack", "rb") as f:
                params = flax.serialization.from_bytes(params, f.read())
            with open(path + ".json") as f:
                history = json.load(f)
            if progress:
                print(f"    [vae] loaded {os.path.basename(path)}")
            return model, params, x1, split, history

    tr = jnp.asarray(split["train"])
    data = dict(obs=dataset["observations"], act=dataset["actions"],
                y=jnp.asarray(labels > 0, jnp.float32))
    tx = optax.adam(cfg.lr)
    opt = tx.init(params)

    def loss_fn(p, b, k):
        mu, log_std = model.apply(p, b["obs"], b["act"], method=ActionVAE.encode)
        z = mu + jnp.exp(log_std) * jax.random.normal(k, mu.shape)
        rec = model.apply(p, b["obs"], z, method=ActionVAE.decode)
        rec_err = jnp.mean(jnp.sum((rec - b["act"]) ** 2, -1))
        c = (2.0 * b["y"][:, None] - 1.0) * x1[None]           # +x1 good, -x1 bad
        kl_var = jnp.mean(jnp.sum(0.5 * (jnp.exp(2 * log_std) - 1.0) - log_std, -1))
        kl_mean = jnp.mean(jnp.sum(0.5 * (mu - c) ** 2, -1))
        bm = cfg.beta if cfg.beta_mean is None else cfg.beta_mean
        return rec_err + cfg.beta * kl_var + bm * kl_mean, dict(recon=rec_err, kl=kl_var + kl_mean)

    @partial(jax.jit, static_argnums=(4,))
    def fused(p, o, k, data, n):
        def body(carry, _):
            p, o, k = carry
            k, ik, lk = jax.random.split(k, 3)
            idx = tr[jax.random.randint(ik, (cfg.batch_size,), 0, tr.shape[0])]
            b = {kk: v[idx] for kk, v in data.items()}
            (_, info), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b, lk)
            u, o = tx.update(g, o, p)
            return (optax.apply_updates(p, u), o, k), info
        (p, o, k), infos = jax.lax.scan(body, (p, o, k), None, length=n)
        return p, o, k, jax.tree_util.tree_map(jnp.mean, infos)

    history, done = [], 0
    while done < cfg.steps:
        n = min(cfg.n_steps_fused, cfg.steps - done)
        params, opt, key, info = fused(params, opt, key, data, n)
        done += n
        if done % max(cfg.steps // 20, n) < n or done == cfg.steps:
            history.append(dict(step=done, recon=float(info["recon"]), kl=float(info["kl"])))
            if progress and (done % max(cfg.steps // 5, n) < n or done == cfg.steps):
                print(f"    [vae] step {done:>7d}/{cfg.steps}  recon {history[-1]['recon']:.4f}"
                      f"  kl {history[-1]['kl']:.2f}", flush=True)
    if path:
        with open(path + ".msgpack", "wb") as f:
            f.write(flax.serialization.to_bytes(params))
        with open(path + ".json", "w") as f:
            json.dump(history, f)
    return model, params, x1, split, history


def encode_mean(model, params, obs, act, chunk=65536):
    enc = jax.jit(lambda o, a: model.apply(params, o, a, method=ActionVAE.encode)[0])
    return jnp.concatenate([enc(obs[i:i + chunk], act[i:i + chunk])
                            for i in range(0, obs.shape[0], chunk)])


def vae_report(model, params, x1, agent, dataset, labels, split, n=8192, seed=0):
    """Held-out tests of the VAE: reconstruction, label separation, and what
    the two prior modes decode to, judged by the frozen critic.

    Returns `(metrics, arrays)`; arrays feed the figures.
    """
    rng = np.random.default_rng(seed)
    idx = jnp.asarray(rng.choice(split["val"], size=min(n, len(split["val"])), replace=False))
    obs, act = dataset["observations"][idx], dataset["actions"][idx]
    y = labels[np.asarray(idx)] > 0
    mu = encode_mean(model, params, obs, act)
    rec = model.apply(params, obs, mu, method=ActionVAE.decode)
    err = jnp.sum((rec - act) ** 2, -1)
    proj = mu @ (x1 / jnp.linalg.norm(x1))                   # coordinate along the +x1 axis
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    z_good = x1[None] + jax.random.normal(k1, mu.shape)
    z_bad = -x1[None] + jax.random.normal(k2, mu.shape)
    dec = lambda z: jnp.clip(model.apply(params, obs, z, method=ActionVAE.decode), -1, 1)
    q = lambda a: agent.critic_eval(obs, a)
    q_data, q_good, q_bad = q(act), q(dec(z_good)), q(dec(z_bad))
    act_var = jnp.sum(jnp.var(act, axis=0))
    metrics = dict(
        recon_mse_val=float(err.mean()),
        recon_r2_val=float(1.0 - err.mean() / act_var),       # 1 = perfect, 0 = predicts the mean
        frac_good_labels=float(y.mean()),
        label_accuracy_from_latent=float(np.mean((np.asarray(proj) > 0) == y)),
        q_dataset_actions=float(q_data.mean()),
        q_decoded_good_mode=float(q_good.mean()),
        q_decoded_bad_mode=float(q_bad.mean()),
        frac_good_mode_beats_dataset=float(jnp.mean(q_good > q_data)),
    )
    arrays = dict(mu=np.asarray(mu), y=y, proj=np.asarray(proj), err=np.asarray(err),
                  q_data=np.asarray(q_data), q_good=np.asarray(q_good), q_bad=np.asarray(q_bad))
    return metrics, arrays


# ---------------------------------------------------------------------------
# stage 3: the latent guiding policy (flow matching in the latent space)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LatentFlowConfig:
    steps: int = 500_000
    batch_size: int | None = None       # None -> the authors' batch for the task
    lr: float = 3e-4                    # the authors' lr
    flow_steps: int = 10                # the authors' Euler steps
    n_steps_fused: int = 50
    eta: float | None = None            # None -> the authors' eta* for the task


class LatentFlowPolicy:
    """z0 ~ N(0, I) -> Euler(v) -> decode. Same call signature as the agent's samplers."""

    def __init__(self, net, params, model, vae_params, flow_steps, latent_dim):
        self.net, self.params, self.model, self.vae_params = net, params, model, vae_params
        self.flow_steps, self.L = flow_steps, latent_dim

        @jax.jit
        def _act(obs, key):
            squeeze = obs.ndim == 1
            o = obs[None] if squeeze else obs
            z = jax.random.normal(key, (o.shape[0], self.L))
            for i in range(self.flow_steps):
                t = jnp.full((o.shape[0], 1), i / self.flow_steps)
                z = z + self.net.apply(self.params, o, z, t) / self.flow_steps
            a = jnp.clip(self.model.apply(self.vae_params, o, z, method=ActionVAE.decode), -1, 1)
            return a[0] if squeeze else a

        self._act = _act

    def sample_actions(self, observations, seed=None, temperature=1.0, **kw):
        key = seed if seed is not None else jax.random.PRNGKey(0)
        return self._act(jnp.asarray(observations), key)


class PriorModePolicy:
    """No flow at all: z ~ N(+x1, I), decoded. The VAE's 'good' half on its own."""

    def __init__(self, model, vae_params, x1):
        self.model, self.vae_params, self.x1 = model, vae_params, x1

        @jax.jit
        def _act(obs, key):
            squeeze = obs.ndim == 1
            o = obs[None] if squeeze else obs
            z = self.x1[None] + jax.random.normal(key, (o.shape[0], self.x1.shape[0]))
            a = jnp.clip(self.model.apply(self.vae_params, o, z, method=ActionVAE.decode), -1, 1)
            return a[0] if squeeze else a

        self._act = _act

    def sample_actions(self, observations, seed=None, temperature=1.0, **kw):
        key = seed if seed is not None else jax.random.PRNGKey(0)
        return self._act(jnp.asarray(observations), key)


def train_latent_flow(dataset, dataset_size, latents, lam_dq, agent_cfg, cfg: LatentFlowConfig,
                      model, vae_params, seed=0, progress=True, evaluate=None,
                      eval_fractions=(0.8, 0.9, 1.0)):
    """The authors' VaBC objective, in the latent space, with the frozen critic's g.

    `evaluate(policy) -> score`, if given, is called at `eval_fractions` of
    training (the authors' OGBench rule: the final score is their mean).
    Returns `(policy, params, history, evals)`.
    """
    obs_dim = dataset["observations"].shape[-1]
    L = latents.shape[-1]
    eta = float(cfg.eta if cfg.eta is not None else agent_cfg["eta_temperature"])
    batch = int(cfg.batch_size or agent_cfg["batch_size"])
    net = ActorVectorField(hidden_dims=tuple(agent_cfg["actor_hidden_dims"]), action_dim=L,
                           layer_norm=agent_cfg["actor_layer_norm"], need_time=True,
                           encode_time_dim=agent_cfg["encode_time_dim"])
    key = jax.random.PRNGKey(seed + 15485863)
    key, ik = jax.random.split(key)
    params = net.init(ik, jnp.zeros((1, obs_dim)), jnp.zeros((1, L)), jnp.zeros((1, 1)))
    tx = optax.adam(cfg.lr)
    opt = tx.init(params)
    # g = sigma(lam dQ / eta): the authors' two-way softmax, from the frozen critic
    g_all = jax.nn.sigmoid(jnp.asarray(lam_dq) / eta)
    data = dict(obs=dataset["observations"], z=latents, g=g_all)

    def loss_fn(p, b, k):
        k0, kt = jax.random.split(k)
        x0 = jax.random.normal(k0, b["z"].shape)
        t = jax.random.uniform(kt, (b["z"].shape[0], 1))
        xt = (1 - t) * x0 + t * b["z"]
        err = jnp.mean((net.apply(p, b["obs"], xt, t) - (b["z"] - x0)) ** 2, axis=1)
        return jnp.mean(b["g"] * err), jnp.mean(err)

    @partial(jax.jit, static_argnums=(4,))
    def fused(p, o, k, data, n):
        def body(carry, _):
            p, o, k = carry
            k, ik, lk = jax.random.split(k, 3)
            idx = jax.random.randint(ik, (batch,), 0, dataset_size)
            b = {kk: v[idx] for kk, v in data.items()}
            (loss, err), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, b, lk)
            u, o = tx.update(grads, o, p)
            return (optax.apply_updates(p, u), o, k), dict(loss=loss, flow_error=err)
        (p, o, k), infos = jax.lax.scan(body, (p, o, k), None, length=n)
        return p, o, k, jax.tree_util.tree_map(jnp.mean, infos)

    eval_at = sorted({max(1, int(round(f * cfg.steps))) for f in eval_fractions})
    history, evals, done = [], [], 0
    while done < cfg.steps:
        n = min(cfg.n_steps_fused, cfg.steps - done)
        if eval_at and evaluate is not None:
            n = min(n, max(1, eval_at[0] - done))
        params, opt, key, info = fused(params, opt, key, data, n)
        done += n
        if done % max(cfg.steps // 50, n) < n or done == cfg.steps:
            history.append(dict(step=done, loss=float(info["loss"]),
                                flow_error=float(info["flow_error"])))
            if progress and (done % max(cfg.steps // 10, n) < n or done == cfg.steps):
                print(f"    [flow] step {done:>7d}/{cfg.steps}  weighted loss "
                      f"{history[-1]['loss']:.4f}", flush=True)
        if evaluate is not None and eval_at and done >= eval_at[0]:
            eval_at.pop(0)
            score = evaluate(LatentFlowPolicy(net, params, model, vae_params, cfg.flow_steps, L))
            evals.append(dict(step=done, score=float(score)))
            if progress:
                print(f"    [flow] eval @{done}: {score:.1f}", flush=True)
    policy = LatentFlowPolicy(net, params, model, vae_params, cfg.flow_steps, L)
    return policy, params, history, evals


# ---------------------------------------------------------------------------
# the averaging bias, measured on the trained policies
# ---------------------------------------------------------------------------
def off_support_rate(sample_fn, obs_anchor, neighbour_actions, anchor_actions=None,
                     n_samples=64, seed=0):
    """At multimodal states: how often does a policy's action fall off the data?

    For each anchor state, draw n_samples actions and measure each one's
    distance to the nearest action taken at similar states (`neighbour_actions`,
    shape (N, k, d)). The yardstick is the data's own spacing: the 90th
    percentile of the gaps between those actions and their nearest other one.
    A sample beyond it is "off support". With `anchor_actions` (the action the
    dataset itself took at each anchor), the same test is applied to them: the
    rate the data scores against itself, the floor a policy can be compared to.

    Returns dict(policy_rate, policy_dist, data_rate, data_dist); dist is the
    median distance in units of the yardstick.
    """
    N = neighbour_actions.shape[0]
    p_rate, p_dist, d_rate, d_dist = [], [], [], []
    for i in range(N):
        a = neighbour_actions[i]
        nn = np.sort(np.linalg.norm(a[:, None] - a[None], axis=2), axis=1)[:, 1]
        scale = np.quantile(nn, 0.9) + 1e-6
        obs = jnp.repeat(jnp.asarray(obs_anchor[i])[None], n_samples, axis=0)
        s = np.asarray(sample_fn(observations=obs, seed=jax.random.PRNGKey(seed + i)))
        dmin = np.min(np.linalg.norm(s[:, None] - a[None], axis=2), axis=1) / scale
        p_rate.append(np.mean(dmin > 1.0)); p_dist.append(np.median(dmin))
        if anchor_actions is not None:
            dd = np.min(np.linalg.norm(a - anchor_actions[i][None], axis=1)) / scale
            d_rate.append(float(dd > 1.0)); d_dist.append(dd)
    out = dict(policy_rate=float(np.mean(p_rate)), policy_dist=float(np.mean(p_dist)))
    if d_rate:
        out.update(data_rate=float(np.mean(d_rate)), data_dist=float(np.mean(d_dist)))
    return out


def make_evaluator(task, make_eval_env, ds_info, episodes, n_envs=10, seed=0):
    """`score(policy)` with the authors' evaluation for the task's benchmark:
    OGBench success rate (their evaluate_parallel), Minari normalised return."""
    from gfp_eta.data import is_ogbench
    from gfp_eta.evaluation import OGBenchEvaluator, evaluate_vector

    if is_ogbench(task):
        ev = OGBenchEvaluator(make_eval_env, num_eval_episodes=episodes, n_envs=min(n_envs, episodes))
        return lambda pol: ev(pol.sample_actions if hasattr(pol, "sample_actions") else pol,
                              seed=seed)["normalized_score"]
    return lambda pol: evaluate_vector(
        pol.sample_actions if hasattr(pol, "sample_actions") else pol, make_eval_env,
        ds_info["ref_scores"], num_eval_episodes=episodes, n_envs=min(n_envs, episodes),
        seed=seed)["normalized_score"]


def mode_coverage(sample_fn, obs_anchor, neighbour_actions, group_labels, n_samples=64, seed=0):
    """At states where the data has two groups of actions: does a policy use both?

    Each sample is assigned to the nearer group centre, or to "between" when it
    is closer to the midpoint of the two centres than to either. Returns
    dict(coverage, between): coverage = 2 min(n_A, n_B) / (n_A + n_B), 1 when
    the two groups are used equally, 0 when one is dropped; between = the
    fraction of samples in the middle -- the averaging bias itself.
    """
    cov, mid = [], []
    for i in range(len(neighbour_actions)):
        a, lab = neighbour_actions[i], group_labels[i]
        c0, c1 = a[lab == 0].mean(0), a[lab == 1].mean(0)
        m = 0.5 * (c0 + c1)
        o = jnp.repeat(jnp.asarray(obs_anchor[i])[None], n_samples, axis=0)
        s = np.asarray(sample_fn(observations=o, seed=jax.random.PRNGKey(seed + i)))
        d0, d1, dm = (np.linalg.norm(s - c, axis=1) for c in (c0, c1, m))
        between = dm < np.minimum(d0, d1)
        n0, n1 = np.sum(~between & (d0 <= d1)), np.sum(~between & (d1 < d0))
        cov.append(2 * min(n0, n1) / max(n0 + n1, 1)); mid.append(between.mean())
    return dict(coverage=float(np.mean(cov)), between=float(np.mean(mid)))
