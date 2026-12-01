from __future__ import annotations

import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np
import optax

from kalman_gfp import covariance as C
from kalman_gfp.agent import AffineVelocity
from utils.networks import ActorVectorField

D = 2
FLOW_STEPS = 10
K = 16
EPS = 1e-3


def unit(deg):
    r = np.deg2rad(deg)
    return np.array([np.cos(r), np.sin(r)])


def layout(name):
    std_long, std_short = 0.22, 0.035
    if name == "aligned":
        mb, ub = np.array([0.30, 0.10]), unit(20.0)
        ma, ua = mb - 0.75 * ub + 0.05 * unit(110.0), unit(110.0)
    else:
        mb, ub = np.array([0.25, -0.05]), unit(20.0)
        ma, ua = mb + 0.75 * unit(110.0), unit(110.0)
    a_star = mb + 0.70 * ub + 0.10 * unit(110.0)
    comps = []
    for m, u in ((ma, ua), (mb, ub)):
        n = np.array([-u[1], u[0]])
        rot = np.stack([u, n], 1)
        cov = rot @ np.diag([std_long ** 2, std_short ** 2]) @ rot.T
        comps.append(dict(mean=m, u=u, n=n, cov=cov))
    return comps, a_star


def sample_data(comps, n, rs):
    lab = rs.randint(0, 2, size=n)
    x = np.empty((n, D))
    for i, c in enumerate(comps):
        idx = lab == i
        x[idx] = rs.multivariate_normal(c["mean"], c["cov"], size=idx.sum())
    return np.clip(x, -0.999, 0.999), lab


def q_fn(a, a_star):
    return -jnp.sum((a - a_star) ** 2, axis=-1)


def make_flow_nets():
    vf = ActorVectorField(hidden_dims=(256, 256, 256), action_dim=D, need_time=True, encode_time_dim=64)
    actor = ActorVectorField(hidden_dims=(256, 256, 256), action_dim=D, need_time=False)
    aff = AffineVelocity(hidden_dims=(256, 256), action_dim=D, encode_time_dim=64)
    return vf, actor, aff


def train_flows(data, seed, steps=6000, bs=512):
    vf, _, aff = make_flow_nets()
    obs1 = jnp.zeros((1, 1))
    key = jax.random.PRNGKey(seed)
    k1, k2, key = jax.random.split(key, 3)
    p_vf = vf.init(k1, obs1, jnp.zeros((1, D)), jnp.zeros((1, 1)))["params"]
    p_aff = aff.init(k2, obs1, jnp.zeros((1, 1)))["params"]
    params = dict(vf=p_vf, aff=p_aff)
    tx = optax.adam(3e-4)
    opt = tx.init(params)
    data = jnp.asarray(data, jnp.float32)

    def loss(params, rng):
        r1, r2, r3 = jax.random.split(rng, 3)
        x1 = data[jax.random.randint(r1, (bs,), 0, data.shape[0])]
        x0 = jax.random.normal(r2, (bs, D))
        t = jax.random.uniform(r3, (bs, 1))
        xt = (1 - t) * x0 + t * x1
        vel = x1 - x0
        obs = jnp.zeros((bs, 1))
        l_vf = jnp.mean((vf.apply({"params": params["vf"]}, obs, xt, t) - vel) ** 2)
        a, b = aff.apply({"params": params["aff"]}, obs, t)
        l_aff = jnp.mean((jnp.einsum("bij,bj->bi", a, xt) + b - vel) ** 2)
        return l_vf + l_aff, (l_vf, l_aff)

    def step(carry, rng):
        params, opt = carry
        (l, aux), g = jax.value_and_grad(loss, has_aux=True)(params, rng)
        up, opt = tx.update(g, opt, params)
        return (optax.apply_updates(params, up), opt), aux

    run = jax.jit(lambda c, ks: jax.lax.scan(step, c, ks))
    (params, opt), aux = run((params, opt), jax.random.split(key, steps))
    return params, [float(v[-1]) for v in aux]


def flow_actions(vf, p_vf, z, clip=True):
    obs = jnp.zeros((*z.shape[:-1], 1))
    x = z
    for i in range(FLOW_STEPS):
        t = jnp.full((*z.shape[:-1], 1), i / FLOW_STEPS)
        x = x + vf.apply({"params": p_vf}, obs, x, t) / FLOW_STEPS
    return jnp.clip(x, -1, 1) if clip else x


def affine_cov(aff, p_aff):
    ts = jnp.arange(FLOW_STEPS, dtype=jnp.float32)[:, None] / FLOW_STEPS
    a_seq, b_seq = aff.apply({"params": p_aff}, jnp.zeros((FLOW_STEPS, 1)), ts)
    m, cov = C.affine_moments(a_seq, b_seq)
    return m, cov


def metric_cov(variant, flows, rng):
    vf, _, aff = make_flow_nets()
    if variant in ("V1", "V1d"):
        z = jax.random.normal(rng, (K, D))
        acts = flow_actions(vf, flows["vf"], z, clip=False)
        cov, _ = C.ledoit_wolf(acts)
        if variant == "V1d":
            cov = C.diagonal(cov)
    elif variant == "V2":
        _, cov = affine_cov(aff, flows["aff"])
    else:
        cov = jnp.eye(D)
    return C.normalize(jax.lax.stop_gradient(cov), eps=EPS)


def train_actor(variant, flows, a_star, alphas, seed, steps=4000, bs=512):
    vf, actor, _ = make_flow_nets()
    key = jax.random.PRNGKey(seed + 100)
    k1, key = jax.random.split(key)
    p0 = actor.init(k1, jnp.zeros((1, 1)), jnp.zeros((1, D)))["params"]
    tx = optax.adam(3e-4)
    a_star = jnp.asarray(a_star, jnp.float32)
    alphas = jnp.asarray(alphas, jnp.float32)
    n_a = alphas.shape[0]
    ps = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n_a, *x.shape)), p0)
    opts = jax.vmap(tx.init)(ps)

    def loss(p, alpha, rng):
        r1, r2 = jax.random.split(rng)
        z = jax.random.normal(r1, (bs, D))
        a_om = flow_actions(vf, flows["vf"], z)
        a_th = actor.apply({"params": p}, jnp.zeros((bs, 1)), z)
        if variant == "V0":
            pen = jnp.mean((a_th - a_om) ** 2)
        else:
            cov_n = metric_cov(variant, flows, r2)
            pen = jnp.mean(C.mahalanobis_sq(a_th - a_om, cov_n[None]) / D)
        q = q_fn(jnp.clip(a_th, -1, 1), a_star)
        lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
        return -lam * q.mean() + alpha * pen

    def one(p, opt, alpha, rng):
        l, g = jax.value_and_grad(loss)(p, alpha, rng)
        up, opt = tx.update(g, opt, p)
        return optax.apply_updates(p, up), opt

    def step(carry, rng):
        ps, opts = carry
        ps, opts = jax.vmap(one, in_axes=(0, 0, 0, None))(ps, opts, alphas, rng)
        return (ps, opts), None

    run = jax.jit(lambda c, ks: jax.lax.scan(step, c, ks))
    (ps, _), _ = run((ps, opts), jax.random.split(key, steps))
    return [jax.tree_util.tree_map(lambda x: x[i], ps) for i in range(n_a)]


def measure(comps, flows, p_actor, a_star, n=4000, seed=7):
    vf, actor, _ = make_flow_nets()
    z = jax.random.normal(jax.random.PRNGKey(seed), (n, D))
    a_om = np.asarray(flow_actions(vf, flows["vf"], z))
    a_th = np.asarray(jnp.clip(actor.apply({"params": p_actor}, jnp.zeros((n, 1)), z), -1, 1))
    prec = [np.linalg.inv(c["cov"]) for c in comps]
    md = np.stack([np.einsum("bi,ij,bj->b", a_om - c["mean"], P, a_om - c["mean"]) for c, P in zip(comps, prec)], 1)
    lab = md.argmin(1)
    delta = a_th - a_om
    out = dict()
    along = np.empty(n)
    across = np.empty(n)
    for i, c in enumerate(comps):
        idx = lab == i
        along[idx] = delta[idx] @ c["u"]
        across[idx] = delta[idx] @ c["n"]
    for i, name in enumerate(("A", "B")):
        idx = lab == i
        out[f"{name}_frac"] = float(idx.mean())
        out[f"{name}_along"] = float(np.abs(along[idx]).mean())
        out[f"{name}_across"] = float(np.abs(across[idx]).mean())
        out[f"{name}_ratio"] = out[f"{name}_along"] / max(out[f"{name}_across"], 1e-9)
    out["dist"] = float(np.linalg.norm(delta, axis=1).mean())
    out["q_actor"] = float(np.asarray(q_fn(jnp.asarray(a_th), jnp.asarray(a_star))).mean())
    out["q_flow"] = float(np.asarray(q_fn(jnp.asarray(a_om), jnp.asarray(a_star))).mean())
    return out, a_om, a_th


def ellipse(cov_n, center, scale=0.12, n=100):
    w, v = np.linalg.eigh(cov_n)
    th = np.linspace(0, 2 * np.pi, n)
    circ = np.stack([np.cos(th), np.sin(th)], 1) * np.sqrt(w)
    return center + scale * circ @ v.T


def plot_variant(variant, alpha, panels, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 5.6))
    for ax, pan in zip(np.atleast_1d(axes), panels):
        g = np.linspace(-1, 1, 200)
        xx, yy = np.meshgrid(g, g)
        qq = -((xx - pan["a_star"][0]) ** 2 + (yy - pan["a_star"][1]) ** 2)
        ax.contour(xx, yy, qq, levels=14, colors="0.75", linewidths=0.7)
        ax.scatter(*pan["data"][:1500].T, s=3, c="0.55", alpha=0.35, label="dataset")
        ax.scatter(*pan["a_om"][:600].T, s=5, c="tab:blue", alpha=0.5, label=r"flow $a_\omega$")
        ax.scatter(*pan["a_th"][:600].T, s=5, c="tab:red", alpha=0.6, label=r"actor $a_\theta$")
        for j in range(0, 600, 15):
            ax.annotate("", xy=pan["a_th"][j], xytext=pan["a_om"][j],
                        arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.5, alpha=0.6))
        ax.plot(*pan["a_star"], marker="*", ms=16, c="gold", mec="k", label=r"$\arg\max Q$")
        if pan.get("cov_n") is not None:
            e = ellipse(pan["cov_n"], pan["a_star"] + np.array([0.0, -0.35]))
            ax.plot(*e.T, c="tab:green", lw=1.5, label=r"$\Sigma_n$ shape")
        m = pan["metrics"]
        ax.set_title(f"{pan['layout']}  |  B: along {m['B_along']:.3f}, across {m['B_across']:.3f}, ratio {m['B_ratio']:.1f}", fontsize=10)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.legend(loc="lower left", fontsize=8)
    fig.suptitle(f"{variant}  (alpha = {alpha})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(out_dir="kalman_metric/results/toy", alphas=(0.3, 1.0, 3.0), fig_alpha=1.0, seeds=(0, 1, 2)):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    panels = {v: [] for v in ("V0", "V1", "V1d", "V2")}
    t0 = time.time()
    for lay in ("aligned", "misaligned"):
        comps, a_star = layout(lay)
        for seed in seeds:
            rs = np.random.RandomState(seed)
            data, _ = sample_data(comps, 20000, rs)
            flows, fl = train_flows(data, seed)
            m_aff, cov_aff = affine_cov(make_flow_nets()[2], flows["aff"])
            emp = np.cov(data.T)
            ens = np.asarray(metric_cov("V1", flows, jax.random.PRNGKey(seed)))
            print(f"[{time.time() - t0:6.0f}s] {lay} seed {seed}: flow loss {fl[0]:.3f}, affine loss {fl[1]:.3f}", flush=True)
            for variant in ("V0", "V1", "V1d", "V2"):
                ps = train_actor(variant, flows, a_star, alphas, seed)
                for alpha, p in zip(alphas, ps):
                    met, a_om, a_th = measure(comps, flows, p, a_star)
                    row = dict(layout=lay, seed=seed, variant=variant, alpha=alpha, **met)
                    rows.append(row)
                    if seed == seeds[0] and alpha == fig_alpha:
                        cov_n = None
                        if variant == "V1":
                            cov_n = ens
                        elif variant == "V1d":
                            cov_n = np.diag(np.diag(ens))
                        elif variant == "V2":
                            cov_n = np.asarray(C.normalize(cov_aff))
                        panels[variant].append(dict(layout=lay, data=data, a_om=a_om, a_th=a_th,
                                                    a_star=a_star, metrics=met, cov_n=cov_n))
                    print(f"[{time.time() - t0:6.0f}s]   {variant} alpha {alpha}: B along {met['B_along']:.3f} across {met['B_across']:.3f} ratio {met['B_ratio']:.2f} dist {met['dist']:.3f} q {met['q_actor']:.3f}", flush=True)
            if seed == seeds[0]:
                summary = dict(layout=lay, data_cov=emp.tolist(),
                               affine_cov=np.asarray(cov_aff).tolist(), affine_mean=np.asarray(m_aff).tolist(),
                               ens_cov_n=ens.tolist(), data_mean=data.mean(0).tolist())
                (out / f"cov_{lay}.json").write_text(json.dumps(summary, indent=1))
    for variant, pans in panels.items():
        plot_variant(variant, fig_alpha, pans, out / f"toy_{variant}.png")
    (out / "toy_metrics.json").write_text(json.dumps(rows, indent=1))
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:])
    seeds = tuple(int(s) for s in kw.get("seeds", "0,1,2").split(","))
    main(out_dir=kw.get("out", "kalman_metric/results/toy"), seeds=seeds)
