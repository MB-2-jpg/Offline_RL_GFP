from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np
import optax

from kalman_gfp import covariance as C
from kalman_gfp.agent import ensure_on_path

ensure_on_path()
from utils.networks import ActorVectorField

D = 2
FLOW_STEPS = 10
K = 16
EPS = 1e-3
Q_OFFSET = 2.0
R_GRID = (0.05, 0.1, 0.25, 0.5, 1.0)
VARIANTS = ("V0", "V1", "V1d") + tuple(f"Vloc{r:g}" for r in R_GRID) + ("Vker",)
LAYOUTS = ("aligned", "misaligned", "banana")


def unit(deg):
    r = np.deg2rad(deg)
    return np.array([np.cos(r), np.sin(r)])


def gaussian_comp(mean, deg, std_long=0.22, std_short=0.035):
    u = unit(deg)
    n = np.array([-u[1], u[0]])
    rot = np.stack([u, n], 1)
    cov = rot @ np.diag([std_long ** 2, std_short ** 2]) @ rot.T
    return dict(kind="gauss", mean=np.asarray(mean), u=u, n=n, cov=cov)


def banana_comp(center, radius, deg_lo, deg_hi, std_r=0.03):
    return dict(kind="arc", center=np.asarray(center), radius=radius, lo=deg_lo, hi=deg_hi, std_r=std_r)


def layout(name):
    if name == "aligned":
        mb = np.array([0.30, 0.10])
        ub = unit(20.0)
        comps = [gaussian_comp(mb - 0.75 * ub + 0.05 * unit(110.0), 110.0), gaussian_comp(mb, 20.0)]
        a_star = mb + 0.70 * ub + 0.10 * unit(110.0)
    elif name == "misaligned":
        mb = np.array([0.25, -0.05])
        comps = [gaussian_comp(mb + 0.75 * unit(110.0), 110.0), gaussian_comp(mb, 20.0)]
        a_star = mb + 0.70 * unit(20.0) + 0.10 * unit(110.0)
    else:
        arc = banana_comp(center=(-0.15, -0.55), radius=0.65, deg_lo=45.0, deg_hi=145.0)
        comps = [gaussian_comp((-0.55, 0.55), 45.0, std_long=0.15), arc]
        a_star = arc["center"] + (arc["radius"] + 0.04) * unit(20.0)
    return comps, a_star


def sample_comp(c, n, rs):
    if c["kind"] == "gauss":
        return rs.multivariate_normal(c["mean"], c["cov"], size=n)
    th = np.deg2rad(rs.uniform(c["lo"], c["hi"], size=n))
    r = c["radius"] + c["std_r"] * rs.normal(size=n)
    return c["center"] + r[:, None] * np.stack([np.cos(th), np.sin(th)], 1)


def sample_data(comps, n, rs):
    lab = rs.randint(0, len(comps), size=n)
    x = np.empty((n, D))
    for i, c in enumerate(comps):
        idx = lab == i
        x[idx] = sample_comp(c, idx.sum(), rs)
    return np.clip(x, -0.999, 0.999), lab


def frame(c, a):
    if c["kind"] == "gauss":
        return np.broadcast_to(c["u"], a.shape), np.broadcast_to(c["n"], a.shape)
    rel = a - c["center"]
    phi = np.arctan2(rel[:, 1], rel[:, 0])
    u = np.stack([-np.sin(phi), np.cos(phi)], 1)
    n = np.stack([np.cos(phi), np.sin(phi)], 1)
    return u, n


def q_fn(a, a_star):
    return Q_OFFSET - jnp.sum((a - a_star) ** 2, axis=-1)


def nets():
    vf = ActorVectorField(hidden_dims=(256, 256, 256), action_dim=D, need_time=True, encode_time_dim=64)
    actor = ActorVectorField(hidden_dims=(256, 256, 256), action_dim=D, need_time=False)
    return vf, actor


def train_flow(data, seed, steps=6000, bs=512):
    vf, _ = nets()
    key = jax.random.PRNGKey(seed)
    k1, key = jax.random.split(key)
    params = vf.init(k1, jnp.zeros((1, 1)), jnp.zeros((1, D)), jnp.zeros((1, 1)))["params"]
    tx = optax.adam(3e-4)
    opt = tx.init(params)
    data = jnp.asarray(data, jnp.float32)

    def loss(params, rng):
        r1, r2, r3 = jax.random.split(rng, 3)
        x1 = data[jax.random.randint(r1, (bs,), 0, data.shape[0])]
        x0 = jax.random.normal(r2, (bs, D))
        t = jax.random.uniform(r3, (bs, 1))
        xt = (1 - t) * x0 + t * x1
        return jnp.mean((vf.apply({"params": params}, jnp.zeros((bs, 1)), xt, t) - (x1 - x0)) ** 2)

    def step(carry, rng):
        params, opt = carry
        l, g = jax.value_and_grad(loss)(params, rng)
        up, opt = tx.update(g, opt, params)
        return (optax.apply_updates(params, up), opt), l

    run = jax.jit(lambda c, ks: jax.lax.scan(step, c, ks))
    (params, _), ls = run((params, opt), jax.random.split(key, steps))
    return params, float(ls[-200:].mean())


def flow_unclipped(p_vf, z):
    vf, _ = nets()
    obs = jnp.zeros((*z.shape[:-1], 1))
    x = z
    for i in range(FLOW_STEPS):
        t = jnp.full((*z.shape[:-1], 1), i / FLOW_STEPS)
        x = x + vf.apply({"params": p_vf}, obs, x, t) / FLOW_STEPS
    return x


def flow_actions(p_vf, z):
    return jnp.clip(flow_unclipped(p_vf, z), -1, 1)


def metric_cov(variant, p_vf, z, rng):
    b = z.shape[0]
    eps_k = jax.random.normal(rng, (b, K, D))
    if variant.startswith("Vloc"):
        r = float(variant[4:])
        cov, _ = C.ledoit_wolf(flow_unclipped(p_vf, z[:, None, :] + r * eps_k))
    elif variant == "Vker":
        acts = flow_unclipped(p_vf, eps_k)
        cov, _, _ = C.kernel_cov(acts, flow_unclipped(p_vf, z))
    else:
        cov, _ = C.ledoit_wolf(flow_unclipped(p_vf, eps_k[:1]))
        cov = jnp.broadcast_to(cov, (b, D, D))
        if variant == "V1d":
            cov = C.diagonal(cov)
    return C.normalize(jax.lax.stop_gradient(cov), eps=EPS)


def train_actor(variant, p_vf, a_star, alphas, seed, steps=4000, bs=512):
    _, actor = nets()
    key = jax.random.PRNGKey(seed + 100)
    k1, key = jax.random.split(key)
    p0 = actor.init(k1, jnp.zeros((1, 1)), jnp.zeros((1, D)))["params"]
    tx = optax.adam(3e-4)
    a_star = jnp.asarray(a_star, jnp.float32)
    alphas = jnp.asarray(alphas, jnp.float32)
    n_a = alphas.shape[0]
    ps = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n_a, *x.shape)), p0)
    opts = jax.vmap(tx.init)(ps)

    def prep(rng):
        r1, r2 = jax.random.split(rng)
        z = jax.random.normal(r1, (bs, D))
        a_om = flow_actions(p_vf, z)
        cov_n = None if variant == "V0" else metric_cov(variant, p_vf, z, r2)
        return z, a_om, cov_n

    def loss(p, alpha, z, a_om, cov_n):
        a_th = actor.apply({"params": p}, jnp.zeros((bs, 1)), z)
        if cov_n is None:
            pen = jnp.mean((a_th - a_om) ** 2)
        else:
            pen = jnp.mean(C.mahalanobis_sq(a_th - a_om, cov_n) / D)
        q = q_fn(jnp.clip(a_th, -1, 1), a_star)
        lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
        return -lam * q.mean() + alpha * pen

    def one(p, opt, alpha, z, a_om, cov_n):
        g = jax.grad(loss)(p, alpha, z, a_om, cov_n)
        up, opt = tx.update(g, opt, p)
        return optax.apply_updates(p, up), opt

    def step(carry, rng):
        ps, opts = carry
        z, a_om, cov_n = prep(rng)
        ps, opts = jax.vmap(one, in_axes=(0, 0, 0, None, None, None))(ps, opts, alphas, z, a_om, cov_n)
        return (ps, opts), None

    run = jax.jit(lambda c, ks: jax.lax.scan(step, c, ks))
    (ps, _), _ = run((ps, opts), jax.random.split(key, steps))
    return [jax.tree_util.tree_map(lambda x: x[i], ps) for i in range(n_a)]


def kde_logdens(points, data, bw=0.03):
    d2 = ((points[:, None, :] - data[None, :, :]) ** 2).sum(-1)
    return jax.scipy.special.logsumexp(-d2 / (2 * bw ** 2), axis=1)


def support_threshold(data_sub):
    dens = np.asarray(jax.jit(kde_logdens)(jnp.asarray(data_sub), jnp.asarray(data_sub)))
    return float(np.quantile(dens, 0.05))


def measure(comps, data, lab, data_sub, thr, p_vf, p_actor, a_star, n=4000, seed=7):
    _, actor = nets()
    z = jax.random.normal(jax.random.PRNGKey(seed), (n, D))
    a_om = np.asarray(flow_actions(p_vf, z))
    a_th = np.asarray(jnp.clip(actor.apply({"params": p_actor}, jnp.zeros((n, 1)), z), -1, 1))
    ref = data[:5000]
    ref_lab = lab[:5000]
    nn = np.asarray(jnp.argmin(((jnp.asarray(a_om)[:, None, :] - jnp.asarray(ref)[None]) ** 2).sum(-1), axis=1))
    own = ref_lab[nn]
    delta = a_th - a_om
    out = dict()
    target = len(comps) - 1
    idx = own == target
    u, nvec = frame(comps[target], a_om[idx])
    out["B_frac"] = float(idx.mean())
    out["B_along"] = float(np.abs((delta[idx] * u).sum(1)).mean())
    out["B_across"] = float(np.abs((delta[idx] * nvec).sum(1)).mean())
    out["B_ratio"] = out["B_along"] / max(out["B_across"], 1e-9)
    q_th = np.asarray(q_fn(jnp.asarray(a_th), jnp.asarray(a_star)))
    out["q_actor"] = float(q_th.mean())
    out["q_actor_B"] = float(q_th[idx].mean())
    out["q_flow"] = float(np.asarray(q_fn(jnp.asarray(a_om), jnp.asarray(a_star))).mean())
    dens = np.asarray(jax.jit(kde_logdens)(jnp.asarray(a_th), jnp.asarray(data_sub)))
    out["support"] = float((dens >= thr).mean())
    out["dist"] = float(np.linalg.norm(delta, axis=1).mean())
    return out, a_om, a_th


def jacobian_diagnostic(p_vf, seed, n=256, r_grid=(0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)):
    z = jax.random.normal(jax.random.PRNGKey(seed + 55), (n, D))
    jac = jax.vmap(jax.jacfwd(lambda zz: flow_unclipped(p_vf, zz[None])[0]))(z)
    jjt = jac @ jnp.swapaxes(jac, -1, -2)
    jjt_n = C.normalize(jjt, eps=0.0)
    rows = []
    for r in r_grid:
        row = dict(r=r)
        for kk, shrink in ((16, True), (16, False), (2048, False)):
            eps_k = jax.random.normal(jax.random.PRNGKey(int(r * 1e4) + kk), (n, kk, D))
            acts = flow_unclipped(p_vf, z[:, None, :] + r * eps_k)
            cov = C.ledoit_wolf(acts)[0] if shrink else C.empirical_cov(acts)[0]
            raw = jnp.linalg.norm(cov / r ** 2 - jjt, axis=(-2, -1)) / jnp.linalg.norm(jjt, axis=(-2, -1))
            shp = jnp.linalg.norm(C.normalize(cov, eps=0.0) - jjt_n, axis=(-2, -1)) / jnp.linalg.norm(jjt_n, axis=(-2, -1))
            tag = f"K{kk}{'lw' if shrink else ''}"
            row[f"{tag}_raw_med"] = float(jnp.median(raw))
            row[f"{tag}_shape_med"] = float(jnp.median(shp))
        rows.append(row)
    return rows


def plot_variant(variant, alpha, panels, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 5.4))
    for ax, pan in zip(np.atleast_1d(axes), panels):
        g = np.linspace(-1, 1, 200)
        xx, yy = np.meshgrid(g, g)
        qq = Q_OFFSET - ((xx - pan["a_star"][0]) ** 2 + (yy - pan["a_star"][1]) ** 2)
        ax.contour(xx, yy, qq, levels=14, colors="0.75", linewidths=0.7)
        ax.scatter(*pan["data"][:1500].T, s=3, c="0.55", alpha=0.35, label="dataset")
        ax.scatter(*pan["a_om"][:600].T, s=5, c="tab:blue", alpha=0.5, label=r"flow $a_\omega$")
        ax.scatter(*pan["a_th"][:600].T, s=5, c="tab:red", alpha=0.6, label=r"actor $a_\theta$")
        for j in range(0, 600, 15):
            ax.annotate("", xy=pan["a_th"][j], xytext=pan["a_om"][j],
                        arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.5, alpha=0.6))
        ax.plot(*pan["a_star"], marker="*", ms=16, c="gold", mec="k", label=r"$\arg\max Q$")
        m = pan["metrics"]
        ax.set_title(f"{pan['layout']} | B along {m['B_along']:.3f} across {m['B_across']:.3f}\n"
                     f"Q {m['q_actor']:.3f}  support {m['support']:.2f}", fontsize=9)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.legend(loc="lower left", fontsize=7)
    fig.suptitle(f"{variant}  (alpha = {alpha})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_jacobian(diag, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for lay, rows in diag.items():
        rs = [r["r"] for r in rows]
        for ax, kind in zip(axes, ("raw", "shape")):
            ax.plot(rs, [r[f"K2048_{kind}_med"] for r in rows], marker="o", label=f"{lay}, K=2048")
            ax.plot(rs, [r[f"K16lw_{kind}_med"] for r in rows], marker="x", ls="dashed", label=f"{lay}, K=16 + LW")
    axes[0].set_title(r"$\|\Sigma_{loc}/r^2 - JJ^T\|_F / \|JJ^T\|_F$ (median)")
    axes[1].set_title(r"same, after trace normalisation (what training uses)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("r")
        ax.axhline(0.25, c="k", lw=0.6)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main(out_dir="kalman_metric/results/toy", alphas=(0.3, 1.0, 3.0), fig_alpha=1.0, seeds=(0, 1, 2)):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    panels = {v: [] for v in VARIANTS}
    diag = dict()
    t0 = time.time()
    for lay in LAYOUTS:
        comps, a_star = layout(lay)
        for seed in seeds:
            rs = np.random.RandomState(seed)
            data, lab = sample_data(comps, 20000, rs)
            data_sub = data[rs.choice(len(data), 4000, replace=False)]
            thr = support_threshold(data_sub)
            p_vf, fl = train_flow(data, seed)
            if seed == seeds[0]:
                diag[lay] = jacobian_diagnostic(p_vf, seed)
            print(f"[{time.time() - t0:6.0f}s] {lay} seed {seed}: flow loss {fl:.3f}", flush=True)
            for variant in VARIANTS:
                ps = train_actor(variant, p_vf, a_star, alphas, seed)
                for alpha, p in zip(alphas, ps):
                    met, a_om, a_th = measure(comps, data, lab, data_sub, thr, p_vf, p, a_star)
                    rows.append(dict(layout=lay, seed=seed, variant=variant, alpha=alpha, **met))
                    if seed == seeds[0] and alpha == fig_alpha:
                        panels[variant].append(dict(layout=lay, data=data, a_om=a_om, a_th=a_th,
                                                    a_star=a_star, metrics=met))
                    print(f"[{time.time() - t0:6.0f}s]   {variant:8s} a{alpha:<4g} along {met['B_along']:.3f} "
                          f"across {met['B_across']:.3f} q {met['q_actor']:.3f} qB {met['q_actor_B']:.3f} "
                          f"supp {met['support']:.3f}", flush=True)
    for variant, pans in panels.items():
        plot_variant(variant, fig_alpha, pans, out / f"toy_{variant}.png")
    plot_jacobian(diag, out / "jacobian_check.png")
    (out / "toy_metrics.json").write_text(json.dumps(rows, indent=1))
    (out / "jacobian_check.json").write_text(json.dumps(diag, indent=1))
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:])
    seeds = tuple(int(s) for s in kw.get("seeds", "0,1,2").split(","))
    main(out_dir=kw.get("out", "kalman_metric/results/toy"), seeds=seeds)
