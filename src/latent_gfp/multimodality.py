r"""Does a dataset contain states where two different actions were taken,
and their average was not?

Flow matching (and any regression toward a mean) is at risk exactly there: if
a1 and a2 are both good in state s, the learned velocity field averages the
straight paths toward a1 and toward a2, and part of the mass lands near
(a1 + a2) / 2 -- an action nobody took, which can be a bad one (between two
buttons; into the wall between two corridors).

Measurement, per anchor state s:

1. the k nearest states to s in the dataset, *one per other episode*:
   neighbours from s's own episode are the same behaviour a few steps later,
   and several consecutive steps of one other episode are one behaviour
   counted several times; either would distort what "what was done here" means;
2. their k actions: an empirical sample of "what was done here";
3. for every pair of those actions that is far apart (distance above the
   median pair distance), the **midpoint emptiness**

       h(i, j) = min_l ||(a_i + a_j)/2 - a_l||  /  (||a_i - a_j|| / 2),

   0 when some action was taken at the midpoint, 1 when the midpoint is as far
   from every action as the two actions are from it;
4. the same statistic for k Gaussian samples with the same mean and covariance
   (a unimodal cloud of the same size and shape).

The **excess emptiness** (data minus its matched Gaussian) is the dataset's
score: ~0 for unimodal action clouds, large when actions at a state form
separated groups with an empty middle. It is computed per anchor, so the
fraction of anchors with a large excess says how *often* the problem occurs.
"""

from __future__ import annotations

import numpy as np


def episode_ids_from_terminals(terminals):
    """OGBench marks the last step of each episode with terminals == 1."""
    t = np.asarray(terminals).astype(bool)
    return np.concatenate([[0], np.cumsum(t[:-1])]).astype(np.int64)


def episode_ids_from_lengths(lengths):
    return np.repeat(np.arange(len(lengths)), np.asarray(lengths)).astype(np.int64)


def neighbour_actions(obs, actions, episode, n_anchor=1500, k=16, pool=200_000,
                      seed=0, chunk=64):
    """The k nearest other-episode neighbours of n_anchor random states.

    Returns `(A, rel_radius, anchor_obs, anchor_act)`: A has shape (n_anchor, k, action_dim),
    rel_radius is each anchor's median neighbour distance divided by the
    median distance between two random states (how *local* the neighbourhood
    is: well below 1 means the neighbours really are similar states).
    """
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)
    n = len(obs)
    idx = rng.choice(n, size=min(pool, n), replace=False)
    X = np.asarray(obs[idx], np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd                                  # every feature counts equally
    E = np.asarray(episode[idx])
    Ad = np.asarray(actions[idx], np.float32)
    anchors = rng.choice(len(idx), size=min(n_anchor, len(idx)), replace=False)

    Xj, Ej = jnp.asarray(X), jnp.asarray(E)
    sq = jnp.sum(Xj ** 2, axis=1)

    @jax.jit
    def knn(q, qe):
        d = jnp.sum(q ** 2, 1)[:, None] + sq[None] - 2.0 * q @ Xj.T
        d = jnp.where(Ej[None] == qe[:, None], jnp.inf, d)     # other episodes only
        neg, ind = jax.lax.top_k(-d, n_cand)
        return jnp.sqrt(jnp.maximum(-neg, 0.0)), ind

    n_cand = min(len(idx), 64 * k)
    D, I, keep = [], [], []
    for s in range(0, len(anchors), chunk):
        a = anchors[s:s + chunk]
        dd, ii = (np.asarray(x) for x in knn(Xj[a], Ej[a]))
        for drow, irow in zip(dd, ii):          # nearest state of each other episode
            _, first = np.unique(E[irow], return_index=True)
            first = np.sort(first)[:k]
            ok = len(first) == k
            keep.append(ok)
            pad = np.resize(first, k)
            D.append(drow[pad]); I.append(irow[pad])
    D, I, keep = np.array(D), np.array(I), np.array(keep)
    anchors = anchors[keep]
    D, I = D[keep], I[keep]
    r = rng.choice(len(idx), size=(4000, 2))
    typical = np.median(np.linalg.norm(X[r[:, 0]] - X[r[:, 1]], axis=1))
    return (Ad[I], np.median(D, axis=1) / typical, np.asarray(obs[idx[anchors]], np.float32),
            Ad[anchors])


def midpoint_emptiness(A):
    """Per anchor: mean emptiness over its far-apart action pairs. A: (N, k, d)."""
    N, k, _ = A.shape
    iu, ju = np.triu_indices(k, 1)
    out = np.empty(N)
    for n in range(N):
        a = A[n]
        dij = np.linalg.norm(a[iu] - a[ju], axis=1)
        far = dij >= np.median(dij)
        if not far.any() or dij[far].max() < 1e-8:
            out[n] = 0.0
            continue
        mid = 0.5 * (a[iu][far] + a[ju][far])
        h = np.min(np.linalg.norm(mid[:, None] - a[None], axis=2), axis=1)
        out[n] = float(np.mean(h / np.maximum(dij[far] / 2, 1e-8)))
    return out


def matched_gaussian(A, seed=0):
    """k Gaussian samples per anchor with the anchor's own mean and covariance."""
    rng = np.random.default_rng(seed)
    N, k, d = A.shape
    G = np.empty_like(A)
    for n in range(N):
        a = A[n]
        cov = np.cov(a.T) + 1e-6 * np.eye(d)
        G[n] = rng.multivariate_normal(a.mean(0), cov, size=k)
    return G


def survey(name, obs, actions, episode, **kw):
    """The dataset's score, and its per-anchor distribution."""
    A, rel, anchor_obs, anchor_act = neighbour_actions(obs, actions, episode, **kw)
    e_data = midpoint_emptiness(A)
    e_gauss = midpoint_emptiness(matched_gaussian(A))
    excess = e_data - e_gauss
    return dict(
        dataset=name, n_transitions=len(obs), obs_dim=obs.shape[1],
        action_dim=actions.shape[1],
        neighbour_radius=float(np.median(rel)),     # << 1: neighbours are similar states
        emptiness_data=float(e_data.mean()),
        emptiness_gaussian=float(e_gauss.mean()),
        excess_emptiness=float(excess.mean()),
        frac_anchors_multimodal=float(np.mean(excess > 0.25)),
        _excess=excess, _A=A, _obs=anchor_obs, _act=anchor_act, _rel=rel,
    )


def load_for_survey(name):
    """(obs, actions, episode ids) of an authors' dataset, from local caches."""
    if name.startswith("D4RL/") or name.startswith("mujoco/"):
        from gfp_eta.data import load_minari

        tr, _, _ = load_minari(name)
        return tr["observations"], tr["actions"], episode_ids_from_lengths(tr["episode_lengths"])
    import os

    path = os.path.expanduser(f"~/.ogbench/data/{name}.npz")
    with np.load(path) as z:
        return z["observations"], z["actions"], episode_ids_from_terminals(z["terminals"])


def balanced_bimodality(A, min_frac=0.25, min_sep=3.0, seed=0):
    """Per anchor: does a 2-means split give two real groups?

    Two clusters, the smaller holding at least `min_frac` of the actions, whose
    centres are at least `min_sep` within-cluster RMS radii apart: two groups of
    demonstrations with an empty middle, rather than one cloud with a stray
    action. Returns (is_bimodal, separation, smaller_fraction, labels).
    """
    from sklearn.cluster import KMeans

    flags, seps, fracs, labs = [], [], [], []
    for a in A:
        km = KMeans(2, n_init=4, random_state=seed).fit(a)
        lab = km.labels_
        f = min(lab.mean(), 1 - lab.mean())
        c = km.cluster_centers_
        w = np.sqrt(np.mean([np.sum((a[lab == j] - c[j]) ** 2, 1).mean() for j in (0, 1)]))
        sep = np.linalg.norm(c[0] - c[1]) / (w + 1e-8)
        flags.append(f >= min_frac and sep >= min_sep)
        seps.append(sep); fracs.append(f); labs.append(lab)
    return np.array(flags), np.array(seps), np.array(fracs), np.array(labs)


def bimodality_report(survey_result, max_rel=0.35, max_anchors=800, seed=0):
    """Balanced bimodality at anchors whose neighbours are genuinely similar,
    against a unimodal Gaussian cloud of the same mean and covariance."""
    rel, A = survey_result["_rel"], survey_result["_A"]
    m = np.where(rel < max_rel)[0][:max_anchors]
    if len(m) < 30:
        return dict(tight_anchors=int(len(m))), m, None
    flags, seps, fracs, labs = balanced_bimodality(A[m], seed=seed)
    gflags, *_ = balanced_bimodality(matched_gaussian(A[m], seed=seed), seed=seed)
    return (dict(tight_anchors=int(len(m)), frac_balanced_bimodal=float(flags.mean()),
                 matched_gaussian=float(gflags.mean())),
            m[flags], labs[flags])
