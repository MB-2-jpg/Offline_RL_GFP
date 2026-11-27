r"""What the temperature does to the filter, computed exactly, without training.

Everything the guidance weight does is a function of the dimensionless logit
u = l*dQ/eta.  So one forward pass through a trained (or partly trained) agent,
giving the per-sample values of l*dQ on a batch, is enough to compute the effect
of *any* eta exactly -- no retraining, no sweep.  `EtaGFPAgent.guidance_probe`
produces that sample; this module turns it into numbers.

Definitions used throughout (B = batch size):

    g_i         = sigmoid(l*dQ_i / eta)              the weight, paper Eq. 10
    mass        = E[g]                               mean weight; the VaBC loss
                                                     is scaled by this on average
    sharpness   = E|2g - 1| in [0,1]                 0 = no filtering (all 1/2),
                                                     1 = a hard 0/1 mask
    ess         = (sum g)^2 / (B * sum g^2) in (0,1] fraction of the batch the
                                                     weighted loss effectively
                                                     averages over
    winrate     = P(dQ > 0)                          how often a dataset action
                                                     beats the actor's proposal;
                                                     a statistic of pi_theta
                                                     that eta cannot change

and the two exact limits that bound what any eta can do:

    eta -> 0    g -> 1{dQ>0},  mass -> winrate,  ess -> winrate,  sharpness -> 1
    eta -> inf  g -> 1/2,      mass -> 1/2,      ess -> 1,        sharpness -> 0

`float32_zeros` exists because the second limit is the harmless one: at the
cold end the weights do not merely become a mask, they *underflow*.  Once
l*dQ/eta < -104 the weight is exactly 0.0 in float32 and the corresponding
sample contributes no gradient at all, so the paper's remark that
"since g_eta in (0,1), VaBC avoids degeneracy" holds in exact arithmetic but
not in the arithmetic the code runs in.
"""

from __future__ import annotations

import numpy as np

#: below this logit, float32 sigmoid underflows to exactly 0.0.
FLOAT32_UNDERFLOW_LOGIT = -104.0


def sigmoid(x, dtype=np.float32):
    """Numerically careful sigmoid, in the dtype the training code uses."""
    x = np.asarray(x, dtype=dtype)
    out = np.empty_like(x)
    pos = x >= 0
    with np.errstate(over="ignore", under="ignore"):
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ex = np.exp(x[~pos])
        out[~pos] = ex / (1.0 + ex)
    return out


def guidance_weights(lam_dq, eta, dtype=np.float32):
    """g = sigmoid(l*dQ/eta), the sigmoid form of the authors' Eq. 10."""
    lam_dq = np.asarray(lam_dq, dtype=dtype)
    eta = np.asarray(eta, dtype=dtype)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return sigmoid(lam_dq / eta, dtype=dtype)


def guidance_weights_logsumexp(q_data, q_ref, lam, eta, dtype=np.float32):
    """The authors' literal two-way-softmax form, for cross-checking.

    `exp(a - logsumexp([a, b]))` with a = l/eta * Q(s,a), b = l/eta * Q(s,a_pi).
    Mathematically identical to `guidance_weights`; kept so the identity can be
    verified on real numbers rather than asserted.
    """
    scale = np.asarray(lam / eta, dtype=dtype)
    a = scale * np.asarray(q_data, dtype=dtype)
    b = scale * np.asarray(q_ref, dtype=dtype)
    m = np.maximum(a, b)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lse = m + np.log(np.exp(a - m) + np.exp(b - m))
        return np.exp(a - lse).astype(dtype)


def filter_stats(lam_dq, eta, dtype=np.float32):
    """Every diagnostic of the filter at temperature `eta`, on one sample."""
    lam_dq = np.asarray(lam_dq, dtype=dtype)
    g = guidance_weights(lam_dq, eta, dtype=dtype)
    b = g.size
    sum_g, sum_g2 = float(g.sum()), float((g.astype(np.float64) ** 2).sum())
    logit = lam_dq.astype(np.float64) / float(eta) if eta > 0 else np.full(b, np.inf)
    return dict(
        eta=float(eta),
        mass=float(g.mean()),
        sharpness=float(np.abs(2.0 * g - 1.0).mean()),
        ess=(sum_g**2 / (b * sum_g2)) if sum_g2 > 0 else 0.0,
        winrate=float((lam_dq > 0).mean()),
        logit_abs=float(np.abs(logit).mean()),
        spread=float(np.abs(lam_dq).mean()),
        frac_above_01=float((g > 0.01).mean()),
        frac_above_25=float((g > 0.25).mean()),
        frac_above_50=float((g > 0.50).mean()),
        frac_above_75=float((g > 0.75).mean()),
        float32_zeros=float((g == 0.0).mean()),
        gradient_fraction=float((g > 0.0).mean()),
    )


def sweep_eta(lam_dq, etas, dtype=np.float32):
    """`filter_stats` over a grid of temperatures, as a tidy DataFrame."""
    import pandas as pd

    return pd.DataFrame([filter_stats(lam_dq, e, dtype=dtype) for e in etas])


def reachable_mass(lam_dq):
    """The interval the mean weight E[g] can be driven to by *any* eta.

    Returns `(winrate, 0.5)` ordered as `(cold_limit, hot_limit)`.  A target
    outside the interval between them is unreachable: this is what
    `EtaConfig(mode="relative_mass")` places its setpoint inside of.
    """
    p = float((np.asarray(lam_dq) > 0).mean())
    return (p, 0.5)


def solve_eta(lam_dq, target, stat="sharpness", bracket=(1e-12, 1e6), tol=1e-4):
    """The eta whose `stat` equals `target`, by bisection; None if unreachable.

    `stat` is any monotone key of `filter_stats`: "sharpness" and "logit_abs"
    decrease with eta, "mass" and "ess" increase with it when
    winrate < 1/2.  Monotonicity is checked on the bracket, so an unreachable
    target reports itself instead of returning a bound.
    """
    lo, hi = bracket
    f_lo = filter_stats(lam_dq, lo)[stat]
    f_hi = filter_stats(lam_dq, hi)[stat]
    if (target - f_lo) * (target - f_hi) > 0:
        return None  # outside the reachable range
    for _ in range(200):
        mid = float(np.sqrt(lo * hi))  # bisect in log space: eta spans decades
        f_mid = filter_stats(lam_dq, mid)[stat]
        if abs(f_mid - target) < tol:
            return mid
        if (f_mid - target) * (f_lo - target) > 0:
            lo, f_lo = mid, f_mid
        else:
            hi, f_hi = mid, f_mid
    return float(np.sqrt(lo * hi))


# ---------------------------------------------------------------------------
# the schedules themselves, traced without training
# ---------------------------------------------------------------------------
def schedule_trace(eta_cfg, total_steps, n_points=2000):
    """eta(n) over a whole run for the f(step) families.

    Calls the same `eta.eta_for_step` the training loop calls, with a state
    whose only non-trivial field is the step counter, so what is plotted is the
    code that runs rather than a restatement of it.  Adaptive modes have no
    meaningful trace here (their eta depends on measurements): for those this
    returns the nominal eta with the oscillation and warmup applied.
    """
    from . import eta as eta_mod

    steps = np.unique(
        np.linspace(0, max(total_steps - 1, 1), n_points).astype(np.int64)
    )
    state0 = eta_mod.EtaState.create(eta_cfg)
    etas = [
        float(
            eta_mod.eta_for_step(
                eta_cfg, state0.replace(step=int(s)), int(total_steps)
            )
        )
        for s in steps
    ]
    return steps, np.asarray(etas)


def simulate_controller(
    eta_cfg,
    lam_dq_sampler,
    steps=2000,
    total_steps=None,
    seed=0,
):
    """Run a closed-loop temperature against a given l*dQ process.

    This drives the *real* controller (`eta.eta_for_step` and
    `eta.update_eta_state`) with synthetic advantages, which separates two
    questions that a training run conflates: does the controller reach and hold
    its target, and does holding that target help learning.  Only the first is
    answered here, and it costs nothing.

    Args:
        eta_cfg: the `EtaConfig` to drive.
        lam_dq_sampler: `f(step, rng) -> array` of l*dQ values for that step.
            Pass a drifting one to imitate a critic whose advantage spread grows
            during training.
        steps: how many controller steps to run.
        total_steps: horizon the schedule should assume (default `steps`).

    Returns a DataFrame with the commanded eta and the realised statistics.
    """
    import jax
    import pandas as pd

    from . import eta as eta_mod

    total_steps = steps if total_steps is None else total_steps
    rng = np.random.default_rng(seed)
    state = eta_mod.EtaState.create(eta_cfg)
    # jit the two pure functions, exactly as the training step does: eagerly
    # dispatching twenty small ops per step makes a long simulation pointlessly
    # slow, and the code under test is the same either way.
    eta_of = jax.jit(eta_mod.eta_for_step, static_argnums=(0, 2))
    fold_in = jax.jit(eta_mod.update_eta_state, static_argnums=0)
    rows = []
    for n in range(steps):
        eta = float(eta_of(eta_cfg, state, total_steps))
        lam_dq = np.asarray(lam_dq_sampler(n, rng), dtype=np.float32)
        stats = filter_stats(lam_dq, max(eta, 1e-30))
        rows.append(dict(step=n, eta=eta, **{k: stats[k] for k in
                   ("mass", "sharpness", "ess", "winrate", "spread", "logit_abs")}))
        jnp_stats = {
            k: np.float32(v)
            for k, v in stats.items()
            if k in ("spread", "sharpness", "ess", "mass", "winrate")
        }
        # the policy-statistic modes need their own inputs; feed the ones a
        # synthetic process can supply.
        jnp_stats["gap"] = np.float32(stats["spread"])
        jnp_stats["dispersion"] = np.float32(stats["spread"])
        state = fold_in(eta_cfg, state, jnp_stats)
    return pd.DataFrame(rows)
