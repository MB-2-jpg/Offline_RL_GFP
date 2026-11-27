#!/usr/bin/env python3
"""Correctness checks for the temperature extension.  No GPU, no datasets.

What is being defended here, in order:

1. `EtaGFPAgent` with a constant eta is the authors' `GFPAgent`.  Not "close
   to": the same parameters, bit for bit, after a sequence of update steps,
   through both the plain and the fused code paths.  If that holds, every
   difference measured later is caused by the temperature and nothing else.
2. eta == 0 reproduces unweighted flow matching (the paper's FQL baseline).
3. The sigmoid identity g = sigmoid(l*dQ/eta) is the authors' two-way softmax.
4. The transcribed defaults still match the authors' YAML, and every row of
   their hyperparameter CSV is retrievable.
5. The fast Minari flattener produces exactly what the authors' loop produces.
6. The schedules do what their docstrings say (endpoints, period, amplitude,
   decay, warmup, flow-time normalisation).
7. The closed-loop temperatures reach their targets, and say so when they
   cannot.

Run: python scripts/selftest.py
"""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp

from gfp_eta import config as C
from gfp_eta import eta as eta_mod
from gfp_eta import filter as filt
from gfp_eta.agent import EtaGFPAgent
from gfp_eta.eta import EtaConfig, EtaState
from gfp_eta.upstream import GFPAgent

PASS, FAIL = 0, 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ok   {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL {name}" + (f"  ({detail})" if detail else ""))


def close(a, b, rtol=1e-6, atol=1e-8):
    return bool(np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol))


# ---------------------------------------------------------------------------
TINY_CFG = dict(
    C.AGENT_DEFAULTS,
    batch_size=32,
    actor_hidden_dims=[32, 32],
    value_hidden_dims=[32, 32],
    alpha=1.0,
    eta_temperature=1e-3,
)


def synthetic_batches(n=6, b=32, ob=5, ac=3, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(
            dict(
                observations=jnp.asarray(rng.standard_normal((b, ob)), jnp.float32),
                actions=jnp.asarray(
                    np.clip(rng.standard_normal((b, ac)), -0.999, 0.999), jnp.float32
                ),
                next_observations=jnp.asarray(
                    rng.standard_normal((b, ob)), jnp.float32
                ),
                rewards=jnp.asarray(rng.standard_normal(b), jnp.float32),
                masks=jnp.asarray((rng.random(b) > 0.1).astype(np.float32)),
            )
        )
    return out


def tree_equal(a, b):
    la = jax.tree_util.tree_leaves(a)
    lb = jax.tree_util.tree_leaves(b)
    if len(la) != len(lb):
        return False, np.inf
    diff = max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(la, lb))
    return all(bool(jnp.all(x == y)) for x, y in zip(la, lb)), diff


# ---------------------------------------------------------------------------
print("\n1. the extension is the authors' agent when eta is constant")
batches = synthetic_batches()
ex_o, ex_a = batches[0]["observations"], batches[0]["actions"]
for eta_value in (1e-1, 1e-3, 1e-6):
    up = GFPAgent.create(0, ex_o, ex_a, dict(TINY_CFG, eta_temperature=eta_value))
    ours = EtaGFPAgent.create(
        0, ex_o, ex_a, dict(TINY_CFG), EtaConfig(mode="constant", eta=eta_value)
    )
    infos = []
    for b in batches:
        up, iu = up.update(b)
        ours, io = ours.update(b)
        infos.append((iu, io))
    exact, diff = tree_equal(up.network.params, ours.network.params)
    check(
        f"params identical after {len(batches)} steps, eta={eta_value:g}",
        exact,
        f"max|diff|={diff:.1e}",
    )
    check(
        f"guidance identical, eta={eta_value:g}",
        all(
            float(iu["actor/guidance"]) == float(io["actor/guidance"])
            for iu, io in infos
        ),
    )

# the fused path, which is the one the sweeps use
ds_rng = np.random.default_rng(3)
dataset = {
    "observations": jnp.asarray(ds_rng.standard_normal((512, 5)), jnp.float32),
    "actions": jnp.asarray(
        np.clip(ds_rng.standard_normal((512, 3)), -0.999, 0.999), jnp.float32
    ),
    "next_observations": jnp.asarray(ds_rng.standard_normal((512, 5)), jnp.float32),
    "rewards": jnp.asarray(ds_rng.standard_normal(512), jnp.float32),
    "masks": jnp.asarray((ds_rng.random(512) > 0.1).astype(np.float32)),
}
up = GFPAgent.create(1, ex_o, ex_a, dict(TINY_CFG))
ours = EtaGFPAgent.create(1, ex_o, ex_a, dict(TINY_CFG), EtaConfig(mode="constant"))
for _ in range(3):
    up, _ = up.multi_sample_and_update(4, dataset, 512, 32)
    ours, _ = ours.multi_sample_and_update(4, dataset, 512, 32)
exact, diff = tree_equal(up.network.params, ours.network.params)
check("fused multi_sample_and_update identical", exact, f"max|diff|={diff:.1e}")

print("\n2. eta == 0 is unweighted flow matching (the paper's FQL reduction)")
off = EtaGFPAgent.create(
    2, ex_o, ex_a, dict(TINY_CFG), EtaConfig(mode="constant", eta=0.0)
)
check("guidance_enabled is False", not off.eta_cfg.guidance_enabled)
_, info_off = off.update(batches[0])
check("no guidance metrics are logged", "actor/guidance" not in info_off)
check("eta used is exactly 0", float(info_off["eta/eta"]) == 0.0)
# the VaBC term must equal the plain flow-matching loss, i.e. mean(flow_error)
# eta_max would otherwise clip this; the point is the g -> 1/2 limit.
hot = EtaGFPAgent.create(
    2, ex_o, ex_a, dict(TINY_CFG), EtaConfig(mode="constant", eta=1e12, eta_max=1e12)
)
_, info_hot = hot.update(batches[0])
_, info_zero = EtaGFPAgent.create(
    2, ex_o, ex_a, dict(TINY_CFG), EtaConfig(mode="constant", eta=0.0)
).update(batches[0])
check(
    "eta -> inf gives half the unweighted loss (g -> 1/2)",
    close(
        float(info_hot["actor/VaBC_loss"]),
        0.5 * float(info_zero["actor/VaBC_loss"]),
        rtol=1e-4,
    ),
    f"{float(info_hot['actor/VaBC_loss']):.6f} vs "
    f"{0.5*float(info_zero['actor/VaBC_loss']):.6f}",
)

print("\n3. the sigmoid identity")
rng = np.random.default_rng(0)
q_data = rng.standard_normal(4096) * 3.0 + 10.0
q_ref = rng.standard_normal(4096) * 3.0 + 10.0
lam = 1.0 / np.abs(q_ref).mean()
for eta_value in (1e-1, 1e-2, 1e-3):
    g_sig = filt.guidance_weights(lam * (q_data - q_ref), eta_value, dtype=np.float64)
    g_lse = filt.guidance_weights_logsumexp(
        q_data, q_ref, lam, eta_value, dtype=np.float64
    )
    check(
        f"sigmoid(l*dQ/eta) == authors' softmax form, eta={eta_value:g}",
        close(g_sig, g_lse, rtol=0, atol=1e-12),
        f"max|diff|={np.abs(g_sig-g_lse).max():.1e}",
    )
lam_dq = lam * (q_data - q_ref)
p, hot_limit = filt.reachable_mass(lam_dq)
check(
    "eta -> 0: mean weight -> winrate",
    close(filt.filter_stats(lam_dq, 1e-12)["mass"], p, rtol=1e-6),
    f"p={p:.4f}",
)
check(
    "eta -> inf: mean weight -> 1/2",
    close(filt.filter_stats(lam_dq, 1e6)["mass"], hot_limit, rtol=1e-4),
)
check(
    "float32 underflows to exactly 0 at a cold enough eta",
    filt.filter_stats(lam_dq, 1e-9)["float32_zeros"] > 0.1,
    f"{filt.filter_stats(lam_dq, 1e-9)['float32_zeros']:.1%} of weights are 0.0",
)
target = 0.5
solved = filt.solve_eta(lam_dq, target, "sharpness")
check(
    "solve_eta round-trips on sharpness",
    solved is not None
    and close(filt.filter_stats(lam_dq, solved)["sharpness"], target, atol=1e-3),
    f"eta={solved:.3e}" if solved else "unreachable",
)
check(
    "an unreachable target reports itself",
    filt.solve_eta(lam_dq, 1.5, "sharpness") is None,
)

print("\n4. the configuration is the authors'")
try:
    from omegaconf import OmegaConf

    main_yaml = OmegaConf.load(C.UPSTREAM_DIR / "config" / "main.yaml")
    gfp_yaml = OmegaConf.load(C.UPSTREAM_DIR / "config" / "agent" / "gfp.yaml")
    merged = dict(OmegaConf.to_container(main_yaml.agent, resolve=False))
    merged.update(OmegaConf.to_container(gfp_yaml, resolve=False))
    mismatch = {}
    for k, v in merged.items():
        if k in ("agent_name",):
            continue
        ours_v = C.AGENT_DEFAULTS.get(k, "<<missing>>")
        if isinstance(v, (list, tuple)):
            same = list(v) == list(ours_v)
        elif isinstance(v, float) or isinstance(ours_v, float):
            same = ours_v is not None and v is not None and close(v, ours_v)
            same = same or (v is None and ours_v is None)
        else:
            same = v == ours_v
        if not same:
            mismatch[k] = (v, ours_v)
    check("AGENT_DEFAULTS matches upstream YAML", not mismatch, str(mismatch))
except ImportError:
    print("  skip AGENT_DEFAULTS vs YAML (omegaconf not installed)")

rows = C.all_published_hyperparams()
check("the authors' CSV has 64 task groups", len(rows) == 64, f"{len(rows)} rows")
unmatched = [r["env_name"] for r in rows if C.published_hyperparams(r["env_name"]) is None]
check("every CSV row is retrievable by name", not unmatched, str(unmatched[:3]))
check(
    "published eta for the three studied datasets",
    [C.paper_eta(d) for d in C.DEFAULT_DATASETS] == [1e-3, 1e-6, 1e-1],
    str([C.paper_eta(d) for d in C.DEFAULT_DATASETS]),
)

print("\n5. the fast Minari flattener equals the authors' loop")
from gfp_eta.data import convert_episodes_to_transitions
from gfp_eta.upstream import minari_utils


class _Ep:
    def __init__(self, n, d_ob=4, d_ac=2, seed=0):
        r = np.random.default_rng(seed)
        self.observations = r.standard_normal((n + 1, d_ob)).astype(np.float32)
        self.actions = r.standard_normal((n, d_ac)).astype(np.float32)
        self.rewards = r.standard_normal(n).astype(np.float32)
        self.terminations = np.zeros(n, bool)
        self.terminations[-1] = seed % 2 == 0


eps = [_Ep(n, seed=i) for i, n in enumerate((7, 3, 11))]
ours_t = convert_episodes_to_transitions(eps)
theirs_t = minari_utils.convert_episodes_to_transitions(eps)
for key in ("observations", "next_observations", "actions", "rewards", "masks"):
    check(
        f"flattener agrees on {key}",
        close(ours_t[key], theirs_t[key], rtol=0, atol=0),
    )
check(
    "episode stats are recovered",
    list(ours_t["episode_lengths"]) == [7, 3, 11],
)

print("\n6. the schedules")
cfg = EtaConfig(mode="anneal", eta_start=1e-1, eta_end=1e-5)
steps, etas = filt.schedule_trace(cfg, 1000)
check("anneal starts at eta_start", close(etas[0], 1e-1, rtol=1e-5))
check("anneal ends at eta_end", close(etas[-1], 1e-5, rtol=1e-2))
check(
    "anneal is geometric (log-linear in the step)",
    close(np.corrcoef(steps, np.log(etas))[0, 1], -1.0, rtol=1e-4),
    "eta decreases, so the correlation is -1",
)

cfg = EtaConfig(mode="oscillate", eta=1e-3, osc_amplitude=1.0, osc_period=100)
steps, etas = filt.schedule_trace(cfg, 1000, n_points=1000)
check(
    "oscillation stays inside eta * 10^+-A",
    etas.max() <= 1e-3 * 10**1.0 * 1.001 and etas.min() >= 1e-3 / 10**1.0 * 0.999,
    f"[{etas.min():.2e}, {etas.max():.2e}]",
)
check(
    "oscillation spans the full amplitude",
    etas.max() > 1e-3 * 9 and etas.min() < 1e-3 / 9,
)
check(
    "geometric mean of the oscillation is the base eta",
    close(np.exp(np.mean(np.log(etas))), 1e-3, rtol=5e-2),
    f"{np.exp(np.mean(np.log(etas))):.3e}",
)
for shape, expect_hot_start in (("restart", True), ("triangle", True)):
    c = EtaConfig(
        mode="oscillate", eta=1e-3, osc_amplitude=1.0, osc_period=100,
        osc_shape=shape,
    )
    _, e = filt.schedule_trace(c, 1000, n_points=1000)
    check(
        f"{shape} starts hot",
        (e[0] > 1e-3) == expect_hot_start,
        f"eta(0)={e[0]:.2e}",
    )
c = EtaConfig(
    mode="oscillate", eta=1e-3, osc_amplitude=1.0, osc_period=100, osc_decay=1.0
)
_, e = filt.schedule_trace(c, 1000, n_points=1000)
first, last = e[:100], e[-100:]
check(
    "osc_decay shrinks the swing to nothing",
    (np.log10(first.max() / first.min()) > 1.5)
    and (np.log10(last.max() / last.min()) < 0.2),
    f"first {np.log10(first.max()/first.min()):.2f} dec, "
    f"last {np.log10(last.max()/last.min()):.2f} dec",
)
c = EtaConfig(mode="constant", eta=1e-3, warmup_steps=50, eta_warmup=1.0)
s0 = EtaState.create(c)
check(
    "warmup holds eta_warmup then releases",
    close(float(eta_mod.eta_for_step(c, s0.replace(step=10), 1000)), 1.0)
    and close(float(eta_mod.eta_for_step(c, s0.replace(step=60), 1000)), 1e-3),
)
c = EtaConfig(mode="constant", eta=1e-3, flow_time_power=1.0)
t = jnp.asarray([[0.25], [0.5], [0.75]])
scale = eta_mod.flow_time_scale(c, t)[:, 0]
check(
    "flow-time modulation is normalised at t=1/2",
    close(float(scale[1]), 1.0) and float(scale[0]) < 1.0 < float(scale[2]),
    f"{np.asarray(scale)}",
)
check(
    "constant mode ignores flow time by default",
    close(
        np.asarray(eta_mod.flow_time_scale(EtaConfig(), t)),
        np.ones((3, 1)),
    ),
)

print("\n7. the closed-loop temperatures reach their targets")


def sampler(scale=0.02, bias=-0.3, n=1024):
    """l*dQ with a given spread and asymmetry; `bias` < 0 => the actor wins."""

    def f(step, rng):
        return (rng.standard_normal(n) + bias) * scale

    return f


for target in (1.0, 4.0):
    cfg = EtaConfig(mode="spread", target_logit=target, ema_decay=0.9)
    df = filt.simulate_controller(cfg, sampler(), steps=400)
    got = df.logit_abs.iloc[-50:].mean()
    check(
        f"spread holds E|u| = {target:g}",
        close(got, target, rtol=0.12),
        f"measured {got:.2f}",
    )

for target in (0.3, 0.8):
    cfg = EtaConfig(
        mode="target_sharpness", target_sharpness=target, control_gain=2.0,
        ema_decay=0.9,
    )
    df = filt.simulate_controller(cfg, sampler(), steps=3000)
    got = df.sharpness.iloc[-100:].mean()
    check(
        f"target_sharpness holds E|2g-1| = {target:g}",
        close(got, target, rtol=0.1),
        f"measured {got:.3f}",
    )

cfg = EtaConfig(mode="target_ess", target_ess=0.8, control_gain=2.0, ema_decay=0.9)
df = filt.simulate_controller(cfg, sampler(), steps=3000)
check(
    "target_ess holds a reachable ESS",
    close(df.ess.iloc[-100:].mean(), 0.8, rtol=0.1),
    f"measured {df.ess.iloc[-100:].mean():.3f}",
)
cfg = EtaConfig(mode="target_ess", target_ess=0.05, control_gain=2.0, ema_decay=0.9)
df = filt.simulate_controller(cfg, sampler(), steps=2000)
check(
    "an unreachable ESS target saturates at eta_min instead of diverging",
    df.eta.iloc[-1] <= cfg.eta_min * 1.001 and df.ess.iloc[-1] > 0.05,
    f"eta -> {df.eta.iloc[-1]:.1e}, ESS stuck at {df.ess.iloc[-1]:.3f}",
)

for kappa in (0.2, 0.5, 0.9):
    cfg = EtaConfig(
        mode="relative_mass", mass_kappa=kappa, control_gain=5.0, ema_decay=0.9
    )
    df = filt.simulate_controller(cfg, sampler(), steps=4000)
    p = df.winrate.iloc[-100:].mean()
    want = (1 - kappa) * p + kappa * 0.5
    got = df.mass.iloc[-100:].mean()
    check(
        f"relative_mass reaches its kappa={kappa:g} setpoint (always feasible)",
        close(got, want, rtol=0.08),
        f"setpoint {want:.4f}, measured {got:.4f}, winrate {p:.3f}",
    )

cfg = EtaConfig(
    mode="policy_gap", gap_target=0.02, gap_eta_ref=1e-3, gap_exponent=1.0,
    ema_decay=0.5,
)
df = filt.simulate_controller(cfg, sampler(scale=0.02), steps=200)
# the synthetic "gap" fed by simulate_controller is the spread, E|l*dQ| ~ 0.02*0.49
check(
    "policy_gap tracks the gap feed-forward",
    close(df.eta.iloc[-1], 1e-3 * df.spread.iloc[-1] / 0.02, rtol=0.05),
    f"eta={df.eta.iloc[-1]:.2e}",
)
cfg = EtaConfig(
    mode="policy_dispersion", target_logit=2.0, policy_probe_samples=8, ema_decay=0.5
)
df = filt.simulate_controller(cfg, sampler(), steps=200)
check(
    "policy_dispersion sets eta = dispersion / u*",
    close(df.eta.iloc[-1], df.spread.iloc[-1] / 2.0, rtol=0.05),
    f"eta={df.eta.iloc[-1]:.2e}",
)

print("\n8. the probe measures what the loss measures")
agent = EtaGFPAgent.create(
    7, ex_o, ex_a, dict(TINY_CFG), EtaConfig(mode="constant", eta=1e-3)
)
probe_a = agent.guidance_probe(batches[0], jax.random.PRNGKey(0))
probe_b = agent.guidance_probe(batches[0], jax.random.PRNGKey(0))
check(
    "the probe is deterministic in its seed",
    close(probe_a["lam_dq"], probe_b["lam_dq"], rtol=0, atol=0),
)
lam = float(probe_a["lam"])
g_from_probe = filt.guidance_weights(np.asarray(probe_a["lam_dq"]), 1e-3)
g_authors = filt.guidance_weights_logsumexp(
    np.asarray(probe_a["q_data"]), np.asarray(probe_a["q_ref"]), lam, 1e-3
)
check(
    "probe logits reproduce the authors' formula on real network outputs",
    close(g_from_probe, g_authors, rtol=1e-5, atol=1e-6),
    f"max|diff|={np.abs(g_from_probe-g_authors).max():.2e}",
)
check(
    "lam = 1/mean|Q(s, mu_theta)| as in Alg. 1 line 13",
    close(lam, 1.0 / np.abs(np.asarray(probe_a["q_online_actor"])).mean(), rtol=1e-5),
)
check(
    "the probe reports the two pi_theta statistics",
    float(probe_a["policy_gap"]) >= 0
    and np.asarray(probe_a["policy_q_std"]).shape == (32,),
)

print("\n9. the project survives a missing distrax")
# upstream/utils/networks.py imports distrax at module level and subclasses
# distrax.Transformed, for a Gaussian actor GFP never instantiates.  distrax is
# also the dependency most likely to fail to install (tensorflow-probability),
# so gfp_eta.upstream stubs it -- this checks the stubbed path really works,
# in a subprocess where the import is blocked.
import subprocess
import textwrap

from gfp_eta.upstream import DISTRAX

print(f"  (distrax here: {DISTRAX})")
_script = textwrap.dedent(
    """
    import sys, warnings
    sys.path.insert(0, %r)

    class _Block:
        def find_spec(self, name, path=None, target=None):
            if name == "distrax":
                raise ImportError("blocked")
            return None

    sys.meta_path.insert(0, _Block())
    warnings.simplefilter("ignore")

    import numpy as np, jax.numpy as jnp
    from gfp_eta.upstream import DISTRAX
    assert DISTRAX == "stubbed", DISTRAX
    from gfp_eta.agent import EtaGFPAgent
    from gfp_eta.eta import EtaConfig
    from gfp_eta.config import AGENT_DEFAULTS

    cfg = dict(AGENT_DEFAULTS, batch_size=16, actor_hidden_dims=[16, 16],
               value_hidden_dims=[16, 16])
    r = np.random.default_rng(0)
    batch = dict(
        observations=jnp.asarray(r.standard_normal((16, 4)), jnp.float32),
        actions=jnp.asarray(np.clip(r.standard_normal((16, 2)), -.99, .99), jnp.float32),
        next_observations=jnp.asarray(r.standard_normal((16, 4)), jnp.float32),
        rewards=jnp.asarray(r.standard_normal(16), jnp.float32),
        masks=jnp.asarray((r.random(16) > 0.1).astype(np.float32)),
    )
    agent = EtaGFPAgent.create(0, batch["observations"], batch["actions"],
                               dict(cfg), EtaConfig(mode="constant", eta=1e-3))
    for _ in range(2):
        agent, info = agent.update(batch)
    assert np.isfinite(float(info["actor/actor_loss"]))
    # the stub must still raise if something actually uses it
    import distrax
    try:
        distrax.Transformed()
    except ImportError:
        pass
    else:
        raise AssertionError("the distrax stub did not raise on use")
    print("OK")
    """
) % str(pathlib.Path(__file__).resolve().parent.parent)
_res = subprocess.run(
    [sys.executable, "-c", _script], capture_output=True, text=True
)
check(
    "GFP builds and trains with distrax stubbed",
    _res.returncode == 0 and _res.stdout.strip().endswith("OK"),
    (_res.stderr.strip().splitlines() or ["-"])[-1][:120],
)

print(f"\n{'='*64}\n{PASS} passed, {FAIL} failed\n{'='*64}")
sys.exit(1 if FAIL else 0)
