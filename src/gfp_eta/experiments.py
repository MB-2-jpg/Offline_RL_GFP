"""The sweeps the notebook runs, as data rather than as a script.

Each function returns a list of `EtaConfig`s to compare *on one dataset*, and
`plan()` crosses them with datasets and seeds into `(RunConfig, EtaConfig)`
pairs.  `run_plan()` executes them, skipping whatever already has a log, and
prints a measured estimate of the time remaining.

The four groups mirror the four ways a temperature can be chosen:

    constant_sweep           eta fixed              -- the paper, and the
                             (plus eta = 0, FQL)       reference curve
    time_schedules           eta = f(step)          -- blind: annealed, or
                                                       oscillating
    dq_statistic_schedules   eta = f(stats of l*dQ) -- the width of the filter
    policy_statistic_schedules eta = f(stats of pi_theta)

Control settings.  The closed-loop modes use `control_gain` and `ema_decay`
explicitly here rather than the library defaults, because what counts as a
sensible gain depends on the budget: the multiplicative law
eta <- eta * exp(gain * error) moves eta by a decade in about
log(10)/(gain*|error|) steps, which is a few hundred steps at gain 0.05 -- fine
at the paper's 1e6 steps and still fine at 2.5e4, but worth stating rather than
inheriting.  Whether a controller actually settled is not assumed: every run
logs its realised statistic next to its target, and the notebook plots both.
"""

from __future__ import annotations

import time

from .config import FIG4_ETA_GRID, RunConfig, paper_eta
from .eta import EtaConfig

#: the constant temperatures swept, spanning the published range (1e-6..1e-1)
#: plus both limits: 0 = no guidance (FQL), 1 = no filtering (g ~ 1/2).
CONSTANT_GRID = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)

#: closed-loop settings used by every adaptive config below.
CONTROL = dict(control_gain=0.2, ema_decay=0.99)


def constant_sweep(dataset_id: str, grid=CONSTANT_GRID) -> list[EtaConfig]:
    """The paper's temperature, swept.  `eta = 0` is the FQL reduction."""
    return [EtaConfig(mode="constant", eta=float(e)) for e in grid]


def time_schedules(dataset_id: str) -> list[EtaConfig]:
    """eta = f(training step): blind schedules, including the oscillating one.

    All of them are centred on the task's *published* eta, so the comparison
    against a constant is a comparison at equal average temperature (the
    oscillation's geometric mean is exactly the published value) rather than a
    comparison at a different one.
    """
    eta0 = paper_eta(dataset_id) or 1e-3
    return [
        # monotone, blind: separates "eta moves" from "eta reacts"
        EtaConfig(mode="anneal", eta_start=1e-1, eta_end=1e-5),
        EtaConfig(mode="anneal", eta_start=1e-5, eta_end=1e-1),  # reversed control
        # oscillating: cold phases concentrate VaBC, hot phases re-broaden it
        EtaConfig(
            mode="oscillate", eta=eta0, osc_amplitude=1.5, osc_cycles=8,
            osc_shape="restart",
        ),
        EtaConfig(
            mode="oscillate", eta=eta0, osc_amplitude=1.0, osc_cycles=8,
            osc_shape="sine",
        ),
        EtaConfig(
            mode="oscillate", eta=eta0, osc_amplitude=1.5, osc_cycles=8,
            osc_shape="restart", osc_decay=1.0,
        ),
    ]


def dq_statistic_schedules(dataset_id: str) -> list[EtaConfig]:
    """eta = f(statistics of the normalised advantage): the filter's width."""
    return [
        EtaConfig(mode="spread", target_logit=2.0),
        EtaConfig(mode="spread", target_logit=8.0),
        EtaConfig(mode="target_sharpness", target_sharpness=0.9, **CONTROL),
        EtaConfig(mode="target_ess", target_ess=0.5, **CONTROL),
    ]


def policy_statistic_schedules(dataset_id: str) -> list[EtaConfig]:
    """eta = f(statistics of pi_theta): the policy's own scales."""
    eta0 = paper_eta(dataset_id) or 1e-3
    return [
        EtaConfig(mode="relative_mass", mass_kappa=0.3, **CONTROL),
        EtaConfig(mode="relative_mass", mass_kappa=0.5, **CONTROL),
        EtaConfig(mode="relative_mass", mass_kappa=0.8, **CONTROL),
        EtaConfig(
            mode="policy_dispersion", target_logit=2.0, policy_probe_samples=8
        ),
        EtaConfig(
            mode="policy_gap", gap_target=1e-2, gap_eta_ref=eta0, gap_exponent=1.0
        ),
        # adaptive AND oscillating: the controller holds the mean regime while
        # the modulation keeps cycling hot/cold around it.
        EtaConfig(
            mode="relative_mass", mass_kappa=0.5, osc_amplitude=1.0,
            osc_cycles=8, osc_shape="restart", **CONTROL
        ),
    ]


def variable_sweep(dataset_id: str) -> list[EtaConfig]:
    """Every variable temperature, in one list."""
    return (
        time_schedules(dataset_id)
        + dq_statistic_schedules(dataset_id)
        + policy_statistic_schedules(dataset_id)
    )


def fig4_constant(dataset_id: str) -> list[EtaConfig]:
    """The authors' Fig. 4 sweep exactly: constant eta, one value per decade."""
    return constant_sweep(dataset_id, grid=FIG4_ETA_GRID)


def fig4_variable(dataset_id: str) -> list[EtaConfig]:
    """The variable temperatures run against Fig. 4, one per question.

    Chosen from what the constant sweep can and cannot do (README, Sec. 3):

      anneal 1e-1 -> 1e-5   crosses the paper's three regimes in order:
                            soft while the critic is still noise, strong at
                            the end. Does *when* a temperature is applied
                            matter, at all?
      anneal 1e-5 -> 1e-1   the reversed control: same set of temperatures,
                            opposite order.
      oscillate (restarts)  centred on the published eta* (equal geometric
                            mean): cold phases concentrate VaBC, hot phases
                            re-broaden it -- an escape from the over-
                            concentration the paper reports at low eta.
      spread u*=2           eta <- E|lam dQ| / 2: holds the typical logit, i.e.
                            the *moderate* regime, while the advantage spread
                            drifts during training.
      target_ess n*=0.5     closed loop: VaBC always trains on half the batch.
      relative_mass k=0.5   closed loop on the mean weight, placed halfway
                            between the hard-mask limit (the winrate p) and no
                            filtering (1/2) -- reachable on every task.
    """
    eta0 = paper_eta(dataset_id) or 1e-3
    return [
        EtaConfig(mode="anneal", eta_start=1e-1, eta_end=1e-5),
        EtaConfig(mode="anneal", eta_start=1e-5, eta_end=1e-1),
        EtaConfig(
            mode="oscillate", eta=eta0, osc_amplitude=1.5, osc_cycles=8,
            osc_shape="restart",
        ),
        EtaConfig(mode="spread", target_logit=2.0),
        EtaConfig(mode="target_ess", target_ess=0.5, **CONTROL),
        EtaConfig(mode="relative_mass", mass_kappa=0.5, **CONTROL),
    ]


GROUPS = {
    "fig4_constant": fig4_constant,
    "fig4_variable": fig4_variable,
    "constant": constant_sweep,
    "time": time_schedules,
    "dq_stats": dq_statistic_schedules,
    "policy_stats": policy_statistic_schedules,
    "variable": variable_sweep,
}


def plan(
    group: str,
    datasets,
    preset: str = "colab",
    seeds=(0,),
    save_dir: str = "output/runs",
    cache_dir: str = "output/cache",
    **run_kwargs,
):
    """Cross a group of temperatures with datasets and seeds."""
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; expected {sorted(GROUPS)}")
    pairs = []
    for dataset_id in datasets:
        for eta_cfg in GROUPS[group](dataset_id):
            for seed in seeds:
                pairs.append(
                    (
                        RunConfig(
                            dataset_id=dataset_id,
                            seed=seed,
                            preset=preset,
                            save_dir=save_dir,
                            cache_dir=cache_dir,
                            **run_kwargs,
                        ),
                        eta_cfg,
                    )
                )
    return pairs


def release_memory():
    """Drop compiled executables and dead buffers between runs.

    Every run compiles its own update step (the eta controller is part of the
    jit signature), and the cache keeps them all: measured at ~0.1 GB of host
    memory per run, which a 72-run sweep would turn into a Colab OOM.
    """
    import gc

    import jax

    jax.clear_caches()
    gc.collect()


def run_plan(pairs, progress=True, per_run_progress=False, force=False):
    """Train every pair, skipping the ones already on disk.

    Returns the list of logs.  Interrupting and re-running continues where it
    stopped, which is what makes a long sweep survive a disconnected session.
    """
    from .train import train

    logs = []
    t0 = time.time()
    trained = 0
    for i, (run_cfg, eta_cfg) in enumerate(pairs, 1):
        if progress:
            print(
                f"\n[{i}/{len(pairs)}] {run_cfg.dataset_id} "
                f"| {eta_cfg.describe()} | seed {run_cfg.seed}",
                flush=True,
            )
        log = train(run_cfg, eta_cfg, progress=per_run_progress, force=force)
        release_memory()
        logs.append(log)
        if log.get("wallclock_s") and not log.get("_skipped"):
            trained += 1
        if progress and trained:
            elapsed = time.time() - t0
            left = (len(pairs) - i) * elapsed / max(i, 1)
            final = log.get("final", {})
            print(
                f"    actor {final.get('actor_final', float('nan')):6.2f} | "
                f"vabc {final.get('vabc_final', float('nan')):6.2f} | "
                f"mean eta {final.get('mean_eta/eta', float('nan')):.2e} | "
                f"{elapsed/60:.1f} min in, ~{left/60:.0f} min left",
                flush=True,
            )
    return logs
