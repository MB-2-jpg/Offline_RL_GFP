r"""The guidance temperature eta: the paper's constant, and variable alternatives.

================================================================================
1. What eta actually is
================================================================================
GFP weights its value-aware behaviour-cloning loss (paper Eq. 9) by the guidance
term (paper Eq. 10)

    g_eta(s,a) = exp(l/eta * Q(s,a))
                 ------------------------------------------------
                 exp(l/eta * Q(s,a)) + exp(l/eta * Q(s, mu_theta(s,z)))

with l = 1 / mean|Q(s, mu_theta(s,z))| the actor loss's Q-normaliser (Eq. 8,
Alg. 1 line 13) and z ~ N(0, I).  A two-way softmax is a sigmoid of the
difference, so *exactly*

    g_eta(s,a) = sigmoid(u),        u := l * dQ / eta,
    dQ        := Q(s,a) - Q(s, mu_theta(s,z)).

So eta is the temperature of a sigmoid applied to the l-normalised advantage of
the dataset action over the actor's own proposal, and the guidance depends on
the data *only* through the dimensionless logit u.  Three consequences organise
this whole module:

  (i)  eta on its own determines nothing.  What the filter does is a property of
       the distribution of u, i.e. of eta *relative to* the spread of l*dQ.
  (ii) eta sets the sigmoid's WIDTH.  It cannot move its CENTRE: the fraction of
       the batch with dQ > 0 -- how often a dataset action beats the actor -- is
       a property of the critic and the actor, and no eta changes it.
  (iii) The spread of l*dQ is not a constant of the task.  l normalises the
       *magnitude* of Q, not the *spread* of the advantage; the critic starts as
       noise and the actor moves toward the actions the critic likes, so the
       spread drifts during a run.  A constant eta therefore does not mean a
       constant filtering regime.

Two exact limits follow and are used by the controllers below.  With
p := P(dQ > 0) (the dataset's win rate against the actor),

    eta -> 0    =>  g -> 1{dQ > 0},   E[g] -> p      (hard mask)
    eta -> inf  =>  g -> 1/2,         E[g] -> 1/2    (no filtering, loss/2)

so the reachable range of the mean guidance weight is the interval between p
and 1/2 -- which is a statistic of pi_theta, not a free choice.  Targets outside
it cannot be reached by any eta; `relative_mass` below exploits this to build a
setpoint that is always reachable by construction.

================================================================================
2. The families
================================================================================
`EtaConfig.mode` selects how the temperature used at training step n is produced.

  -- eta = f(n): schedules that do not look at the data -------------------------
  "constant"            eta (the paper).  eta == 0 is the paper's sentinel for
                        "no guidance at all" (the VaBC loss is unweighted, which
                        recovers FQL); it is passed through untouched.
  "anneal"              geometric interpolation eta_start -> eta_end over
                        `anneal_steps` (default: the whole run).  Variable but
                        blind: it separates "eta changes during training" from
                        "eta reacts to training".
  "oscillate"           periodic modulation in log-space around `eta`:
                            eta(n) = eta * 10 ** (A(n) * w(n / period))
                        with w a sine, a triangle or a sawtooth "warm restart"
                        wave in [-1, 1] and A(n) an amplitude in *decades*,
                        optionally decaying over the run.  The motivation is not
                        scheduling but escape: a cold phase concentrates VaBC on
                        the few actions the current critic prefers, which pulls
                        the actor into the nearest basin; the following hot phase
                        re-broadens VaBC back toward the full data support, so
                        the actor is re-regularised toward the dataset and can
                        leave a basin that the cold phase had locked it into.
                        This is the cyclical-temperature / warm-restart idea
                        (Loshchilov & Hutter, 2017) applied to the guidance
                        filter rather than to the learning rate.

  -- eta = f(statistics of l*dQ): the width of the filter ----------------------
  "spread"              feed-forward scale matching.  Measure s = E|l*dQ| and set
                        eta = s / target_logit, so E|u| == target_logit holds by
                        construction at every step and on every task.  The knob
                        is dimensionless and interpretable: target_logit = 2
                        means the typical weight is sigmoid(+-2) = 0.88 / 0.12.
                        Addresses (iii): the realised regime stops drifting.
  "target_sharpness"    closed loop on the realised sharpness
                            m = E|2g - 1| in [0,1]
                        (0 = every weight is 1/2, i.e. no filtering; 1 = every
                        weight is 0 or 1, i.e. a hard mask), via
                            eta <- eta * exp(gain * (m - m*)).
  "target_ess"          closed loop on how much data survives the filter,
                            n_eff = (sum g)^2 / (B * sum g^2) in (0,1],
                        via eta <- eta * exp(gain * (n* - n_eff)).  n_eff grows
                        with eta, so too little surviving data raises eta.  Note
                        n_eff is bounded below by the mask limit, so a small n*
                        can be unreachable; `eta/ess_ema` in the logs says
                        whether the controller got there.

  -- eta = f(statistics of pi_theta): the policy's own scales ------------------
  "relative_mass"       closed loop on the mean weight E[g], with the setpoint
                        placed *relative to the reachable interval* of Sec. 1:
                            m*(p) = (1 - kappa) * p + kappa * 0.5,
                        where p = P(dQ > 0) is estimated online from pi_theta's
                        proposals.  kappa -> 0 asks for the hard-mask end,
                        kappa -> 1 for no filtering, and any kappa in (0,1) is
                        reachable on any task by construction -- which is what
                        a fixed ESS or sharpness target cannot promise.  The
                        control direction follows sign(1/2 - p), since E[g]
                        increases with eta only when p < 1/2.
  "policy_gap"          eta from the actor/VaBC distillation gap
                            d = E||mu_theta(s,z) - mu_omega(s,z)||^2 / dim,
                        the quantity alpha already penalises (Eq. 8).  The
                        guidance compares the dataset action against *the
                        actor's* proposal, so when the actor is far from the
                        flow policy that proposal is a poor stand-in for the
                        policy VaBC is meant to improve, and the logit is
                        correspondingly unreliable; feed-forward
                            eta = eta_ref * (d / gap_target) ** gap_exponent
                        keeps the filter soft while the two policies disagree
                        and lets it sharpen as they converge.
  "policy_dispersion"   eta from the value dispersion pi_theta generates by
                        itself: draw K noises z_k, and measure
                            sigma = E_s std_k[ l * Q(s, mu_theta(s,z_k)) ].
                        Setting eta = sigma / target_logit matches the filter's
                        width to the scale over which the policy's *own* samples
                        differ in value -- a scale defined without reference to
                        the dataset actions.  Costs K extra actor+critic
                        evaluations per step (set `policy_probe_samples`).

Modifiers that compose with every mode:
  warmup_steps/eta_warmup   hold eta at `eta_warmup` (large => almost plain BC)
                            while the critic is still noise, so dQ is not yet
                            meaningful.
  osc_amplitude/...         the "oscillate" modulation can be layered on top of
                            any base mode, including the adaptive ones, giving
                            e.g. a controller that holds the mean regime while
                            still cycling hot/cold around it.
  flow_time_power           the *other* reading of "a temperature that varies
                            with time": modulate eta along the flow time
                            t in [0,1] inside the flow-matching loss rather than
                            along training steps.  Off by default.

All adaptive modes track their statistic with an EMA, use the value measured on
previous steps (so no extra forward pass is needed beyond the probe of
`policy_dispersion`), and stay inside [eta_min, eta_max].
"""

from __future__ import annotations

import flax
import jax
import jax.numpy as jnp

from .upstream import nonpytree_field

#: eta = f(training step) only.
TIME_MODES = ("constant", "anneal", "oscillate", "ramp")
#: eta = f(statistics of the normalised advantage l*dQ).
DQ_STAT_MODES = ("spread", "target_sharpness", "target_ess")
#: eta = f(statistics estimated from the actor pi_theta).
POLICY_STAT_MODES = ("relative_mass", "policy_gap", "policy_dispersion")
#: every mode whose eta reacts to measured quantities.
ADAPTIVE_MODES = DQ_STAT_MODES + POLICY_STAT_MODES
ETA_MODES = TIME_MODES + ADAPTIVE_MODES

#: shapes of the periodic modulation, as waves w(frac) in [-1, 1].
OSC_SHAPES = ("sine", "triangle", "restart")

#: modes that need a value-dispersion probe of the actor.
PROBE_MODES = ("policy_dispersion",)


@flax.struct.dataclass
class EtaConfig:
    """Static configuration of the temperature.  Hashable; never traced."""

    mode: str = nonpytree_field(default="constant")

    # --- "constant" (and the base value every modifier multiplies) ---
    eta: float = nonpytree_field(default=1e-3)

    # --- "anneal" ---
    eta_start: float = nonpytree_field(default=1e-1)
    eta_end: float = nonpytree_field(default=1e-5)
    anneal_steps: int = nonpytree_field(default=0)  # 0 -> the whole run

    # --- "ramp": eta(t) = eta * ramp_scale * f(t) * c(t), c = |cos(omega t)|
    #     (c = 1 when ramp_omega == 0), with f by ramp_kind:
    #       "decay"     f = exp(-t/tau)
    #       "rise"      f = 1 - exp(-t/tau)
    #       "logdecay"  log-space decay from ramp_start to eta (ramp_scale and
    #                   c unused): eta(t) = eta * (ramp_start/eta) ** exp(-t/tau)
    ramp_kind: str = nonpytree_field(default="decay")
    ramp_scale: float = nonpytree_field(default=1.0)
    ramp_tau: float = nonpytree_field(default=100_000.0)
    ramp_omega: float = nonpytree_field(default=0.0)       # radians per step
    ramp_start: float = nonpytree_field(default=1e-1)

    # --- "oscillate" (composable with every mode) ---
    #: half-swing in decades: 1.0 means eta ranges over eta_base * [1/10, 10].
    osc_amplitude: float = nonpytree_field(default=0.0)
    #: period in training steps (0 -> derive it from osc_cycles).
    osc_period: int = nonpytree_field(default=0)
    #: number of cycles over the whole run, used when osc_period == 0.
    osc_cycles: float = nonpytree_field(default=8.0)
    osc_shape: str = nonpytree_field(default="sine")
    #: fraction of the amplitude given up by the end of the run (0 = none).
    osc_decay: float = nonpytree_field(default=0.0)
    #: phase offset in cycles.
    osc_phase: float = nonpytree_field(default=0.0)

    # --- "spread" / "policy_dispersion": desired E|u| ---
    target_logit: float = nonpytree_field(default=2.0)

    # --- "target_sharpness": desired E|2g-1| in [0,1] ---
    target_sharpness: float = nonpytree_field(default=0.5)

    # --- "target_ess": desired effective sample fraction in (0,1] ---
    target_ess: float = nonpytree_field(default=0.5)

    # --- "relative_mass": where to sit inside the reachable interval ---
    #: 0 = the eta -> 0 hard-mask end, 1 = the eta -> inf no-filtering end.
    mass_kappa: float = nonpytree_field(default=0.5)

    # --- "policy_gap" ---
    #: the actor/VaBC gap at which eta equals gap_eta_ref.
    gap_target: float = nonpytree_field(default=1e-2)
    gap_eta_ref: float = nonpytree_field(default=1e-3)
    gap_exponent: float = nonpytree_field(default=1.0)

    # --- "policy_dispersion" ---
    #: number of actor samples z_k used to estimate the policy's value spread.
    policy_probe_samples: int = nonpytree_field(default=0)

    # --- shared ---
    control_gain: float = nonpytree_field(default=0.05)
    ema_decay: float = nonpytree_field(default=0.995)
    warmup_steps: int = nonpytree_field(default=0)
    eta_warmup: float = nonpytree_field(default=1.0)
    eta_min: float = nonpytree_field(default=1e-8)
    eta_max: float = nonpytree_field(default=1e2)

    #: eta(t) = eta * (2t)^p along the *flow* time t in [0,1]; 0 disables.
    flow_time_power: float = nonpytree_field(default=0.0)

    def __post_init__(self):
        if self.mode not in ETA_MODES:
            raise ValueError(f"unknown eta mode {self.mode!r}; expected {ETA_MODES}")
        if self.osc_shape not in OSC_SHAPES:
            raise ValueError(
                f"unknown osc_shape {self.osc_shape!r}; expected {OSC_SHAPES}"
            )
        if self.mode == "ramp" and self.ramp_tau <= 0:
            raise ValueError("mode='ramp' needs ramp_tau > 0")
        if self.ramp_kind not in ("decay", "rise", "logdecay"):
            raise ValueError(f"unknown ramp_kind {self.ramp_kind!r}")
        if self.mode == "oscillate" and self.osc_amplitude <= 0.0:
            raise ValueError("mode='oscillate' needs osc_amplitude > 0")
        if self.mode == "policy_dispersion" and self.policy_probe_samples < 2:
            raise ValueError(
                "mode='policy_dispersion' needs policy_probe_samples >= 2"
            )
        if not 0.0 < self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in (0,1)")

    # -- static predicates used by the agent to pick its code path ------------
    @property
    def is_adaptive(self) -> bool:
        return self.mode in ADAPTIVE_MODES

    @property
    def oscillates(self) -> bool:
        return self.osc_amplitude > 0.0

    @property
    def needs_policy_probe(self) -> bool:
        return self.policy_probe_samples >= 2

    @property
    def guidance_enabled(self) -> bool:
        """False only for the paper's eta == 0 sentinel (which recovers FQL)."""
        return not (self.mode == "constant" and self.eta == 0.0)

    def nominal_eta(self) -> float:
        """The eta used before any statistic has been measured."""
        if self.mode == "anneal":
            return self.eta_start
        if self.mode == "policy_gap":
            return self.gap_eta_ref
        return self.eta

    def describe(self) -> str:
        """Short tag used for run directory names.

        Injective over everything a sweep varies, so two different settings
        never share a log directory.
        """
        if self.mode == "constant":
            tag = f"const_eta{self.eta:g}"
        elif self.mode == "anneal":
            tag = f"anneal_{self.eta_start:g}_{self.eta_end:g}"
            if self.anneal_steps:
                tag += f"@{self.anneal_steps:g}"
        elif self.mode == "oscillate":
            tag = f"osc_eta{self.eta:g}"
        elif self.mode == "ramp":
            if self.ramp_kind == "logdecay":
                tag = f"logdecay_eta{self.eta:g}_from{self.ramp_start:g}_tau{self.ramp_tau:g}"
            else:
                tag = f"{self.ramp_kind}_eta{self.eta:g}x{self.ramp_scale:g}_tau{self.ramp_tau:g}"
            if self.ramp_omega:
                tag += f"_cosw{self.ramp_omega:.3g}"
        elif self.mode == "spread":
            tag = f"spread_u{self.target_logit:g}"
        elif self.mode == "target_sharpness":
            tag = f"sharp_m{self.target_sharpness:g}"
        elif self.mode == "target_ess":
            tag = f"ess_n{self.target_ess:g}"
        elif self.mode == "relative_mass":
            tag = f"relmass_k{self.mass_kappa:g}"
        elif self.mode == "policy_gap":
            tag = f"pgap_d{self.gap_target:g}_r{self.gap_exponent:g}"
        else:
            tag = f"pdisp_u{self.target_logit:g}_K{self.policy_probe_samples}"
        if self.mode in ("target_sharpness", "target_ess", "relative_mass"):
            tag += f"_g{self.control_gain:g}"
        if self.oscillates:
            period = f"p{self.osc_period:g}" if self.osc_period else f"c{self.osc_cycles:g}"
            tag += f"_{self.osc_shape[:3]}A{self.osc_amplitude:g}{period}"
            if self.osc_decay:
                tag += f"d{self.osc_decay:g}"
            if self.osc_phase:
                tag += f"ph{self.osc_phase:g}"
        if self.warmup_steps > 0:
            tag += f"_warm{self.warmup_steps:g}@{self.eta_warmup:g}"
        if self.flow_time_power != 0.0:
            tag += f"_ft{self.flow_time_power:g}"
        if self.is_adaptive and self.ema_decay != 0.995:
            tag += f"_ema{self.ema_decay:g}"
        if self.needs_policy_probe and self.mode != "policy_dispersion":
            tag += f"_K{self.policy_probe_samples}"
        return tag


@flax.struct.dataclass
class EtaState:
    """Mutable controller state, carried inside the agent's pytree."""

    step: jnp.ndarray          # training step counter
    eta: jnp.ndarray           # eta currently commanded by the controller
    spread_ema: jnp.ndarray    # EMA of E|l*dQ|
    sharpness_ema: jnp.ndarray  # EMA of E|2g-1|
    ess_ema: jnp.ndarray       # EMA of the effective sample fraction
    mass_ema: jnp.ndarray      # EMA of E[g]
    winrate_ema: jnp.ndarray   # EMA of P(dQ > 0): the dataset's win rate
    gap_ema: jnp.ndarray       # EMA of the actor/VaBC distillation gap
    dispersion_ema: jnp.ndarray  # EMA of E_s std_k[l*Q(s, mu_theta(s,z_k))]
    initialised: jnp.ndarray   # 0 until the first statistic has been folded in

    @classmethod
    def create(cls, cfg: EtaConfig) -> "EtaState":
        eta0 = cfg.eta_warmup if cfg.warmup_steps > 0 else cfg.nominal_eta()
        z = jnp.asarray(0.0, jnp.float32)
        return cls(
            step=jnp.asarray(0, jnp.int32),
            eta=jnp.asarray(eta0, jnp.float32),
            spread_ema=z,
            sharpness_ema=z,
            ess_ema=z,
            mass_ema=z,
            winrate_ema=z,
            gap_ema=z,
            dispersion_ema=z,
            initialised=z,
        )


# ---------------------------------------------------------------------------
# eta as a function of the training step
# ---------------------------------------------------------------------------
def _osc_wave(shape: str, cycles: jnp.ndarray) -> jnp.ndarray:
    """Periodic wave in [-1, 1]; `cycles` counts periods (not radians).

    All three start the cycle hot (w = +1 at the start for triangle/restart,
    and rising through 0 for sine), so a run begins by broadening rather than
    by sharpening.
    """
    frac = cycles - jnp.floor(cycles)
    if shape == "sine":
        return jnp.sin(2.0 * jnp.pi * frac)
    if shape == "triangle":
        # +1 at the cycle boundaries, -1 in the middle.
        return 4.0 * jnp.abs(frac - 0.5) - 1.0
    # "restart": jump hot, then ramp down -- warm restarts.
    return 1.0 - 2.0 * frac


def osc_log10_offset(
    cfg: EtaConfig, step: jnp.ndarray, total_steps: int
) -> jnp.ndarray:
    """Oscillation as an additive offset in log10(eta).  0.0 when disabled."""
    if not cfg.oscillates:
        return jnp.zeros((), jnp.float32)
    period = cfg.osc_period
    if period <= 0:
        period = max(total_steps, 1) / max(cfg.osc_cycles, 1e-9)
    step_f = jnp.asarray(step, jnp.float32)
    cycles = step_f / jnp.asarray(period, jnp.float32) + cfg.osc_phase
    frac_done = jnp.clip(step_f / max(total_steps, 1), 0.0, 1.0)
    amplitude = cfg.osc_amplitude * (1.0 - cfg.osc_decay * frac_done)
    return amplitude * _osc_wave(cfg.osc_shape, cycles)


def base_eta(cfg: EtaConfig, state: EtaState, total_steps: int) -> jnp.ndarray:
    """The eta the mode asks for, before the oscillation and the warmup."""
    if cfg.mode == "constant" or cfg.mode == "oscillate":
        return jnp.asarray(cfg.eta, jnp.float32)
    if cfg.mode == "ramp":
        step_f = jnp.asarray(state.step, jnp.float32)
        decay = jnp.exp(-step_f / cfg.ramp_tau)
        if cfg.ramp_kind == "logdecay":
            return cfg.eta * jnp.power(cfg.ramp_start / cfg.eta, decay)
        factor = cfg.ramp_scale * (decay if cfg.ramp_kind == "decay" else 1.0 - decay)
        if cfg.ramp_omega:
            # |cos(omega t)|, with the phase reduced exactly: omega * t itself
            # reaches ~1e4 rad at 1e6 steps, too coarse in float32.
            turns = step_f * (cfg.ramp_omega / (2.0 * jnp.pi))
            factor = factor * jnp.abs(jnp.cos(2.0 * jnp.pi * (turns - jnp.floor(turns))))
        return cfg.eta * factor          # clipped below at eta_min by eta_for_step
    if cfg.mode == "anneal":
        horizon = cfg.anneal_steps if cfg.anneal_steps > 0 else total_steps
        frac = jnp.clip(state.step / max(horizon, 1), 0.0, 1.0)
        # geometric: eta spans decades, so interpolate in log space.
        log_eta = (1.0 - frac) * jnp.log(cfg.eta_start) + frac * jnp.log(cfg.eta_end)
        return jnp.exp(log_eta)
    # adaptive: whatever the controller currently commands, with the nominal
    # eta standing in until the first statistic has been measured.
    return jnp.where(
        state.initialised > 0, state.eta, jnp.asarray(cfg.nominal_eta(), jnp.float32)
    )


def static_eta(cfg: EtaConfig) -> float | None:
    """The Python float to use when the temperature never varies, else None.

    When eta is a compile-time constant there is no reason to trace it, and one
    reason not to: XLA folds a division by a literal into a multiplication by
    its reciprocal, which differs from a true division by a traced value in the
    last bit.  Handing the constant through unchanged therefore makes the
    constant-eta path compile to the authors' expression exactly, and the
    equivalence in `scripts/selftest.py` holds bit for bit rather than to within
    a rounding of 1/eta.
    """
    if cfg.mode == "constant" and not cfg.oscillates and cfg.warmup_steps == 0:
        return float(cfg.eta)
    return None


def eta_for_step(cfg: EtaConfig, state: EtaState, total_steps: int) -> jnp.ndarray:
    """The temperature to use in the loss at this step.  Pure and jittable."""
    eta = base_eta(cfg, state, total_steps)
    if cfg.oscillates:
        eta = eta * jnp.power(10.0, osc_log10_offset(cfg, state.step, total_steps))
    if cfg.warmup_steps > 0:
        eta = jnp.where(state.step < cfg.warmup_steps, cfg.eta_warmup, eta)
    if not cfg.guidance_enabled:
        # the paper's eta == 0 sentinel: no guidance at all.  Never clipped up.
        return jnp.zeros((), jnp.float32)
    return jnp.clip(eta, cfg.eta_min, cfg.eta_max)


def flow_time_scale(cfg: EtaConfig, times: jnp.ndarray) -> jnp.ndarray:
    """Multiplicative modulation of eta along the *flow* time t in [0,1].

    `eta(t) = eta * (2t)**p`, normalised at t = 1/2 so that p redistributes
    sharpness along the flow without changing the average temperature.  p > 0
    is sharp near the noise end t = 0 and smooth near the data end t = 1.
    Returns ones when disabled.
    """
    if cfg.flow_time_power == 0.0:
        return jnp.ones_like(times)
    return jnp.power(jnp.clip(2.0 * times, 1e-6, None), cfg.flow_time_power)


# ---------------------------------------------------------------------------
# the guidance weight and its diagnostics
# ---------------------------------------------------------------------------
def guidance_stats(
    guidance: jnp.ndarray, lam_dq: jnp.ndarray, eta: jnp.ndarray
) -> dict:
    """Everything the controllers and the logs need, from one batch.

    Args:
        guidance: g in (0,1), shape (B,).
        lam_dq: the un-divided numerator l*dQ, shape (B,).
        eta: the temperature used, scalar or shape (B,).
    """
    g = guidance
    sum_g = jnp.sum(g)
    ess = jnp.where(
        sum_g > 0, sum_g**2 / (g.shape[0] * jnp.sum(g**2) + 1e-12), 0.0
    )
    return dict(
        spread=jnp.mean(jnp.abs(lam_dq)),
        sharpness=jnp.mean(jnp.abs(2.0 * g - 1.0)),
        ess=ess,
        mass=jnp.mean(g),
        winrate=jnp.mean((lam_dq > 0).astype(jnp.float32)),
        logit_abs=jnp.mean(jnp.abs(lam_dq / jnp.maximum(eta, 1e-30))),
        frac_g_below_01=jnp.mean((g < 0.01).astype(jnp.float32)),
        frac_g_above_99=jnp.mean((g > 0.99).astype(jnp.float32)),
        frac_g_exact_zero=jnp.mean((g == 0.0).astype(jnp.float32)),
    )


# ---------------------------------------------------------------------------
# the controllers
# ---------------------------------------------------------------------------
def update_eta_state(cfg: EtaConfig, state: EtaState, stats: dict) -> EtaState:
    """Fold this step's statistics into the EMAs and recompute eta.

    `stats` holds the keys produced by `guidance_stats`, plus "gap" and
    "dispersion" when those probes are enabled.  Statistics measured at this
    step command the eta used at the *next* step.
    """
    d = cfg.ema_decay
    fresh = state.initialised <= 0

    def ema(prev, value):
        # seed the EMA on the first step instead of mixing with a zero.
        return jnp.where(fresh, value, d * prev + (1.0 - d) * value)

    spread_ema = ema(state.spread_ema, stats["spread"])
    sharp_ema = ema(state.sharpness_ema, stats["sharpness"])
    ess_ema = ema(state.ess_ema, stats["ess"])
    mass_ema = ema(state.mass_ema, stats["mass"])
    win_ema = ema(state.winrate_ema, stats["winrate"])
    gap_ema = ema(state.gap_ema, stats.get("gap", jnp.zeros(())))
    disp_ema = ema(state.dispersion_ema, stats.get("dispersion", jnp.zeros(())))

    base = jnp.where(fresh, jnp.asarray(cfg.nominal_eta(), jnp.float32), state.eta)
    gain = cfg.control_gain

    if cfg.mode == "spread":
        # feed-forward: solve E|u| = target_logit exactly.
        new_eta = spread_ema / cfg.target_logit
    elif cfg.mode == "target_sharpness":
        # too sharp -> raise eta.
        new_eta = base * jnp.exp(gain * (sharp_ema - cfg.target_sharpness))
    elif cfg.mode == "target_ess":
        # too little data surviving -> raise eta (ESS grows with eta).
        new_eta = base * jnp.exp(gain * (cfg.target_ess - ess_ema))
    elif cfg.mode == "relative_mass":
        # setpoint inside the reachable interval [p, 1/2] (Sec. 1), so it is
        # always attainable.  E[g] grows with eta only when p < 1/2, hence the
        # direction factor.
        setpoint = (1.0 - cfg.mass_kappa) * win_ema + cfg.mass_kappa * 0.5
        direction = jnp.where(win_ema < 0.5, 1.0, -1.0)
        new_eta = base * jnp.exp(gain * direction * (setpoint - mass_ema))
    elif cfg.mode == "policy_gap":
        # feed-forward in the actor/VaBC gap.
        ratio = jnp.maximum(gap_ema, 1e-12) / cfg.gap_target
        new_eta = cfg.gap_eta_ref * jnp.power(ratio, cfg.gap_exponent)
    elif cfg.mode == "policy_dispersion":
        # feed-forward: match the filter width to the policy's own value spread.
        new_eta = jnp.maximum(disp_ema, 1e-12) / cfg.target_logit
    else:
        new_eta = state.eta  # the f(step) modes ignore the statistics

    return state.replace(
        step=state.step + 1,
        eta=jnp.clip(new_eta, cfg.eta_min, cfg.eta_max),
        spread_ema=spread_ema,
        sharpness_ema=sharp_ema,
        ess_ema=ess_ema,
        mass_ema=mass_ema,
        winrate_ema=win_ema,
        gap_ema=gap_ema,
        dispersion_ema=disp_ema,
        initialised=jnp.ones((), jnp.float32),
    )


def state_log(state: EtaState) -> dict:
    """The controller's state, for the run log."""
    return {
        "eta/step": state.step,
        "eta/eta_used": state.eta,
        "eta/spread_ema": state.spread_ema,
        "eta/sharpness_ema": state.sharpness_ema,
        "eta/ess_ema": state.ess_ema,
        "eta/mass_ema": state.mass_ema,
        "eta/winrate_ema": state.winrate_ema,
        "eta/gap_ema": state.gap_ema,
        "eta/dispersion_ema": state.dispersion_ema,
    }
