"""`python -m gfp_eta` -- one run from the command line.

Examples:
    python -m gfp_eta --preset smoke --dataset mujoco/hopper/simple-v0
    python -m gfp_eta --preset colab --eta-mode oscillate --osc-amplitude 1.5 \
        --osc-cycles 8 --osc-shape restart
    python -m gfp_eta --preset gpu --eta-mode relative_mass --mass-kappa 0.5
"""

from __future__ import annotations

import argparse
import dataclasses

from .config import DEFAULT_DATASETS, PRESETS, RunConfig
from .eta import ETA_MODES, EtaConfig
from .train import train


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m gfp_eta")
    p.add_argument("--dataset", default=DEFAULT_DATASETS[0])
    p.add_argument("--preset", default="smoke", choices=sorted(PRESETS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="override offline_steps")
    p.add_argument("--alpha", type=float, default=None, help="override the BC coeff")
    p.add_argument("--save-dir", default="output/runs")
    p.add_argument("--cache-dir", default="output/cache")
    p.add_argument("--tag", default="")
    dash2 = "-" * 2
    p.add_argument(dash2 + "target-agg", default=None, choices=("actor", "vabc", "min", "mean", "max"))
    p.add_argument(dash2 + "vabc-target-obs", default="current", choices=("current", "next"))
    p.add_argument(dash2 + "baseline-samples", type=int, default=1)
    p.add_argument("--force", action="store_true")

    g = p.add_argument_group("temperature")
    g.add_argument("--eta-mode", default="constant", choices=list(ETA_MODES))
    g.add_argument("--eta", type=float, default=None, help="default: the published one")
    g.add_argument("--eta-start", type=float, default=1e-1)
    g.add_argument("--eta-end", type=float, default=1e-5)
    g.add_argument("--osc-amplitude", type=float, default=0.0, help="in decades")
    g.add_argument("--osc-period", type=int, default=0)
    g.add_argument("--osc-cycles", type=float, default=8.0)
    g.add_argument("--osc-shape", default="sine", choices=("sine", "triangle", "restart"))
    g.add_argument("--osc-decay", type=float, default=0.0)
    g.add_argument("--target-logit", type=float, default=2.0)
    g.add_argument("--target-sharpness", type=float, default=0.5)
    g.add_argument("--target-ess", type=float, default=0.5)
    g.add_argument("--mass-kappa", type=float, default=0.5)
    g.add_argument("--gap-target", type=float, default=1e-2)
    g.add_argument("--gap-eta-ref", type=float, default=1e-3)
    g.add_argument("--gap-exponent", type=float, default=1.0)
    g.add_argument("--probe-samples", type=int, default=0)
    g.add_argument("--control-gain", type=float, default=0.05)
    g.add_argument("--ema-decay", type=float, default=0.995)
    g.add_argument("--warmup-steps", type=int, default=0)
    g.add_argument("--eta-warmup", type=float, default=1.0)
    g.add_argument("--flow-time-power", type=float, default=0.0)
    args = p.parse_args(argv)

    run_cfg = RunConfig(
        dataset_id=args.dataset,
        seed=args.seed,
        preset=args.preset,
        alpha=args.alpha,
        offline_steps=args.steps,
        save_dir=args.save_dir,
        cache_dir=args.cache_dir,
        tag=args.tag,
        target_agg=args.target_agg,
        vabc_target_obs=args.vabc_target_obs,
        baseline_samples=args.baseline_samples,
    )
    # default eta: whatever the authors published for this task
    eta = args.eta
    if eta is None:
        from .config import paper_eta

        eta = paper_eta(args.dataset)
        eta = 1e-3 if eta is None else eta
    probe = args.probe_samples
    if args.eta_mode == "policy_dispersion" and probe < 2:
        probe = 8
    eta_cfg = EtaConfig(
        mode=args.eta_mode,
        eta=eta,
        eta_start=args.eta_start,
        eta_end=args.eta_end,
        osc_amplitude=args.osc_amplitude,
        osc_period=args.osc_period,
        osc_cycles=args.osc_cycles,
        osc_shape=args.osc_shape,
        osc_decay=args.osc_decay,
        target_logit=args.target_logit,
        target_sharpness=args.target_sharpness,
        target_ess=args.target_ess,
        mass_kappa=args.mass_kappa,
        gap_target=args.gap_target,
        gap_eta_ref=args.gap_eta_ref,
        gap_exponent=args.gap_exponent,
        policy_probe_samples=probe,
        control_gain=args.control_gain,
        ema_decay=args.ema_decay,
        warmup_steps=args.warmup_steps,
        eta_warmup=args.eta_warmup,
        flow_time_power=args.flow_time_power,
    )
    print(f"temperature: {eta_cfg.mode} -> {eta_cfg.describe()}")
    print("run config :", dataclasses.asdict(run_cfg))
    train(run_cfg, eta_cfg, force=args.force)


if __name__ == "__main__":
    main()
