#!/usr/bin/env python3
"""Run one of the temperature sweeps from the command line.  Needs a GPU.

    python src/scripts/sweep_eta.py --group fig4_constant --preset fig4_1e5
    python src/scripts/sweep_eta.py --group fig4_variable --preset fig4_2e5 --seeds 0 1 2
    python src/scripts/sweep_eta.py --group fig4_constant --preset fig4_paper --seeds 0 1 2 3 4 5 6 7

Runs already on disk are skipped, so re-running resumes.
"""

import argparse
import os
import sys

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(SRC)
sys.path.insert(0, SRC)

from gfp_eta.config import FIG4_TASKS, PRESETS
from gfp_eta.experiments import GROUPS, plan, run_plan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="fig4_constant", choices=sorted(GROUPS))
    p.add_argument("--datasets", nargs="*", default=list(FIG4_TASKS))
    p.add_argument("--preset", default="fig4_1e5", choices=sorted(PRESETS))
    p.add_argument("--seeds", nargs="*", type=int, default=[0])
    p.add_argument("--save-dir", default=os.path.join(REPO, "output", "runs"))
    p.add_argument("--cache-dir", default=os.path.join(REPO, "output", "cache"))
    p.add_argument("--force", action="store_true")
    p.add_argument("--quiet-runs", action="store_true")
    args = p.parse_args()

    pairs = plan(
        args.group,
        args.datasets,
        preset=args.preset,
        seeds=tuple(args.seeds),
        save_dir=args.save_dir,
        cache_dir=args.cache_dir,
    )
    print(
        f"{len(pairs)} runs: group={args.group}, preset={args.preset}, "
        f"{len(args.datasets)} dataset(s), seeds {args.seeds}"
    )
    run_plan(pairs, per_run_progress=not args.quiet_runs, force=args.force)


if __name__ == "__main__":
    main()
