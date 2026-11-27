#!/usr/bin/env python3
"""Verify the environment for the OGBench temperature study, and say how to fix it.

Checks, in the order failures used to surface late:

1. imports: jax/flax/optax, gymnasium, mujoco, dm_control's `mjcf` (the only
   part of dm_control OGBench uses), ogbench, omegaconf (the authors'
   `log_utils` imports it);
2. one OGBench environment built and stepped, without any dataset download;
3. one GFP update step through `gfp_eta`, i.e. the authors' agent.

Exit status 0 = ready, 1 = something required is broken (the fix is printed).

    python scripts/check_env.py
"""

import importlib
import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: module -> the pip spec that installs it (what setup_colab.sh uses)
REQUIRED = {
    "jax": "jax",
    "flax": "flax",
    "optax": "optax",
    "numpy": "numpy",
    "gymnasium": "gymnasium>=1.1",
    "mujoco": "mujoco>=3.17,<4",
    "dm_control.mjcf": "--no-deps dm_control==1.0.50",
    "ogbench": "--no-deps ogbench==1.1.5",
    "omegaconf": "omegaconf",
}
OPTIONAL = ("distrax", "wandb", "pandas", "matplotlib", "minari", "gymnasium_robotics")


def version_of(name):
    try:
        mod = importlib.import_module(name.split(".")[0])
        return getattr(mod, "__version__", "installed")
    except Exception:
        return None


def probe_ogbench_env():
    """Build and step one Fig. 4 environment. Needs no dataset download."""
    try:
        import ogbench

        env = ogbench.make_env_and_datasets(
            "cube-double-noisy-singletask-task2-v0", env_only=True
        )
        env.reset(seed=0)
        _, _, _, _, info = env.step(env.action_space.sample())
        env.close()
        if "success" not in info:
            return "the OGBench env does not report `success`"
        return None
    except Exception:
        return traceback.format_exc(limit=4).strip()


def probe_adroit_env():
    """The pen-human evaluation env (optional: notebook 02 only)."""
    try:
        import gymnasium
        import gymnasium_robotics

        gymnasium.register_envs(gymnasium_robotics)
        env = gymnasium.make("AdroitHandPen-v1")
        env.reset(seed=0)
        env.step(env.action_space.sample())
        env.close()
        return None
    except Exception:
        return traceback.format_exc(limit=3).strip()


def probe_gfp_step():
    """Build a tiny GFP agent and take one update. Returns None, or the error."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import jax.numpy as jnp
        import numpy as np

        from gfp_eta.agent import EtaGFPAgent
        from gfp_eta.config import AGENT_DEFAULTS
        from gfp_eta.eta import EtaConfig

        cfg = dict(AGENT_DEFAULTS, batch_size=8, actor_hidden_dims=[8, 8],
                   value_hidden_dims=[8, 8], flow_steps=2)
        r = np.random.default_rng(0)

        def f32(x):
            return jnp.asarray(x, jnp.float32)

        batch = dict(
            observations=f32(r.standard_normal((8, 3))),
            actions=f32(np.clip(r.standard_normal((8, 2)), -0.99, 0.99)),
            next_observations=f32(r.standard_normal((8, 3))),
            rewards=f32(r.standard_normal(8)),
            masks=f32(r.random(8) > 0.1),
        )
        agent = EtaGFPAgent.create(0, batch["observations"], batch["actions"],
                                   dict(cfg), EtaConfig(mode="spread"))
        agent, info = agent.update(batch)
        loss = float(info["actor/actor_loss"])
        return None if np.isfinite(loss) else f"non-finite loss ({loss})"
    except Exception:
        return traceback.format_exc(limit=6).strip()


def main() -> int:
    print("python", sys.version.split()[0])
    missing = []
    for name, spec in REQUIRED.items():
        try:
            importlib.import_module(name)
            print(f"  ok       {name:16s} {version_of(name)}")
        except Exception as exc:
            print(f"  MISSING  {name:16s} ({type(exc).__name__}: {exc})")
            missing.append(spec)
    for name in OPTIONAL:
        v = version_of(name)
        print(f"  {'ok' if v else '-':8s} {name:16s} {v or 'not installed'} (optional)")

    try:
        import jax

        print(f"  jax devices: {jax.devices()}")
        if not any(d.platform == "gpu" for d in jax.devices()):
            print("  !! no GPU visible: Runtime -> Change runtime type -> GPU")
    except Exception:
        pass

    errors = []
    if not missing:
        for label, probe in (("OGBench env", probe_ogbench_env),
                             ("GFP update step", probe_gfp_step)):
            err = probe()
            print(f"  {'ok' if err is None else 'FAILED':8s} {label}")
            if err:
                errors.append(f"{label}:\n{err}")

    if not missing:
        err = probe_adroit_env()
        print(f"  {'ok' if err is None else '-':8s} Adroit pen env (optional, notebook 02)"
              + ("" if err is None else f": {err.splitlines()[-1]}"))

    if missing or errors:
        print("\nNOT READY.")
        for e in errors:
            print("\n" + e)
        if missing:
            print("\nFix (then Runtime -> Restart session, and run again):")
            for spec in missing:
                print(f"  !python -m pip install -q {spec}")
        return 1
    print("\nready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
