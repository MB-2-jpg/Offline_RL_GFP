"""Configuration: the authors' defaults, their published hyperparameters, presets.

`AGENT_DEFAULTS` is a transcription of the authors' `upstream/config/main.yaml`
(the `agent:` block) and `upstream/config/agent/gfp.yaml`, which this project
reads instead of running Hydra.  `scripts/selftest.py` checks the transcription
against those YAML files key by key, so it cannot silently drift.

`published_hyperparams` reads the authors' own
`upstream/hyperparams/gfp_params.csv`: the per-task `alpha` and
`eta_temperature` behind every number in the paper, for all 64 task groups
(144 tasks).  The whole temperature study starts from the spread in that column.

One deviation, deliberate.  The authors' loader matches CSV rows against the
name built by `utils/log_utils.process_env_name`, which for Minari tasks drops
the family prefix (`mujoco/hopper/simple-v0` becomes `Minari_Env_hopper_simple_v0`)
while the CSV rows keep it (`mujoco_hopper_simple_v0`).  The substring test in
their `hyperparams/hyperparams.py` therefore never fires for the 21 Minari rows.
The matcher here normalises both sides, so the published Minari values are
actually recovered; `selftest.py` asserts every row in the CSV is retrievable.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field, asdict
from typing import Any

from .upstream import UPSTREAM_DIR

# ---------------------------------------------------------------------------
# the authors' agent defaults
# ---------------------------------------------------------------------------
#: from upstream/config/main.yaml (agent block) + upstream/config/agent/gfp.yaml
AGENT_DEFAULTS: dict[str, Any] = dict(
    # main.yaml -> agent
    lr=3e-4,
    batch_size=256,
    actor_hidden_dims=[512, 512, 512, 512],
    value_hidden_dims=[512, 512, 512, 512],
    layer_norm=True,
    actor_layer_norm=False,
    discount=0.99,
    tau=0.005,
    encoder=None,
    # agent/gfp.yaml
    alpha=1.0,
    eta_temperature=1e-3,
    q_agg="mean",
    target_agg="actor",
    guidance_agg="actor",
    flow_steps=10,
    eta_temperature_online=None,
    guidance_fn="softmax",
    normalize_q_loss=True,
    target_use_next=False,
    encode_time_dim=64,
    # main.yaml -> logging
    log_metrics=True,
)

#: the nine Minari Gym-MuJoCo datasets the paper evaluates on.
MINARI_LOCOMOTION = tuple(
    f"mujoco/{env}/{quality}-v0"
    for env in ("hopper", "halfcheetah", "walker2d")
    for quality in ("simple", "medium", "expert")
)

#: the three used by the first notebook: lowest-dimensional, dense reward.
DEFAULT_DATASETS = (
    "mujoco/hopper/simple-v0",
    "mujoco/halfcheetah/simple-v0",
    "mujoco/walker2d/simple-v0",
)

#: the authors' temperature study (paper Sec. 4.2, Fig. 4): two OGBench tasks
#: with highly suboptimal ("noisy") data.
FIG4_TASKS = (
    "puzzle-4x4-noisy-singletask-task3-v0",
    "cube-double-noisy-singletask-task2-v0",
)
#: the same study repeated in their App. B.4 (Fig. 6). The paper names the
#: environments but not the task index; task1 is an assumption.
FIG6_TASKS = (
    "humanoidmaze-medium-stitch-singletask-task1-v0",
    "cube-triple-play-singletask-task1-v0",
)
#: the eta values on the x-axis of Fig. 4 (one per decade).
FIG4_ETA_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
#: the thresholds delta of Fig. 4b/4d, P(g_eta > delta).
FIG4_DELTAS = (0.01, 0.10, 0.25, 0.40, 0.50, 0.75)


# ---------------------------------------------------------------------------
# compute budgets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Preset:
    """A training budget.  Only the budget changes; never the algorithm."""

    name: str
    offline_steps: int
    eval_episodes: int
    eval_interval: int
    log_interval: int
    n_steps_fused: int = 4
    batch_size: int | None = None       # None -> the task's published value
    actor_hidden_dims: list | None = None
    value_hidden_dims: list | None = None
    deviations: str = ""


PRESETS: dict[str, Preset] = {
    # the published setting: upstream/hyperparams/gfp_params.csv says 1e6 steps
    # and batch 1024 for the Minari locomotion tasks; the authors report under
    # 30 min per run on a modern GPU.
    "paper": Preset(
        "paper", 1_000_000, 50, 200_000, 20_000,
        deviations="none (the published budget)",
    ),
    "gpu": Preset(
        "gpu", 200_000, 20, 50_000, 2_000,
        deviations="offline_steps 1e6 -> 2e5, eval episodes 50 -> 20.",
    ),
    "gpu_fast": Preset(
        "gpu_fast", 50_000, 10, 25_000, 1_000,
        deviations="offline_steps 1e6 -> 5e4, eval episodes 50 -> 10. "
        "Rankings only; absolute scores are below the published ones.",
    ),
    "colab": Preset(
        "colab", 25_000, 10, 12_500, 500,
        deviations="offline_steps 1e6 -> 2.5e4, eval episodes 50 -> 10. "
        "Sized for one Colab session; guidance diagnostics converge long "
        "before the scores do.",
    ),
    # --- the OGBench temperature study (Fig. 4). The paper: 1e6 steps,
    # 8 seeds, 100 episodes, final score = mean of the evaluations at 80/90/
    # 100% of training. Batch size comes from the authors' CSV (256 here).
    "fig4_paper": Preset(
        "fig4_paper", 1_000_000, 100, 100_000, 5_000,
        deviations="none in budget (1e6 steps, 100 episodes); seeds as run",
    ),
    "fig4_2e5": Preset(
        "fig4_2e5", 200_000, 50, 50_000, 2_000,
        deviations="offline_steps 1e6 -> 2e5, eval episodes 100 -> 50.",
    ),
    "fig4_1e5": Preset(
        "fig4_1e5", 100_000, 50, 25_000, 1_000,
        deviations="offline_steps 1e6 -> 1e5, eval episodes 100 -> 50. "
        "Ranks temperatures; absolute success rates are below the paper's.",
    ),
    # Minari / D4RL at the paper's budget: 1e6 steps, 100 episodes for the
    # final evaluation, final score = the last evaluation (their main.py).
    "minari_paper": Preset(
        "minari_paper", 1_000_000, 100, 100_000, 5_000,
        deviations="none in budget (1e6 steps, 100 episodes); seeds as run",
    ),
    "smoke": Preset(
        "smoke", 2_000, 4, 2_000, 100,
        batch_size=256,
        actor_hidden_dims=[256, 256, 256],
        value_hidden_dims=[256, 256, 256],
        deviations="a correctness check, NOT an experiment: offline_steps "
        "1e6 -> 2e3, batch 1024 -> 256, hidden 512x4 -> 256x3, eval 50 -> 4. "
        "Runs on a CPU. Scores are meaningless at this budget.",
    ),
}


# ---------------------------------------------------------------------------
# the authors' published per-task hyperparameters
# ---------------------------------------------------------------------------
def _normalise(name: str) -> str:
    """Lowercase, and collapse `/`, `-`, `.` to `_`, for robust matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def _params_path(agent: str = "gfp"):
    return UPSTREAM_DIR / "hyperparams" / f"{agent}_params.csv"


def all_published_hyperparams(agent: str = "gfp") -> list[dict]:
    """Every row of the authors' hyperparameter CSV, typed.

    Returned as plain dicts with floats where the column is numeric, so the
    distribution of the published `eta_temperature` can be looked at directly.
    """
    rows = []
    with open(_params_path(agent)) as f:
        for row in csv.DictReader(f):
            out = dict(row)
            for key in ("alpha", "eta_temperature", "discount"):
                if out.get(key) not in (None, ""):
                    out[key] = float(out[key])
            for key in ("offline_steps", "batch_size", "flow_steps"):
                if out.get(key) not in (None, ""):
                    out[key] = int(out[key])
            out["_key"] = _normalise(out["env_name"])
            rows.append(out)
    return rows


def published_hyperparams(dataset_id: str, agent: str = "gfp") -> dict | None:
    """The authors' tuned settings for a task, or None if the CSV has no row.

    Matching follows the authors' rule -- the CSV's `env_name` must be a
    substring of the task name, and the longest match wins -- applied to
    normalised names so that `mujoco/hopper/simple-v0` finds
    `mujoco_hopper_simple_v0`.
    """
    key = _normalise(dataset_id)
    hits = [r for r in all_published_hyperparams(agent) if r["_key"] in key]
    if not hits:
        return None
    hits.sort(key=lambda r: len(r["_key"]))
    return hits[-1]


def paper_eta(dataset_id: str, agent: str = "gfp") -> float | None:
    """The published `eta_temperature` for a task."""
    row = published_hyperparams(dataset_id, agent)
    return None if row is None else float(row["eta_temperature"])


# ---------------------------------------------------------------------------
# putting a run together
# ---------------------------------------------------------------------------
VABC_TARGET_OBS = {"current": False, "next": True}


@dataclass
class RunConfig:
    """Everything that identifies a run, bar the temperature controller."""

    dataset_id: str = DEFAULT_DATASETS[0]
    seed: int = 0
    preset: str = "smoke"
    # overrides; None means "the authors' published value for this task"
    alpha: float | None = None
    offline_steps: int | None = None
    batch_size: int | None = None
    eval_episodes: int | None = None
    eval_interval: int | None = None
    log_interval: int | None = None
    n_steps_fused: int | None = None
    eval_flow_policy: bool = True
    n_eval_envs: int = 10
    checkpoint_interval: int | None = None   # steps between resumable checkpoints
    save_agent: bool = False                  # keep the trained agent (agent.msgpack)
    target_agg: str | None = None
    vabc_target_obs: str = "current"
    baseline_samples: int = 1
    save_dir: str = "output/runs"
    cache_dir: str = "output/cache"
    tag: str = ""

    def preset_obj(self) -> Preset:
        if self.preset not in PRESETS:
            raise ValueError(
                f"unknown preset {self.preset!r}; expected {sorted(PRESETS)}"
            )
        return PRESETS[self.preset]


def build_agent_config(run_cfg: RunConfig) -> tuple[dict, dict]:
    """`(agent_config, train_config)` for a run.

    The agent config starts from the authors' defaults, takes their published
    per-task `alpha`, `eta_temperature`, `batch_size` and aggregation rules
    where the CSV has them, then applies the preset's budget and the run's
    explicit overrides -- in that order, so an override always wins.
    """
    preset = run_cfg.preset_obj()
    agent = dict(AGENT_DEFAULTS)
    agent["actor_hidden_dims"] = list(AGENT_DEFAULTS["actor_hidden_dims"])
    agent["value_hidden_dims"] = list(AGENT_DEFAULTS["value_hidden_dims"])

    published = published_hyperparams(run_cfg.dataset_id) or {}
    for key in (
        "alpha",
        "eta_temperature",
        "batch_size",
        "discount",
        "flow_steps",
        "q_agg",
        "target_agg",
        "guidance_agg",
    ):
        if key in published:
            agent[key] = published[key]

    offline_steps = preset.offline_steps
    for key in ("batch_size", "actor_hidden_dims", "value_hidden_dims"):
        value = getattr(preset, key)
        if value is not None:
            agent[key] = list(value) if isinstance(value, list) else value

    if run_cfg.alpha is not None:
        agent["alpha"] = float(run_cfg.alpha)
    if run_cfg.batch_size is not None:
        agent["batch_size"] = int(run_cfg.batch_size)
    if run_cfg.offline_steps is not None:
        offline_steps = int(run_cfg.offline_steps)
    if run_cfg.target_agg is not None:
        agent["target_agg"] = run_cfg.target_agg
    if run_cfg.vabc_target_obs not in VABC_TARGET_OBS:
        raise ValueError(
            f"vabc_target_obs must be one of {sorted(VABC_TARGET_OBS)}, "
            f"got {run_cfg.vabc_target_obs!r}"
        )
    agent["target_use_next"] = VABC_TARGET_OBS[run_cfg.vabc_target_obs]
    if int(run_cfg.baseline_samples) < 1:
        raise ValueError(f"baseline_samples must be >= 1, got {run_cfg.baseline_samples}")
    agent["baseline_samples"] = int(run_cfg.baseline_samples)

    train = dict(
        offline_steps=offline_steps,
        n_steps_fused=run_cfg.n_steps_fused or preset.n_steps_fused,
        eval_episodes=run_cfg.eval_episodes or preset.eval_episodes,
        eval_interval=run_cfg.eval_interval or preset.eval_interval,
        log_interval=run_cfg.log_interval or preset.log_interval,
        eval_flow_policy=run_cfg.eval_flow_policy,
        preset=preset.name,
        deviations_from_paper=preset.deviations,
        published_hyperparams={
            k: v for k, v in published.items() if not k.startswith("_")
        },
    )
    return agent, train


def run_name(run_cfg: RunConfig, eta_cfg) -> str:
    """Directory name for a run; injective over what the sweeps vary."""
    parts = [
        run_cfg.dataset_id.replace("/", "_"),
        run_cfg.preset,
        eta_cfg.describe(),
        f"seed{run_cfg.seed}",
    ]
    if run_cfg.tag:
        parts.insert(2, run_cfg.tag)
    if run_cfg.target_agg is not None:
        parts.insert(-1, f"tgt{run_cfg.target_agg}")
    if run_cfg.vabc_target_obs != "current":
        parts.insert(-1, f"vabcobs{run_cfg.vabc_target_obs}")
    if run_cfg.baseline_samples != 1:
        parts.insert(-1, f"K{run_cfg.baseline_samples}")
    return "__".join(parts)


def config_summary(run_cfg: RunConfig, eta_cfg) -> dict:
    """A JSON-serialisable record of a run's configuration."""
    agent, train = build_agent_config(run_cfg)
    return dict(
        run_name=run_name(run_cfg, eta_cfg),
        run_config=asdict(run_cfg),
        agent_config=agent,
        train_config=train,
        eta_config=asdict(eta_cfg) if hasattr(eta_cfg, "__dataclass_fields__")
        else dict(eta_cfg),
        paper_eta=paper_eta(run_cfg.dataset_id),
    )


# ---------------------------------------------------------------------------
# the authors' published scores, for reference lines
# ---------------------------------------------------------------------------
#: files in upstream/results/per_task/, by the label used in the figures.
PUBLISHED_SCORE_FILES = {
    "GFP actor (paper)": "gfp-actor_per_task_results.csv",
    "GFP VaBC (paper)": "gfp-vabc_per_task_results.csv",
    "FQL (paper)": "fql-actor_per_task_results.csv",
    "ReBRAC (paper)": "rebrac_per_task_results.csv",
}


def published_scores(task: str) -> dict:
    """The authors' reported score for a task: `{label: (mean, std, n_seeds)}`.

    Read from `upstream/results/per_task/*.csv`, the numbers behind the paper's
    tables (8 seeds, 1e6 steps, each at the method's own tuned
    hyperparameters). These are what Fig. 4 draws as the FQL / ReBRAC lines.
    """
    import ast

    key = _normalise(task)
    out = {}
    for label, fname in PUBLISHED_SCORE_FILES.items():
        path = UPSTREAM_DIR / "results" / "per_task" / fname
        if not path.exists():
            continue
        with open(path) as f:
            for row in csv.DictReader(f):
                if _normalise(row["task_name"]) == key:
                    vals = ast.literal_eval(row["all_values"])
                    out[label] = (float(row["mean"]), float(row["std"]), len(vals))
                    break
    return out
