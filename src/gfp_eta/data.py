"""Datasets: Minari loading, flattening, caching, and the device-resident copy.

The reference scores and the episode-flattening contract come from the authors'
`upstream/envs/minari_utils.py`, which this module imports rather than copies --
including the authors' comment that Minari's own metadata was missing or wrong
for several datasets, which is why the values are pinned.

Two deviations from the authors' loader, both measured rather than assumed:

* `convert_episodes_to_transitions` here is vectorised per episode instead of
  looping over timesteps; on a 1M-step dataset the authors' loop takes minutes.
  `scripts/selftest.py` checks the two produce identical arrays.
* it also returns `episode_returns` / `episode_lengths`, which are not used for
  training but are unrecoverable once the arrays are concatenated (halfcheetah
  never terminates, so its masks are all 1 and the flat reward array cannot be
  split back into episodes).  They give the quality of the behaviour data on the
  same normalised scale as a policy score.

OGBench (`load_ogbench`) is the benchmark of the authors' own temperature
study (their Fig. 4 / Fig. 6). It is loaded through the authors'
`upstream/envs/env_utils.make_env_and_datasets`, unchanged -- including their
episode monitor and their action clipping -- and only repackaged into the flat
arrays the fused update samples from. `load_dataset` dispatches on the name the
way the authors' `process_env_name` does: `*singletask*` is OGBench.
"""

from __future__ import annotations

import os
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from .upstream import minari_utils

#: the authors' pinned (ref_min, ref_max) per environment family.
MINARI_REF_SCORES = minari_utils.MINARI_DICT_REF_SCORES

TRANSITION_KEYS = (
    "observations",
    "actions",
    "rewards",
    "masks",
    "next_observations",
)


def get_ref_scores(dataset_id, metadata=None):
    """`(ref_min, ref_max)` for a Minari dataset id, the authors' values first."""
    for key, saved in MINARI_REF_SCORES.items():
        if key in dataset_id:
            if metadata is not None and "ref_min_score" in metadata:
                meta = (metadata["ref_min_score"], metadata["ref_max_score"])
                if np.linalg.norm(np.array(meta) - np.array(saved)) > 0.1:
                    warnings.warn(
                        "Minari metadata reference scores disagree with the "
                        "authors' pinned ones; using the pinned values, as the "
                        "reference implementation does."
                    )
            return saved
    if metadata is not None and "ref_min_score" in metadata:
        return (metadata["ref_min_score"], metadata["ref_max_score"])
    raise KeyError(f"no reference scores known for {dataset_id!r}")


def normalized_score(acc_reward, ref_scores):
    """D4RL-style normalised score; 0 = random, 100 = the reference expert."""
    lo, hi = ref_scores
    return 100.0 * (acc_reward - lo) / (hi - lo)


def convert_episodes_to_transitions(episodes):
    """Flatten Minari episodes into flat transition arrays.

    `masks = 1 - terminations`, so the bootstrap term is zeroed at true terminal
    states only and time-limit truncations are still bootstrapped -- the
    standard offline-RL convention, and what the authors' loader does.
    """
    obs, next_obs, acts, rews, masks = [], [], [], [], []
    ep_returns, ep_lengths = [], []
    for ep in episodes:
        n = len(ep.rewards)
        if n == 0:
            continue
        ep_obs = np.asarray(ep.observations)
        ep_rew = np.asarray(ep.rewards)[:n]
        obs.append(ep_obs[:n])
        next_obs.append(ep_obs[1 : n + 1])
        acts.append(np.asarray(ep.actions)[:n])
        rews.append(ep_rew)
        masks.append(1.0 - np.asarray(ep.terminations)[:n].astype(np.float32))
        ep_returns.append(float(ep_rew.sum()))
        ep_lengths.append(n)
    return dict(
        observations=np.concatenate(obs).astype(np.float32),
        next_observations=np.concatenate(next_obs).astype(np.float32),
        actions=np.concatenate(acts).astype(np.float32),
        rewards=np.concatenate(rews).astype(np.float32),
        masks=np.concatenate(masks).astype(np.float32),
        episode_returns=np.asarray(ep_returns, np.float32),
        episode_lengths=np.asarray(ep_lengths, np.int32),
    )


def clip_dataset_actions(transitions, action_clip_eps=1e-5):
    """Clip dataset actions into the open box, as the authors do everywhere.

    It matters for flow matching: an action at exactly +-1 sits on the boundary
    the Euler integration's output is clipped to.
    """
    if action_clip_eps is None:
        return transitions
    out = dict(transitions)
    out["actions"] = np.clip(
        transitions["actions"], -1 + action_clip_eps, 1 - action_clip_eps
    )
    return out


def load_minari(dataset_id, download=True, action_clip_eps=1e-5, cache_dir=None):
    """Load a Minari dataset as flat transitions plus an eval-env factory.

    Returns `(transitions, make_eval_env, info)`.  The flattened arrays are
    cached as one `.npz`, so repeated runs and sweeps pay the cost once.
    """
    import minari

    dataset = minari.load_dataset(dataset_id, download=download)
    ref_scores = get_ref_scores(dataset_id, dataset.storage.metadata)

    cache_path = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir, dataset_id.replace("/", "_") + "_transitions.npz"
        )

    transitions = None
    if cache_path is not None and os.path.exists(cache_path):
        with np.load(cache_path) as z:
            cached = {k: z[k] for k in z.files}
        if "episode_returns" in cached:  # older caches predate the episode stats
            transitions = cached
    if transitions is None:
        transitions = convert_episodes_to_transitions(dataset.iterate_episodes())
        if cache_path is not None:
            np.savez_compressed(cache_path, **transitions)

    transitions = clip_dataset_actions(transitions, action_clip_eps)

    def make_eval_env():
        env = dataset.recover_environment(eval_env=True)
        env.reset()
        return env

    ep_scores = normalized_score(transitions["episode_returns"], ref_scores)
    info = dict(
        dataset_id=dataset_id,
        ref_scores=tuple(float(x) for x in ref_scores),
        n_transitions=int(len(transitions["observations"])),
        n_episodes=int(len(transitions["episode_returns"])),
        ob_dim=int(transitions["observations"].shape[-1]),
        action_dim=int(transitions["actions"].shape[-1]),
        behaviour_score_mean=float(ep_scores.mean()),
        behaviour_score_std=float(ep_scores.std()),
        behaviour_score_max=float(ep_scores.max()),
        behaviour_episode_length_mean=float(transitions["episode_lengths"].mean()),
    )
    return transitions, make_eval_env, info


def make_device_dataset(transitions, dtype=jnp.float32):
    """Move the transitions onto the default device; `(dataset, size)`.

    This is the authors' `dataset_on_gpu=True` fast path: with the data resident
    on the accelerator, `GPU_dataset_sample` can be fused into the compiled
    update step.
    """
    missing = [k for k in TRANSITION_KEYS if k not in transitions]
    if missing:
        raise KeyError(f"transitions is missing keys: {missing}")
    size = int(len(transitions["observations"]))
    dataset = {k: jnp.asarray(transitions[k], dtype=dtype) for k in TRANSITION_KEYS}
    return dataset, size


def sample_batch(rng, dataset, batch_size, dataset_size):
    """Uniform-with-replacement minibatch; the authors' `GPU_dataset_sample`."""
    rng, sample_rng = jax.random.split(rng)
    idxs = jax.random.randint(sample_rng, (batch_size,), 0, dataset_size)
    return jax.tree_util.tree_map(lambda x: x[idxs], dataset), rng


# ---------------------------------------------------------------------------
# OGBench, through the authors' loader
# ---------------------------------------------------------------------------
def is_ogbench(dataset_id):
    """The authors' rule (`utils/log_utils.process_env_name`)."""
    return "singletask" in dataset_id


def load_ogbench(env_name, action_clip_eps=1e-5, cache_dir=None):
    """Load an OGBench single-task dataset with the authors' own factory.

    Returns `(transitions, make_eval_env, info)` with the same contract as
    `load_minari`. Scores are success rates in percent, as in the paper
    (`100 * info["success"]`, the authors' `extract_success_from_eval_info`).

    `cache_dir` is accepted for symmetry and ignored: OGBench keeps its own
    download cache under `~/.ogbench/data`.
    """
    from .upstream import authors_env_tools

    tools = authors_env_tools()
    env, eval_env_creator, train_dataset, val_dataset = tools.make_env_and_datasets(
        tools.BENCHMARK_OGBENCH, env_name, action_clip_eps=action_clip_eps
    )
    env.close()
    transitions = {
        k: np.asarray(train_dataset[k], dtype=np.float32) for k in TRANSITION_KEYS
    }
    info = dict(
        dataset_id=env_name,
        benchmark="OGBench",
        score_unit="success rate (%)",
        n_transitions=int(len(transitions["observations"])),
        n_val_transitions=(
            None if val_dataset is None else int(len(val_dataset["observations"]))
        ),
        ob_dim=int(transitions["observations"].shape[-1]),
        action_dim=int(transitions["actions"].shape[-1]),
        reward_mean=float(transitions["rewards"].mean()),
        frac_terminal=float(1.0 - transitions["masks"].mean()),
    )
    return transitions, eval_env_creator, info


def load_dataset(dataset_id, action_clip_eps=1e-5, cache_dir=None):
    """`load_ogbench` or `load_minari`, by name."""
    if is_ogbench(dataset_id):
        return load_ogbench(dataset_id, action_clip_eps, cache_dir)
    transitions, make_eval_env, info = load_minari(
        dataset_id, action_clip_eps=action_clip_eps, cache_dir=cache_dir
    )
    info.setdefault("benchmark", "Minari")
    info.setdefault("score_unit", "normalised return")
    return transitions, make_eval_env, info
