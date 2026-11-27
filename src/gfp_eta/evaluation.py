"""Policy evaluation by environment rollout.

Reduced from the authors' `upstream/utils/evaluation.py`.  Their own
`evaluate_parallel` needs a vector env that accepts a `reset_mask` option,
which the Minari MuJoCo envs do not, so the vectorised variant here uses
gymnasium's `SyncVectorEnv` with the same contract.  Evaluation
is deterministic in the same sense as the reference: GFP's actor is a
deterministic map of its input noise z, so "sampling" at evaluation time means
drawing one z per step and clipping the action to the box.

For OGBench the authors' evaluators are used as they are
(`OGBenchEvaluator`, below): their `evaluate_parallel`, driven by a vector env
with autoreset disabled exactly as their `main.py` builds it, and their
`extract_success_from_eval_info` for the score (success rate in percent).

Two functions for Minari, same contract:
  * `evaluate`        -- one episode at a time; simple, and the reference point.
  * `evaluate_vector` -- `n_envs` episodes in lockstep, one policy call per step.
                         This is the role of the reference's `evaluate_parallel`.
                         Used by the training loop.
"""

import jax
import numpy as np

from .data import normalized_score


def _summarise(returns, lengths, ref_scores):
    returns = np.asarray(returns, dtype=float)
    scores = normalized_score(returns, ref_scores)
    return dict(
        acc_reward=float(returns.mean()),
        acc_reward_std=float(returns.std()),
        normalized_score=float(scores.mean()),
        normalized_score_std=float(scores.std()),
        episode_length=float(np.mean(lengths)),
        n_episodes=int(len(returns)),
    )


def evaluate(
    agent_fn,
    env,
    ref_scores,
    num_eval_episodes=10,
    seed=None,
    max_episode_steps=None,
):
    """Roll out `agent_fn` for `num_eval_episodes` episodes, one at a time.

    Args:
        agent_fn: `agent.sample_actions` (the one-step actor) or
            `agent.sample_flow_actions` (the multi-step VaBC policy).
        env: a gymnasium environment.
        ref_scores: `(ref_min, ref_max)` for normalisation.
        num_eval_episodes: number of episodes to average over.
        seed: base seed; episode i resets with `seed + i`, so the actor and the
            VaBC policy are compared on identical initial states.
    """
    rng = jax.random.PRNGKey(
        np.random.randint(0, 2**31 - 1) if seed is None else seed
    )
    returns, lengths = [], []
    for i in range(num_eval_episodes):
        reset_kwargs = {} if seed is None else {"seed": int(seed) + i}
        observation, _ = env.reset(**reset_kwargs)
        done, acc_reward, step = False, 0.0, 0
        while not done:
            rng, key = jax.random.split(rng)
            action = np.clip(
                np.asarray(agent_fn(observations=observation, seed=key)), -1, 1
            )
            observation, reward, terminated, truncated, _ = env.step(action)
            acc_reward += float(reward)
            step += 1
            done = terminated or truncated
            if max_episode_steps is not None and step >= max_episode_steps:
                done = True
        returns.append(acc_reward)
        lengths.append(step)
    return _summarise(returns, lengths, ref_scores)


def evaluate_vector(
    agent_fn,
    make_env,
    ref_scores,
    num_eval_episodes=10,
    n_envs=None,
    seed=None,
    max_episode_steps=1000,
):
    """Vectorised evaluation: one policy call drives `n_envs` episodes.

    The win is batching rather than multi-process stepping.  The VaBC policy
    needs `flow_steps` network evaluations per action, so dividing the number of
    policy calls by `n_envs` removes most of the evaluation cost.

    Gymnasium's vector envs autoreset after a termination, so each
    sub-environment is marked inactive once its *first* episode ends and its
    later steps are discarded.  Every episode is therefore counted exactly once,
    and a short episode cannot be double-counted.
    """
    import gymnasium

    n_envs = num_eval_episodes if n_envs is None else n_envs
    if num_eval_episodes % n_envs:
        raise ValueError(
            f"num_eval_episodes ({num_eval_episodes}) must be a multiple of "
            f"n_envs ({n_envs})"
        )
    rng = jax.random.PRNGKey(
        np.random.randint(0, 2**31 - 1) if seed is None else seed
    )
    envs = gymnasium.vector.SyncVectorEnv([make_env] * n_envs)
    returns, lengths = [], []
    try:
        for rep in range(num_eval_episodes // n_envs):
            reset_kwargs = {} if seed is None else {"seed": int(seed) + rep * n_envs}
            observations, _ = envs.reset(**reset_kwargs)
            active = np.ones(n_envs, dtype=bool)
            acc = np.zeros(n_envs)
            steps = np.zeros(n_envs, dtype=int)
            for _ in range(max_episode_steps):
                rng, key = jax.random.split(rng)
                actions = np.clip(
                    np.asarray(agent_fn(observations=observations, seed=key)), -1, 1
                )
                observations, rewards, terminated, truncated, _ = envs.step(actions)
                acc += np.asarray(rewards) * active
                steps += active
                active &= ~(np.asarray(terminated) | np.asarray(truncated))
                if not active.any():
                    break
            returns.extend(acc.tolist())
            lengths.extend(steps.tolist())
    finally:
        envs.close()
    return _summarise(returns, lengths, ref_scores)


class OGBenchEvaluator:
    """The authors' OGBench evaluation, with the vector env built once per run.

    Their `main.py` wraps `n_eval_envs` copies of the eval env in a gymnasium
    `AsyncVectorEnv(autoreset_mode=DISABLED)` and calls
    `utils.evaluation.evaluate_parallel`, which resets finished sub-envs with a
    `reset_mask`. The same function is called here; the one change is
    `SyncVectorEnv` instead of `AsyncVectorEnv`, because forking worker
    processes after JAX has initialised CUDA is unreliable on Colab. The
    batching -- one policy call drives all sub-envs -- is what makes the
    parallel evaluator fast, and it is kept.

    If the vector env cannot be built (an old gymnasium without
    `AutoresetMode`), it falls back to the authors' serial `evaluate`.
    """

    def __init__(self, make_eval_env, num_eval_episodes=50, n_envs=10):
        import gymnasium

        from .upstream import authors_env_tools

        self.tools = authors_env_tools()
        self.num_eval_episodes = int(num_eval_episodes)
        self.n_envs = int(n_envs)
        self.mode = "parallel"
        if self.n_envs < 2 or self.num_eval_episodes % self.n_envs:
            self.mode = "serial"
        self.envs = self.env = None
        if self.mode == "parallel":
            try:
                self.envs = gymnasium.vector.SyncVectorEnv(
                    [make_eval_env] * self.n_envs,
                    autoreset_mode=gymnasium.vector.AutoresetMode.DISABLED,
                )
            except (AttributeError, TypeError) as exc:
                print(f"    (vector eval unavailable: {exc}; evaluating serially)")
                self.mode = "serial"
        if self.mode == "serial":
            self.env = make_eval_env()

    def __call__(self, agent_fn, seed=0):
        # the authors' evaluators draw their seeds from np.random; fixing it
        # makes the actor and the VaBC policy face the same initial states.
        np.random.seed(int(seed) % (2**32 - 1))
        if self.mode == "parallel":
            stats, _, _ = self.tools.evaluate_parallel(
                agent_fn=agent_fn,
                envs=self.envs,
                num_eval_episodes=self.num_eval_episodes,
                n_eval_envs=self.n_envs,
            )
        else:
            stats, _, _ = self.tools.evaluate(
                agent_fn=agent_fn,
                env=self.env,
                num_eval_episodes=self.num_eval_episodes,
            )
        success = float(
            self.tools.extract_success_from_eval_info(
                self.tools.BENCHMARK_OGBENCH, stats
            )
        )
        return dict(
            normalized_score=success,       # the paper's score: success rate in %
            normalized_score_std=float("nan"),
            success_rate=success / 100.0,
            episode_length=float(stats.get("episode.length", np.nan)),
            n_episodes=self.num_eval_episodes,
            eval_mode=self.mode,
        )

    def close(self):
        for e in (self.envs, self.env):
            if e is not None:
                try:
                    e.close()
                except Exception:
                    pass
