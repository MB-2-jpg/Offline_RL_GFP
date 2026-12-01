from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from equivariance_gfp.phase0 import DATA, load_raw, make_env
from equivariance_gfp.symmetry import EnvMirror, mirror_action, mirror_quat_wxyz

CASES = [
    ("cube-double-noisy-singletask-task2-v0", "cube-double-noisy-v0"),
    ("puzzle-4x4-play-singletask-task1-v0", "puzzle-4x4-play-v0"),
]


@pytest.mark.parametrize("env_name,ds", CASES)
def test_mirror_twice_is_identity(env_name, ds):
    if not (DATA / f"{ds}-val.npz").exists():
        pytest.skip("dataset not downloaded")
    env = make_env(env_name)
    env.reset(seed=0)
    mir = EnvMirror(env)
    raw = load_raw(f"{ds}-val", 20000)
    idx = np.random.RandomState(0).choice(len(raw["observations"]), 100, replace=False)
    for t in idx:
        qpos, qvel = raw["qpos"][t], raw["qvel"][t]
        bs = raw["button_states"][t] if "button_states" in raw else None
        qp, qv, b1 = mir.state(qpos, qvel, bs)
        qp2, qv2, b2 = mir.state(qp, qv, b1)
        np.testing.assert_allclose(qp2, qpos, atol=1e-7)
        np.testing.assert_allclose(qv2, qvel, atol=1e-6)
        if bs is not None:
            assert np.array_equal(b2, bs)
        ob = raw["observations"][t]
        np.testing.assert_allclose(mir.obs(mir.obs(ob)), ob, atol=1e-5)
        a = raw["actions"][t]
        np.testing.assert_array_equal(mirror_action(mirror_action(a)), a)
    env.close()


def test_quaternion_mirror_is_an_involution():
    q = np.random.RandomState(0).normal(size=(100, 4))
    np.testing.assert_array_equal(mirror_quat_wxyz(mirror_quat_wxyz(q)), q)
