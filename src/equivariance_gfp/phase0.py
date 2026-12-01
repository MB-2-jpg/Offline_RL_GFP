from __future__ import annotations

import json
import os
import pathlib
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import mujoco
import numpy as np
import ogbench

from equivariance_gfp.symmetry import M, EnvMirror, mirror_action, mirror_rot

DATA = pathlib.Path.home() / ".ogbench" / "data"


def make_env(name):
    return ogbench.make_env_and_datasets(name, env_only=True)


def load_raw(dataset_name, n_max=None):
    d = np.load(DATA / f"{dataset_name}.npz")
    keys = [k for k in ("observations", "actions", "terminals", "qpos", "qvel", "button_states") if k in d.files]
    out = {k: d[k][:n_max] if n_max else d[k][...] for k in keys}
    return out


def body_names(model):
    return [model.body(i).name for i in range(model.nbody)]


def geometry_check(env, mir, raw, idx):
    model = mir.model
    data = mujoco.MjData(model)
    names = body_names(model)
    swap = {n: n.replace("right", "@").replace("left", "right").replace("@", "left") for n in names}
    groups = dict(arm=[i for i, n in enumerate(names) if n.startswith("ur5e/") and "robotiq" not in n],
                  gripper=[i for i, n in enumerate(names) if "robotiq" in n])
    res = {f"{g}_{opt}": [] for g in groups for opt in ("swap", "noswap")}
    site = mir.arm.site_id
    site_err, ik_err = [], []
    for t in idx:
        qpos, qvel = raw["qpos"][t], raw["qvel"][t]
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        xp = data.xpos.copy()
        p0 = data.site_xpos[site].copy()
        r0 = data.site_xmat[site].reshape(3, 3).copy()
        for opt, sw in (("swap", True), ("noswap", False)):
            mir.swap_gripper = sw
            qp, _, _ = mir.state(qpos, qvel, raw["button_states"][t] if "button_states" in raw else None)
            ik_err.append(mir.arm.last_err)
            data.qpos[:] = qp
            mujoco.mj_kinematics(model, data)
            xm = data.xpos.copy()
            for g, ids in groups.items():
                d = []
                for i in ids:
                    j = model.body(swap[names[i]]).id if sw else i
                    d.append(np.linalg.norm(xm[j] - M @ xp[i]))
                res[f"{g}_{opt}"].append(np.max(d))
            if sw:
                site_err.append(np.linalg.norm(data.site_xpos[site] - M @ p0)
                                + np.linalg.norm(data.site_xmat[site].reshape(3, 3) - mirror_rot(r0)))
    lin = []
    for t in idx[:200]:
        q = raw["qpos"][t][mir.arm.qadr]
        p0, r0 = mir.arm._fk(q, raw["qpos"][t])
        p1, _ = mir.arm._fk(mir.arm.linear_guess(q), raw["qpos"][t])
        lin.append(np.linalg.norm(p1 - M @ p0))
    mir.swap_gripper = True
    out = {k: dict(median=float(np.median(v)), max=float(np.max(v))) for k, v in res.items()}
    out["pinch_pose_err_max"] = float(np.max(site_err))
    out["ik_residual_max"] = float(np.max(ik_err))
    out["linear_joint_map_pinch_err_m"] = dict(median=float(np.median(lin)), max=float(np.max(lin)))
    return out


def set_state(u, qpos, qvel, bs):
    if bs is not None:
        u.set_state(qpos, qvel, bs)
    else:
        u.set_state(qpos, qvel)


def dynamics_check(env, mir, raw, idx):
    u = env.unwrapped
    env.reset(seed=0)
    blocks = mir.obs_blocks()
    obs = raw["observations"]
    step = {k: [] for k in blocks}
    sym = {k: [] for k in blocks}
    cons = {k: [] for k in blocks}
    repro = {k: [] for k in blocks}
    ok = 0
    tgt_pos, tgt_rot, contact = [], [], []
    t0 = time.time()
    for t in idx:
        qpos, qvel = raw["qpos"][t], raw["qvel"][t]
        bs = raw["button_states"][t] if "button_states" in raw else None
        a = raw["actions"][t]
        set_state(u, qpos, qvel, bs)
        u._reset_next_step = False
        ob1, _, _, _, _ = env.step(a)
        tp1 = u._target_effector_pose.translation().copy()
        tr1 = u._target_effector_pose.rotation().as_matrix().copy()
        contact.append(float(obs[t][18] > 0.01))
        qp, qv, bsm = mir.state(qpos, qvel, bs)
        set_state(u, qp, qv, bsm)
        mujoco.mj_rnePostConstraint(u._model, u._data)
        ob_m0 = u.compute_observation()
        ob_g0 = mir.obs(obs[t])
        u._reset_next_step = False
        ob2, _, _, _, _ = env.step(mirror_action(a))
        tgt_pos.append(np.linalg.norm(u._target_effector_pose.translation() - M @ tp1))
        tgt_rot.append(np.abs(u._target_effector_pose.rotation().as_matrix() - mirror_rot(tr1)).max())
        ob_g1 = mir.obs(ob1)
        for k, sl in blocks.items():
            step[k].append(np.abs(obs[t + 1][sl] - obs[t][sl]).mean())
            sym[k].append(np.abs(ob2[sl] - ob_g1[sl]).mean())
            cons[k].append(np.abs(ob_m0[sl] - ob_g0[sl]).mean())
            repro[k].append(np.abs(ob1[sl] - obs[t + 1][sl]).mean())
        ok += 1
    rows = {}
    contact = np.asarray(contact, bool)
    for k in blocks:
        s = float(np.mean(step[k]))
        sk = np.asarray(sym[k])
        rows[k] = dict(step=s, sym=float(np.mean(sk)), sym_rel=float(np.mean(sk) / max(s, 1e-12)),
                       sym_rel_median=float(np.median(sk) / max(s, 1e-12)),
                       sym_rel_p95=float(np.quantile(sk / max(s, 1e-12), 0.95)),
                       sym_rel_free=float(np.mean(sk[~contact]) / max(s, 1e-12)) if (~contact).any() else None,
                       sym_rel_contact=float(np.mean(sk[contact]) / max(s, 1e-12)) if contact.any() else None,
                       map_consistency=float(np.mean(cons[k])),
                       repro=float(np.mean(repro[k])), repro_rel=float(np.mean(repro[k]) / max(s, 1e-12)))
    return dict(n=ok, seconds=time.time() - t0, frac_contact=float(contact.mean()),
                target_pos_err_max=float(np.max(tgt_pos)), target_rot_err_max=float(np.max(tgt_rot)),
                blocks=rows)


def scene_symmetry(env, tol=2e-3):
    model = env.unwrapped._model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geoms = []
    for i in range(model.ngeom):
        name = model.geom(i).name
        body = model.body(model.geom_bodyid[i]).name
        if body.startswith("ur5e/") or model.geom_bodyid[i] == 0 and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        if body.startswith("object_") or body.startswith("ur5e"):
            continue
        geoms.append((i, body, name, model.geom_type[i], model.geom_size[i].copy(), data.geom_xpos[i].copy()))
    unmatched = []
    for i, body, name, gt, size, pos in geoms:
        mp = M @ pos
        hit = any(gt2 == gt and np.allclose(s2, size, atol=tol) and np.linalg.norm(p2 - mp) < tol
                  for _, _, _, gt2, s2, p2 in geoms)
        if not hit:
            unmatched.append(dict(body=body, geom=name, pos=[round(float(x), 3) for x in pos]))
    u = env.unwrapped
    bounds = {k: getattr(u, k).tolist() for k in ("_workspace_bounds", "_arm_sampling_bounds",
                                                   "_object_sampling_bounds", "_target_sampling_bounds")}
    sym_bounds = {k: bool(np.isclose(np.asarray(v)[0][1], -np.asarray(v)[1][1])) for k, v in bounds.items()}
    return dict(n_static_geoms=len(geoms), n_unmatched=len(unmatched), unmatched=unmatched[:25],
                bounds=bounds, bounds_symmetric_in_y=sym_bounds)


def reachability(env, mir, n=400, seed=0):
    rs = np.random.RandomState(seed)
    u = env.unwrapped
    lo, hi = u._workspace_bounds
    home = u._home_qpos
    res = []
    from ogbench.manipspace import lie
    for _ in range(n):
        p = rs.uniform(lo, hi)
        p[2] = rs.uniform(0.05, hi[2])
        yaw = rs.uniform(-np.pi, np.pi)
        r = (lie.SO3.from_z_radians(yaw) @ u._effector_down_rotation).as_matrix()
        e = []
        for pp, rr in ((p, r), (M @ p, mirror_rot(r))):
            mir.arm.solve(pp, rr, home, iters=200)
            e.append(mir.arm.last_err)
        res.append(e)
    res = np.asarray(res)
    ok = res < 1e-6
    return dict(n=n, reach_original=float(ok[:, 0].mean()), reach_mirror=float(ok[:, 1].mean()),
                agree=float((ok[:, 0] == ok[:, 1]).mean()))


def goal_invariance_cube(env):
    out = []
    for k, ti in enumerate(env.unwrapped.task_infos, 1):
        g = ti["goal_xyzs"]
        gm = (M @ g.T).T
        same = bool(np.allclose(gm, g, atol=1e-9))
        perm = bool(all(any(np.allclose(x, y, atol=1e-9) for y in g) for x in gm))
        init = ti["init_xyzs"]
        im = (M @ init.T).T
        out.append(dict(task=k, name=ti["task_name"], goal_invariant=same, goal_invariant_up_to_cube_swap=perm,
                        init_invariant=bool(np.allclose(im, init, atol=1e-9)),
                        goal=g.tolist()))
    return out


def goal_invariance_puzzle(env, mir):
    out = []
    for k, ti in enumerate(env.unwrapped.task_infos, 1):
        g = np.asarray(ti["goal_button_states"]).reshape(-1)
        i0 = np.asarray(ti["init_button_states"]).reshape(-1)
        out.append(dict(task=k, name=ti["task_name"], goal_invariant=bool(np.array_equal(g[mir.perm], g)),
                        init_invariant=bool(np.array_equal(i0[mir.perm], i0))))
    return out


def scene_goals(env):
    out = []
    for k, ti in enumerate(env.unwrapped.task_infos, 1):
        out.append(dict(task=k, name=ti["task_name"], goal={kk: (np.asarray(v).tolist() if hasattr(v, "__len__") else v)
                                                            for kk, v in ti["goal"].items()}))
    return out


def main(out_path="equivariance/results/phase0.json", n=1000):
    rs = np.random.RandomState(0)
    report = {}
    for env_name, ds in (("cube-double-noisy-singletask-task2-v0", "cube-double-noisy-v0"),
                         ("puzzle-4x4-play-singletask-task1-v0", "puzzle-4x4-play-v0")):
        env = make_env(env_name)
        env.reset(seed=0)
        mir = EnvMirror(env)
        raw = load_raw(ds)
        valid = np.where(raw["terminals"][:-1] == 0)[0]
        idx = rs.choice(valid, n, replace=False)
        t0 = time.time()
        rep = dict(geometry=geometry_check(env, mir, raw, idx[:300]))
        print(env_name, "geometry", json.dumps(rep["geometry"]), f"{time.time() - t0:.0f}s", flush=True)
        rep["dynamics"] = dynamics_check(env, mir, raw, idx)
        dy = rep["dynamics"]
        print(f"  commanded target pose: max pos err {dy['target_pos_err_max']:.2e} m, rot err {dy['target_rot_err_max']:.2e}; "
              f"contact frac {dy['frac_contact']:.2f}", flush=True)
        for k, v in rep["dynamics"]["blocks"].items():
            print(f"  {k:16s} step {v['step']:.4f}  rel mean {v['sym_rel']:.3f} med {v['sym_rel_median']:.3f} "
                  f"free {v['sym_rel_free'] if v['sym_rel_free'] is None else round(v['sym_rel_free'], 3)} "
                  f"contact {v['sym_rel_contact'] if v['sym_rel_contact'] is None else round(v['sym_rel_contact'], 3)} "
                  f"(p95 {v['sym_rel_p95']:.3f})  map {v['map_consistency']:.2e}  repro_rel {v['repro_rel']:.3f}", flush=True)
        rep["scene"] = scene_symmetry(env)
        rep["reach"] = reachability(env, mir)
        print("  scene", rep["scene"]["n_unmatched"], "/", rep["scene"]["n_static_geoms"], "unmatched;",
              rep["scene"]["bounds_symmetric_in_y"], rep["reach"], flush=True)
        if mir.kind == "cube":
            rep["goals"] = goal_invariance_cube(env)
        else:
            rep["goals"] = goal_invariance_puzzle(env, mir)
        for g in rep["goals"]:
            print("  ", {k: v for k, v in g.items() if k != "goal"}, flush=True)
        report[env_name] = rep
        env.close()
    env = make_env("scene-play-singletask-task2-v0")
    env.reset(seed=0)
    report["scene-play-singletask-task2-v0"] = dict(scene=scene_symmetry(env), goals=scene_goals(env))
    print("scene: unmatched", report["scene-play-singletask-task2-v0"]["scene"]["n_unmatched"], "/",
          report["scene-play-singletask-task2-v0"]["scene"]["n_static_geoms"], flush=True)
    for u in report["scene-play-singletask-task2-v0"]["scene"]["unmatched"][:12]:
        print("   ", u, flush=True)
    env.close()
    env = make_env("cube-double-play-singletask-task2-v0")
    report["cube-double-play-singletask-task2-v0"] = dict(goals=goal_invariance_cube(env))
    env.close()
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_path).write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
