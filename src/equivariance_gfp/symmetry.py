from __future__ import annotations

import mujoco
import numpy as np

M = np.diag([1.0, -1.0, 1.0])
XYZ_CENTER = np.array([0.425, 0.0, 0.0])
XYZ_SCALER = 10.0
GRIPPER_SIDES = ("driver", "coupler", "spring_link", "follower")


def mirror_rot(r):
    return M @ r @ M


def mirror_quat_wxyz(q):
    q = np.asarray(q, dtype=np.float64)
    return q * np.array([1.0, -1.0, 1.0, -1.0])


def mirror_twist(v, w):
    return M @ v, -(M @ w)


def mirror_action(a):
    a = np.array(a, dtype=np.float64, copy=True)
    a[..., 1] *= -1.0
    a[..., 3] *= -1.0
    return a


def rot_err(r_target, r):
    e = r_target @ r.T
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, e.reshape(-1))
    v = np.empty(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class ArmMirror:

    def __init__(self, model, site="ur5e/robotiq/pinch", arm_joint_ids=None):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = model.site(site).id
        self.arm_jnt = np.asarray(arm_joint_ids)
        self.qadr = model.jnt_qposadr[self.arm_jnt]
        self.dadr = model.jnt_dofadr[self.arm_jnt]
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.last_iters = 0
        self.last_err = 0.0

    def _fk(self, q_arm, qpos_full=None):
        if qpos_full is not None:
            self.data.qpos[:] = qpos_full
        self.data.qpos[self.qadr] = q_arm
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        p = self.data.site_xpos[self.site_id].copy()
        r = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        return p, r

    def _jac(self):
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site_id)
        return np.vstack([self.jacp[:, self.dadr], self.jacr[:, self.dadr]])

    def linear_guess(self, q):
        q = np.asarray(q, dtype=np.float64)
        return np.array([-q[0] - np.pi, q[1], q[2], q[3], -q[4] - np.pi, -q[5]])

    def solve(self, p_t, r_t, q0, qpos_full=None, iters=100, tol=1e-10, damping=1e-6):
        q = np.array(q0, dtype=np.float64)
        err = np.inf
        for it in range(iters):
            p, r = self._fk(q, qpos_full)
            e = np.concatenate([p_t - p, rot_err(r_t, r)])
            err = float(np.linalg.norm(e))
            if err < tol:
                break
            j = self._jac()
            dq = j.T @ np.linalg.solve(j @ j.T + damping * np.eye(6), e)
            q = q + dq
        self.last_iters = it + 1
        self.last_err = err
        return q

    def mirror_q(self, q, qpos_full=None):
        p, r = self._fk(q, qpos_full)
        return self.solve(M @ p, mirror_rot(r), self.linear_guess(q), qpos_full)

    def mirror_qdot(self, q, qdot, q_m, qpos_full=None):
        self._fk(q, qpos_full)
        j = self._jac()
        tw = j @ qdot
        v, w = mirror_twist(tw[:3], tw[3:])
        self._fk(q_m, qpos_full)
        j_m = self._jac()
        return np.linalg.solve(j_m, np.concatenate([v, w]))


class EnvMirror:

    def __init__(self, env, swap_gripper=True):
        u = env.unwrapped
        self.u = u
        self.model = u._model
        self.kind = "puzzle" if hasattr(u, "_num_rows") else ("cube" if hasattr(u, "_num_cubes") and not hasattr(u, "_num_buttons") else "scene")
        self.arm = ArmMirror(self.model, arm_joint_ids=u._arm_joint_ids)
        self.swap_gripper = swap_gripper
        self.grip_q = {}
        self.grip_v = {}
        for side in ("right", "left"):
            for part in GRIPPER_SIDES:
                j = self.model.joint(f"ur5e/robotiq/{side}_{part}_joint")
                self.grip_q[(side, part)] = int(self.model.jnt_qposadr[j.id])
                self.grip_v[(side, part)] = int(self.model.jnt_dofadr[j.id])
        if self.kind == "cube":
            self.n_obj = u._num_cubes
            self.obj_q = [int(self.model.jnt_qposadr[self.model.joint(f"object_joint_{i}").id]) for i in range(self.n_obj)]
            self.obj_v = [int(self.model.jnt_dofadr[self.model.joint(f"object_joint_{i}").id]) for i in range(self.n_obj)]
        if self.kind == "puzzle":
            self.rows, self.cols = u._num_rows, u._num_cols
            self.n_states = u._num_button_states
            self.perm = np.array([i * self.cols + (self.cols - 1 - j) for i in range(self.rows) for j in range(self.cols)])
            self.btn_q = np.array([self.model.jnt_qposadr[self.model.joint(f"buttonbox_joint_{k}").id] for k in range(self.rows * self.cols)])
            self.btn_v = np.array([self.model.jnt_dofadr[self.model.joint(f"buttonbox_joint_{k}").id] for k in range(self.rows * self.cols)])

    def _gripper(self, qpos_or_qvel, out, table):
        if not self.swap_gripper:
            return
        for part in GRIPPER_SIDES:
            r, l = table[("right", part)], table[("left", part)]
            out[r], out[l] = qpos_or_qvel[l], qpos_or_qvel[r]

    def state(self, qpos, qvel, button_states=None):
        qpos = np.asarray(qpos, dtype=np.float64)
        qvel = np.asarray(qvel, dtype=np.float64)
        qp = qpos.copy()
        qv = qvel.copy()
        q = qpos[self.arm.qadr]
        q_m = self.arm.mirror_q(q, qpos)
        qp[self.arm.qadr] = q_m
        qv[self.arm.dadr] = self.arm.mirror_qdot(q, qvel[self.arm.dadr], q_m, qpos)
        self._gripper(qpos, qp, self.grip_q)
        self._gripper(qvel, qv, self.grip_v)
        bs = None if button_states is None else np.asarray(button_states).copy()
        if self.kind == "cube":
            for i in range(self.n_obj):
                a = self.obj_q[i]
                qp[a:a + 3] = M @ qpos[a:a + 3]
                qp[a + 3:a + 7] = mirror_quat_wxyz(qpos[a + 3:a + 7])
                d = self.obj_v[i]
                v, w = mirror_twist(qvel[d:d + 3], qvel[d + 3:d + 6])
                qv[d:d + 3] = v
                qv[d + 3:d + 6] = w
        elif self.kind == "puzzle":
            qp[self.btn_q] = qpos[self.btn_q[self.perm]]
            qv[self.btn_v] = qvel[self.btn_v[self.perm]]
            if bs is not None:
                bs = np.asarray(button_states)[self.perm].copy()
        else:
            raise ValueError("no mirror for the scene environment")
        return qp, qv, bs

    def obs_blocks(self):
        blocks = dict(joint_pos=slice(0, 6), joint_vel=slice(6, 12), eff_pos=slice(12, 15),
                      eff_yaw=slice(15, 17), gripper_open=slice(17, 18), gripper_contact=slice(18, 19))
        if self.kind == "cube":
            for i in range(self.n_obj):
                o = 19 + 9 * i
                blocks[f"cube{i}_pos"] = slice(o, o + 3)
                blocks[f"cube{i}_quat"] = slice(o + 3, o + 7)
                blocks[f"cube{i}_yaw"] = slice(o + 7, o + 9)
        elif self.kind == "puzzle":
            w = self.n_states + 2
            n = self.rows * self.cols
            blocks["button_state"] = np.concatenate([np.arange(19 + k * w, 19 + k * w + self.n_states) for k in range(n)])
            blocks["button_pos"] = np.array([19 + k * w + self.n_states for k in range(n)])
            blocks["button_vel"] = np.array([19 + k * w + self.n_states + 1 for k in range(n)])
        return blocks

    def obs(self, ob, qpos_full=None):
        ob = np.asarray(ob, dtype=np.float64)
        out = ob.copy()
        q = ob[0:6]
        q_m = self.arm.mirror_q(q, qpos_full)
        out[0:6] = q_m
        out[6:12] = self.arm.mirror_qdot(q, ob[6:12], q_m, qpos_full)
        out[13] = -ob[13]
        out[16] = -ob[16]
        if self.kind == "cube":
            for i in range(self.n_obj):
                o = 19 + 9 * i
                out[o + 1] = -ob[o + 1]
                out[o + 3:o + 7] = mirror_quat_wxyz(ob[o + 3:o + 7])
                out[o + 8] = -ob[o + 8]
        elif self.kind == "puzzle":
            w = self.n_states + 2
            n = self.rows * self.cols
            blk = ob[19:19 + n * w].reshape(n, w)
            out[19:19 + n * w] = blk[self.perm].reshape(-1)
        return out
