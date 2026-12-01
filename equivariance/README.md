# Mirror symmetry for GFP on OGBench manipulation

Status: **phase 0 done. Verdict: broken under the 5 % rule for cube and puzzle (residual 10 to 16 % of a step, caused by the arm), broken geometrically for scene.** Phase 1 has not started; it needs a decision (end of this file).

Code: `src/equivariance_gfp/` (`symmetry.py` the group action, `phase0.py` the checks, `test_symmetry.py`). Raw numbers: `results/phase0.json`. Reproduce: `python src/equivariance_gfp/phase0.py`.

## 1. Layouts (OGBench 1.1.5, `manipspace`)

**Action** (5-D, normalised to [-1, 1]; `ManipSpaceEnv.set_control`): effector delta x, y, z (x 0.05 m), delta yaw (x 0.3 rad), delta gripper opening. Confirmed. The command is an absolute target pose (current pinch pose + delta, clipped to symmetric workspace bounds, yaw clipped to [-pi, pi]); a differential-IK controller turns it into joint targets for a joint-space PD controller (gains 4500 to 500), integrated for 25 physics steps of 2 ms.

**Observation** (`compute_observation`; xyz are `(p - (0.425, 0, 0)) * 10`):

| index | cube-double (37) | puzzle-4x4 (83) |
|---|---|---|
| 0-5 | arm joint angles | same |
| 6-11 | arm joint velocities | same |
| 12-14 | pinch (effector) position | same |
| 15-16 | cos, sin of effector yaw | same |
| 17 | gripper opening x 3 | same |
| 18 | gripper contact = norm of the **right** pad's contact force / 50, clipped | same |
| 19+ | per cube: position (3), quaternion wxyz (4), cos/sin yaw (2) | per button: one-hot state (2), slide position x 120, slide velocity |

**Simulator state**: `qpos` = arm (6) + gripper (8: right/left driver, coupler, spring link, follower) + objects (free joints, or button slides). The datasets store `qpos`, `qvel` (and `button_states`), so g.s can be set exactly.

**Rewards in the singletask datasets** (`ogbench/relabel_utils.py::relabel_dataset`): `r = (#satisfied sub-goals) - (#sub-goals)`, `mask = 1 - all(satisfied)`, computed from the `qpos` / `button_states` of the **current** state s, not of s'. The online environment computes its reward after the step, from s'. This is relevant to phase 1 (section 6).

## 2. The group action (mirror M = diag(1, -1, 1), the plane y = 0)

y = 0 contains the arm base (world origin) and the table's centre line (x = 0.425).

| component | g acts as | how it was obtained |
|---|---|---|
| action | (dx, -dy, dz, -dyaw, dgrip) | `set_control`: the target is current pose + delta, so the deltas mirror like positions and yaws; all clips are symmetric |
| effector position | (x, -y, z) | definition |
| effector yaw | yaw -> -yaw, i.e. (cos, -sin) | for R = Rz(yaw) Rx(pi), M R M = Rz(-yaw) Rx(pi); checked on 20k random rotations with OGBench's own `compute_yaw_radians` (error 0) |
| cube position, quaternion | (x, -y, z); (w, x, y, z) -> (w, -x, y, -z) | the rotation part must be M R M (a proper rotation); this quaternion map equals it exactly (checked) |
| cube velocity (free joint) | v -> M v; omega -> -M omega (also in the body frame) | angular velocity is a pseudo-vector |
| cube yaw | (cos, -sin) | same formula as the effector |
| gripper (8 joints) | **swap right <-> left**, no sign change | without the swap the finger bodies land 11 to 15 cm from their mirror images; with it, 1e-10 m |
| gripper opening | unchanged | driver joint angle |
| gripper contact | unchanged, **approximation**: the mirror of the right pad is the left pad, whose force is not observed | |
| puzzle buttons | button (i, j) -> (i, 3 - j) for state, slide position and velocity | the grid is centred on y = 0, and the "press toggles itself and its 4 neighbours" rule commutes with column reversal |
| **arm joints** | **q' = IK(M-mirrored pinch pose)**, on the branch reached from the initial guess (-q1 - pi, q2, q3, q4, -q5 - pi, -q6); velocities q'dot = J(q')^-1 (M v, -M omega), where (v, omega) = J(q) qdot is the pinch twist | see below |

**Why the arm joints have no sign-flip map.** For a planar arm, mirroring would flip the two vertical-axis joints (shoulder pan q1, wrist 2 q5) and the tool roll q6, and leave the three pitch joints (q2, q3, q4) unchanged. The UR5e is not planar: its links have lateral offsets of +0.138, -0.131 and +0.127 m along the joint axes (net 0.134 m), so the arm is chiral. The sign-flip map above puts the pinch site **0.268 m** (= 2 x 0.134) from the mirrored pose. The pinch pose itself can be mirrored exactly with a different joint vector, found by damped Newton IK on the pinch site (pose residual below 1e-10 m, 400/400 random workspace poses reachable on both sides). But the **arm links are then not mirror images** of the original (max link deviation 0.26 to 0.29 m). The link geometry does not touch objects, but its inertia enters the dynamics.

Tests (`pytest src/equivariance_gfp/test_symmetry.py`, 3 passed): g applied twice is the identity on qpos, qvel, button states, observations and actions (100 states per environment).

## 3. Empirical test of the dynamics

1000 random dataset transitions per environment (cube-double-noisy, puzzle-4x4-play). For each: set the simulator to s (qpos, qvel), apply a, get s1; set it to g.s, apply g.a, get s2; residual = |s2 - g.s1| per observation block. The test is simulator against simulator, so dataset quirks don't enter. Residuals are shown relative to the typical one-step change (mean |s_{t+1} - s_t| in the dataset). For scale, "replay" is how well the simulator reproduces the dataset's own next state from the stored (qpos, qvel, a): the solver warm start is not stored, so even the original transition is not reproduced exactly.

**Residual / one-step change (mean; median; mean on transitions with vs without gripper contact)**

| block | cube-double: mean | median | no contact / contact | replay | puzzle-4x4: mean | median | replay |
|---|---|---|---|---|---|---|---|
| joint angles | **0.53** | 0.16 | 0.74 / 0.25 | 0.09 | **0.14** | 0.13 | 0.01 |
| joint velocities | 0.13 | 0.08 | 0.12 / 0.14 | 0.08 | **0.22** | 0.20 | 0.03 |
| effector position | **0.16** | 0.15 | 0.15 / 0.19 | 0.10 | **0.10** | 0.08 | 0.02 |
| effector yaw | 0.40 | 0.17 | 0.40 / 0.40 | 0.08 | 0.17 | 0.11 | 0.02 |
| gripper opening | 0.02 | 0.00 | | 0.13 | 0.002 | 0.001 | 0.03 |
| gripper contact | 0.26 | 0.00 | | 0.26 | 0.13 | 0.01 | 0.11 |
| cube 0 / 1 position | 0.17 / 0.18 | 0.00 | 0.05 / 0.34 | 0.12 | | | |
| cube 0 / 1 quaternion | 0.36 / 0.41 | 0.00 | 0.27 / 0.53 | 0.30 to 0.36 | | | |
| button state | | | | | 0.000 | 0 | 0 |
| button position | | | | | 0.011 | 0 | 0.012 |
| button velocity | | | | | 0.14 | 0 | 0.16 |

(The 0.53 mean for cube-double joint angles comes from a few outliers: a fresh sample of 400 transitions gives 0.24, with no 2-pi wraps. The median, 0.16, is the representative figure. Most of the joint residual sits in the three wrist joints, q4 to q6, at 5 to 10 times the shoulder and elbow.)

**Where the residual comes from.** The controller's commanded target pose is mirror-symmetric to 5e-9 m / 2e-8 rad, and the differential IK reaches its target equally well in both arm configurations (median 3e-6 m in both). The residual is the same whether the arm starts with the dataset's velocity or at rest (0.0070 vs 0.0074 in obs units). So it is the **joint-space PD tracking of a chiral arm**: within one 50 ms control step, the mirrored configuration, with different joint angles and inertia, tracks the same mirrored target along a different transient. It is a property of the robot, not of the map.

Objects inherit it. The buttons, which are only touched, are symmetric to about 1 %. The cubes are symmetric to about 5 % of a step when not touched, and 30 to 60 % during grasps.

**Map consistency** (observation-level map vs the observation the simulator computes at g.s): exact (below 1e-6) for every block except gripper contact (0.06, the unobserved left pad) and cube yaw (0.08 to 0.09). The second is a dataset quirk: in 10 to 17 % of cube-double states, the stored cos/sin yaw differ from what OGBench 1.1.5 computes from the stored quaternion (max 2.4). 60 % of cube states are tilted, resting on another face, where a yaw angle is ill-defined.

## 4. Static geometry

| | cube-double | puzzle-4x4 | scene |
|---|---|---|---|
| static geoms with a mirror twin (same type, size, at M.pos, tol 2 mm) | 4 / 4 (walls) | 196 / 196 (walls, button boxes) | **28 / 77** |
| workspace, arm-start, object-start, target bounds symmetric in y | yes | yes | yes |
| random poses reachable / mirror reachable | 400 / 400 | 400 / 400 | |

Scene: the drawer is centred at y = -0.24 to -0.51 and the window at y = +0.3; nothing sits at their mirror positions (49 unmatched geoms, all drawer, window and button parts). **Scene is not mirror-symmetric at all.**

## 5. Goals of the singletask tasks

| env | task | goal invariant under g | up to swapping the two cubes |
|---|---|---|---|
| cube-double | 1 single_pnp | no | no |
| | 2 double_pnp1 | no | no |
| | 3 double_pnp2 | no | **yes** |
| | 4 swap | no | **yes** |
| | 5 stack | **yes** (goal at y = 0) | yes |
| scene | 1 to 5 | no mirror exists (drawer and window have no mirror image) | |
| puzzle-4x4 (for reference) | 1, 2, 4, 5 | **yes** | |
| | 3 | no | |

cube-double-play has the same five tasks as cube-double-noisy.

## 6. Verdict (rule: exact; approximate = residual below 5 % of the step; otherwise broken)

| env | verdict | why |
|---|---|---|
| cube-double | **broken** (approximate at about 15 %) | arm: 13 to 16 % (median) of a step on joints and effector; cubes 30 to 60 % during contact |
| puzzle-4x4 | **broken** (approximate at about 10 %) | arm: 8 to 20 % of a step; buttons about 1 % |
| scene | **broken** | the scene itself is not symmetric |

Under the stated rule every environment is dropped, so **phase 1 has no environment to run on.** Everything in the mirror map is exact (involution, pinch pose, gripper, objects, buttons, controller command) except the one thing that cannot be: the UR5e is chiral, so its mirrored configuration has different dynamics.

Two further points for phase 1, if it goes ahead:

* **Reward convention.** The datasets' rewards and masks are computed from s (section 1), so relabelling augmented transitions from g.s' (as the brief says) would make them one step off from every original transition. I would relabel from g.s, by calling OGBench's `relabel_dataset` on the transformed `qpos` / `button_states`, with g.s' behind a flag.
* **What augmentation would inject.** A transformed transition is a plausible transition whose s' is off by about 10 to 15 % of a step for the arm (more for cubes in contact). That is comparable to cube-double's own replay error (about 10 %), but 5 to 10 times puzzle's (1 to 3 %).
