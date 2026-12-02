#!/usr/bin/env python3
"""
The collision-free IK that drives the arm BLIND to a pose the wrist camera can
see the plate from, and the depth-to-obstacle step that tells it what is there.

    ~/miniforge3/envs/tv/bin/python teleop/approach_ik.py        # checks

Used by both the sim viewer and the real runner. The two differ in exactly one
place -- where the depth image comes from -- and nowhere else: the same
voxelisation, the same pruning, the same model, the same solve. That is
deliberate. A sim that proved a DIFFERENT planner works would prove nothing.

WHY THIS IS A SEPARATE MODEL FROM THE SERVO'S
The visual servo in teleop/tibial_base_plate_pick_place_VS.py builds its own
mink.Configuration over sim/g1_dex1_teleop.xml, and it must keep doing exactly
that: its collision-avoidance limit, its gains and its behaviour are what has
been validated on the robot. This file builds a SEPARATE model -- the same
robot, but with the real gripper shape, the camera mount, and the depth's
obstacles -- and hands over to the servo by JOINT ANGLES. Nothing here can
change how the servo behaves, and the servo's loop rate never pays for the
obstacles in here.

WHAT THE OBSTACLES ARE, AND WHAT THEY ARE NOT
Everything the head camera can see that is not the robot, as 25 mm boxes. Not
the table as a body, not the fixture as a mesh -- those exist in the sim scene
for rendering, and the planner is not allowed to use them, because the real
robot will not have them. If the planner needs the table, it has to find the
table in the depth image, which is the same thing the real one must do.

THREE THINGS GET REMOVED, each for its own reason:

  THE ROBOT ITSELF. The head camera sees the arm. Left in, the arm becomes a
  phantom obstacle blocking its own path. It is removed by rendering the
  robot's own depth from the same camera and dropping any pixel at that range
  -- which is a thing the real pipeline can do too, from the URDF and the joint
  angles, and is why this is not done with MuJoCo's segmentation buffer even
  though that would be easier here.

  THE PLATE. It is the thing being approached. A voxel on the plate is an
  obstacle that sits exactly where the camera is being sent, so the planner
  would refuse every pose that could see it. Carved out by a sphere around the
  plate's measured pose.

  ANYTHING NOWHERE NEAR THE MOVE, so the QP stays small. Pruned to a cylinder
  around the straight line from where the hand starts to where it is going,
  wide enough to hold the whole arm and the mount's 270 mm reach.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco
import mink

from teleop import approach_scene as AS
# The geometry moved to teleop/approach_scene.py when the cuRobo path was
# added: it is solver-free, and both solvers must use the same code or a
# comparison between them means nothing. Re-exported so callers of this
# module keep working.
from teleop.approach_scene import (  # noqa: F401
    ERR_POS_M,
    ERR_ROT_DEG,
    MARGIN_PX,
    MAX_BOXES,
    MIN_CLEARANCE_M,
    PLATE_CARVE_M,
    PRUNE_RADIUS_M,
    RANGE_M,
    ROBOT_DEPTH_TOL_M,
    VOXEL_M,
    back_project,
    camera_pose,
    candidate_cameras,
    half_fov_rad,
    intrinsics,
    obstacle_boxes,
    perturbations,
    render_depth,
    scene_points,
    segment_distance,
    view_quality,
    voxelize)


# MEASURED, and the measurement has a lesson in it. mink delivers very nearly
# what it is asked for -- 20 mm gives 19.1, 30 gives 27, 40 gives 38, 50 gives
# 47 -- but ONLY at a pose with room to spare. Asked for 25 mm against a badly
# chosen target (the arm's all-zero pose, which stands 36 mm from the table) it
# cannot arrive at all and parks 116 mm short, while at a pose the search picked
# it honours 50 mm and still arrives to 0.0 mm.
#
# So HOW MUCH CLEARANCE IS AVAILABLE IS A PROPERTY OF THE POSE, not of the
# solver, and the right response to wanting more of it is to choose a better
# pose rather than to lower the demand. 40 mm is asked for here because the
# blind move arrives with 20-30 mm of error and 19 mm of planned clearance
# would not survive that; the search has dozens of workable poses to choose
# between, so it can afford to be fussy.
MIN_DIST_M = 0.040           # mink keeps the arm at least this far from anything
DETECT_DIST_M = 0.120        # ...and starts pushing back from here
MAX_JOINT_VEL = 1.5

# The route goes up, across, and in. A lift of 150 mm above the tallest obstacle
# already clears this scene; 200 mm is the default for headroom, and costs
# nothing because the via-points do not have to be reached exactly.
LIFT_M = 0.200


# --- the solver ---------------------------------------------------------------

class ApproachIK:
    """
    mink IK over the robot with its real gripper, its camera mount, and the
    depth's obstacles -- and nothing else. No table body, no fixture mesh, no
    plate mesh: if it is not in the depth, the planner does not know about it.

    Only the arm moves. Every other DoF is frozen, for the same reason the servo
    freezes them: re-reading the waist feeds its encoder noise into the arm.
    """

    def __init__(self, boxes=(), arm="right", base_xml=AS.BASE_XML,
                 min_dist=MIN_DIST_M, detect_dist=DETECT_DIST_M,
                 max_joint_vel=MAX_JOINT_VEL, self_collision=True):
        tree = ET.parse(base_xml)
        root = tree.getroot()
        # The planner is given the depth's boxes and nothing else, so every
        # world object in the model is switched off -- the table included. If
        # the table matters, it has to come back as voxels, exactly as it will
        # on the real robot. The floor is left alone: it is a plane, it costs
        # the broadphase nothing, and the arm should not go through it either.
        for name in ("cube", "table", "tcp_target"):
            AS.hide_body(root, name)
        AS.patch_gripper(root, arm, base_xml)
        # The camera's optical frame has to be a FRAME IN THIS MODEL, not just
        # a transform on the side, because solve_camera() puts mink tasks on it.
        AS.add_hand_camera(root, arm)
        self.box_geoms = AS.add_boxes(root, boxes)
        # Compiled from a string, so no generated file on disk can go stale
        # between what was planned and what was looked at.
        self.model = mujoco.MjModel.from_xml_string(
            ET.tostring(root, encoding="unicode"))
        self.arm = arm
        self.site = f"{arm}_tcp"
        self.cam_body = f"{arm}_hand_cam_optical"
        self.joints = [f"{arm}_{j}_joint" for j in AS.JOINT_ORDER]
        m = self.model
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.joints])
        self.jnt_range = np.array([m.jnt_range[m.joint(j).id] for j in self.joints])
        arm_dofs = {int(m.jnt_dofadr[m.joint(j).id]) for j in self.joints}
        self.frozen = [i for i in range(m.nv) if i not in arm_dofs]

        self.hand_geoms = AS.subtree_geoms(m, f"{arm}_elbow_link")
        self.body_geoms = AS.body_geoms(m, AS.TORSO_BODIES + AS.LEG_BODIES)
        self.obstacle_geoms = [m.geom(n).id for n in self.box_geoms]
        pairs = []
        if self_collision and self.body_geoms:
            pairs.append((self.hand_geoms, self.body_geoms))
        if self.obstacle_geoms:
            pairs.append((self.hand_geoms, self.obstacle_geoms))
        self.limits = [mink.ConfigurationLimit(m),
                       mink.VelocityLimit(m, {j: max_joint_vel for j in self.joints})]
        if pairs:
            self.limits.append(mink.CollisionAvoidanceLimit(
                m, geom_pairs=pairs, minimum_distance_from_collisions=min_dist,
                collision_detection_distance=detect_dist))
        self.n_pairs = sum(len(a) * len(b) for a, b in pairs)
        self._data = mujoco.MjData(m)
        self.obstacle_top = float(max(
            (c[2] + h[2] for c, h in boxes), default=-np.inf))

    # -- geometry -------------------------------------------------------------

    def T_site_cam(self):
        return AS.T_site_cam(self.model, self.arm)

    def tcp_target_for_camera(self, T_world_cam):
        """The TCP-site pose that puts the camera's optical frame at T_world_cam."""
        return np.asarray(T_world_cam, float) @ np.linalg.inv(self.T_site_cam())

    def fk(self, q):
        """(T_world_site, T_world_cam) at an arm configuration."""
        d = self._data
        mujoco.mj_resetDataKeyframe(self.model, d, 0)
        d.qpos[self.qadr] = np.asarray(q, float)
        mujoco.mj_forward(self.model, d)
        T_site = AS.pose(d.site(self.site).xpos, d.site(self.site).xmat)
        return T_site, T_site @ self.T_site_cam()

    def clearance(self, q):
        """
        (metres, what) -- the closest the arm comes to anything, at this
        configuration. Negative means it is already through something.
        """
        d = self._data
        mujoco.mj_resetDataKeyframe(self.model, d, 0)
        d.qpos[self.qadr] = np.asarray(q, float)
        mujoco.mj_forward(self.model, d)
        others = list(self.body_geoms) + list(self.obstacle_geoms)
        if not others:
            return float("inf"), ""
        ft = np.zeros(6)
        best, what = float("inf"), ""
        for g in self.hand_geoms:
            for o in others:
                v = mujoco.mj_geomDistance(self.model, d, g, o, 1.0, ft)
                if v < best:
                    best, what = v, (f"{self.model.geom(g).name or g} vs "
                                     f"{self.model.geom(o).name or o}")
        return float(best), what

    def reach_envelope(self, n=4000, seed=0):
        """
        (shoulder position, furthest the TCP site ever gets from it).

        Sampled from the model's own joint limits, not assumed. It exists to
        throw away candidate poses before paying for an IK solve: 560 of 615
        framed candidates were out of reach in the first search, and each one
        cost 0.13 s to discover. A position further from the shoulder than the
        arm can ever put the TCP needs no solver to rule it out.
        """
        d = self._data
        mujoco.mj_resetDataKeyframe(self.model, d, 0)
        mujoco.mj_forward(self.model, d)
        shoulder = np.array(d.body(f"{self.arm}_shoulder_pitch_link").xpos, float)
        rng = np.random.default_rng(seed)
        qs = rng.uniform(self.jnt_range[:, 0], self.jnt_range[:, 1], size=(int(n), 7))
        far = max(float(np.linalg.norm(self.fk(q)[0][:3, 3] - shoulder)) for q in qs)
        return shoulder, far

    def limit_margin(self, q):
        """How close the tightest joint is to its limit, in radians."""
        q = np.asarray(q, float)
        mar = np.minimum(q - self.jnt_range[:, 0], self.jnt_range[:, 1] - q)
        i = int(np.argmin(mar))
        return float(mar[i]), self.joints[i]

    # -- the solve ------------------------------------------------------------

    def solve(self, T_target_site, q_start, waypoints=60, iters=14, dt=0.01,
              position_cost=1.0, orientation_cost=1.0, posture_cost=1e-3,
              record=False):
        """
        Drive the TCP site to T_target_site from q_start, ALONG A PATH.

        mink is a local solver. Handed a target far from where the arm is, it
        trades position against orientation and parks short -- view_place_sim.py
        measured 120 mm of that on a 127 deg reorientation. Interpolating the
        target (slerp on the rotation, a straight line on the translation) gives
        it the path a teleop operator's hand would have given it.

        The path matters for a second reason here, which does not apply to that
        file: the collision-avoidance limit acts on each step, so walking the
        target is also what keeps the WHOLE MOVE clear rather than just its two
        ends. A blind move cannot fix a collision it discovers halfway.

        Returns a dict: q, pos_err_m, rot_err_deg, clearance_m, margin_rad,
        path_clearance_m, and ok.
        """
        from scipy.spatial.transform import Rotation as Rsp
        from scipy.spatial.transform import Slerp

        cfg = mink.Configuration(self.model)
        mujoco.mj_resetDataKeyframe(self.model, cfg.data, 0)
        q0 = cfg.q.copy()
        q0[self.qadr] = np.asarray(q_start, float)
        cfg.update(q0)

        task = mink.FrameTask(self.site, "site", position_cost=position_cost,
                              orientation_cost=orientation_cost, lm_damping=1e-2)
        posture = mink.PostureTask(self.model, cost=posture_cost)
        posture.set_target_from_configuration(cfg)
        constraints = [mink.DofFreezingTask(self.model, dof_indices=self.frozen)]

        T0 = cfg.get_transform_frame_to_world(self.site, "site").as_matrix()
        T1 = np.asarray(T_target_site, float)
        slerp = Slerp([0.0, 1.0], Rsp.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]])))
        worst = float("inf")
        worst_at = ""
        traj = [np.asarray(q_start, float).copy()] if record else None
        for s in np.linspace(0.0, 1.0, max(int(waypoints), 2))[1:]:
            T = np.eye(4)
            T[:3, :3] = slerp([s])[0].as_matrix()
            T[:3, 3] = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
            task.set_target(mink.SE3.from_rotation_and_translation(
                mink.SO3.from_matrix(T[:3, :3]), T[:3, 3]))
            for _ in range(iters):
                try:
                    v = mink.solve_ik(cfg, [task, posture], dt, "daqp",
                                      damping=1e-3, limits=self.limits,
                                      constraints=constraints)
                except mink.NoSolutionFound:
                    break
                cfg.integrate_inplace(v, dt)
            c, what = self.clearance(cfg.q[self.qadr])
            if c < worst:
                worst, worst_at = c, what
            if record:
                traj.append(cfg.q[self.qadr].copy())

        q = cfg.q[self.qadr].copy()
        T_now = cfg.get_transform_frame_to_world(self.site, "site").as_matrix()
        dp = float(np.linalg.norm(T_now[:3, 3] - T1[:3, 3]))
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (T1[:3, :3] @ T_now[:3, :3].T).flatten())
        dr = float(np.degrees(2 * np.arccos(np.clip(abs(quat[0]), -1.0, 1.0))))
        clear, clear_at = self.clearance(q)
        margin, tight = self.limit_margin(q)
        return {"q": q, "pos_err_m": dp, "rot_err_deg": dr,
                "clearance_m": clear, "clearance_at": clear_at,
                "path_clearance_m": worst, "path_clearance_at": worst_at,
                "margin_rad": margin, "tight_joint": tight, "traj": traj,
                "ok": bool(dp < 0.005 and dr < 3.0 and worst > 0.0)}

    def solve_camera(self, eye, target_point, q_start, waypoints=30, iters=12,
                     dt=0.01, posture_cost=1e-3):
        """
        Put the camera AT `eye` LOOKING AT `target_point`, and let the arm pick
        the roll for itself.

        WHY THIS AND NOT A FULL POSE. What the task actually requires is that
        the camera can see the plate. Nothing requires the image to be the
        right way up -- the operator said so plainly, and the tracker does not
        care either. Demanding a full 6-DoF camera pose therefore throws away
        a whole degree of freedom for nothing, and it is the one the wrist has
        most of.

        It is not a small loss. Fixing the roll at zero, the arm could hold the
        camera at NONE of 232 well-framed poses for a fixture at (457, -125);
        the same geometry with the roll free is a different question entirely.

        mink's LookAtTask is built for this: pointing an axis at a point is a
        rank-two constraint, and it leaves rotation about the gaze axis to
        other tasks. So the camera gets a position task and a look-at task, and
        the roll falls out of whatever the arm can do.

        Returns the same shape of result as solve(), with the achieved camera
        position and aim error in place of a pose error.
        """
        cfg = mink.Configuration(self.model)
        mujoco.mj_resetDataKeyframe(self.model, cfg.data, 0)
        q0 = cfg.q.copy()
        q0[self.qadr] = np.asarray(q_start, float)
        cfg.update(q0)

        eye = np.asarray(eye, float)
        aim = np.asarray(target_point, float)
        here = mink.FrameTask(self.cam_body, "body", position_cost=1.0,
                              orientation_cost=0.0, lm_damping=1e-2)
        # The optical frame is OpenCV's, so the camera looks down its own +Z.
        look = mink.LookAtTask(self.cam_body, "body", axis=(0.0, 0.0, 1.0),
                               cost=1.0, lm_damping=1e-2)
        look.set_target(aim)
        posture = mink.PostureTask(self.model, cost=posture_cost)
        posture.set_target_from_configuration(cfg)
        constraints = [mink.DofFreezingTask(self.model, dof_indices=self.frozen)]

        p0 = cfg.get_transform_frame_to_world(self.cam_body, "body").as_matrix()[:3, 3]
        for s in np.linspace(0.0, 1.0, max(int(waypoints), 2))[1:]:
            p = (1 - s) * p0 + s * eye
            here.set_target(mink.SE3.from_rotation_and_translation(
                mink.SO3.identity(), p))
            for _ in range(iters):
                try:
                    v = mink.solve_ik(cfg, [here, look, posture], dt, "daqp",
                                      damping=1e-3, limits=self.limits,
                                      constraints=constraints)
                except mink.NoSolutionFound:
                    break
                cfg.integrate_inplace(v, dt)

        q = cfg.q[self.qadr].copy()
        T = cfg.get_transform_frame_to_world(self.cam_body, "body").as_matrix()
        dp = float(np.linalg.norm(T[:3, 3] - eye))
        want = aim - T[:3, 3]
        want = want / max(float(np.linalg.norm(want)), 1e-9)
        aim_deg = float(np.degrees(np.arccos(np.clip(float(T[:3, 2] @ want),
                                                     -1.0, 1.0))))
        margin, tight = self.limit_margin(q)
        clear, clear_at = self.clearance(q)
        return {"q": q, "pos_err_m": dp, "aim_err_deg": aim_deg,
                "rot_err_deg": aim_deg, "clearance_m": clear,
                "clearance_at": clear_at, "margin_rad": margin,
                "tight_joint": tight,
                "ok": bool(dp < 0.005 and aim_deg < 3.0)}

    def solve_via(self, T_goal_site, q_start, lift=LIFT_M, waypoints=(25, 40, 25),
                  iters=14, record=False):
        """
        The blind move as it actually has to be flown: UP, ACROSS, then IN.

        WHY NOT STRAIGHT THERE. solve() walks the target along a straight line,
        and from the rest pose that line goes through the table. Measured: the
        rest TCP sits at z = 577 mm, the plate at 782 mm, and the straight
        segment between them passes 2 mm from the table's own voxels. mink is a
        local solver -- it will refuse to penetrate, but it cannot route around
        -- so the arm jams against the tabletop and parks 360 mm short. The
        endpoints were both clear the whole time (48 mm at rest, 36 mm at the
        target); it was only ever the path.

        Three segments fix it and are FASTER than the one that failed (1.0 s
        against 2.6 s), because the arm stops fighting the limit:
            1. rise to a height clear of the tallest obstacle, orientation held
            2. traverse at that height, reorienting on the way
            3. descend into the pose
        The via-points are waypoints, not poses that must be achieved -- only
        the final target has to converge, and the whole route has to stay clear.

        Returns the last segment's result, with path_clearance_m taken over ALL
        THREE, and `route` giving each segment's own numbers.
        """
        T0, _ = self.fk(q_start)
        T1 = np.asarray(T_goal_site, float)
        safe_z = max(self.obstacle_top + lift, float(T1[2, 3]))
        A = T0.copy()
        A[2, 3] = safe_z                 # straight up, same orientation
        B = T1.copy()
        B[2, 3] = safe_z                 # across at height, final orientation
        q, worst, worst_at, route = np.asarray(q_start, float), np.inf, "", []
        res, traj = None, []
        for name, T, wp in zip(("up", "across", "in"), (A, B, T1), waypoints):
            res = self.solve(T, q, waypoints=wp, iters=iters, record=record)
            q = res["q"]
            if res["path_clearance_m"] < worst:
                worst, worst_at = res["path_clearance_m"], res["path_clearance_at"]
            route.append({"segment": name, "pos_err_m": res["pos_err_m"],
                          "rot_err_deg": res["rot_err_deg"],
                          "path_clearance_m": res["path_clearance_m"],
                          "n": len(res["traj"]) if record else 0})
            if record:
                traj.extend(res["traj"] if not traj else res["traj"][1:])
        res = dict(res)
        res["path_clearance_m"], res["path_clearance_at"] = worst, worst_at
        res["route"], res["safe_z"] = route, safe_z
        res["traj"] = traj if record else None
        res["ok"] = bool(res["pos_err_m"] < 0.005 and res["rot_err_deg"] < 3.0
                         and worst > 0.0)
        return res


def score(clearance_m, margin_rad):
    """
    Which of the ACCEPTABLE poses to take. Seeing the plate is a gate, not a
    score: the operator's requirement is that the camera can see the plate
    inside 50 cm, and a pose that does that is as good as any other that does.
    Measured, and it bears this out -- a 1200-pose grid and a 96-pose grid pick
    different poses with the same worth (38 vs 35 mm of clearance, 167 vs 152 px
    of margin), so there is nothing to gain by grinding for the "best" view.

    What is left to choose on is not about the view at all:
        clearance    the move is blind, so this is the only real safety margin
        joint margin the servo still has to MOVE after arriving; a pose against
                     a joint stop sees the plate perfectly and then cannot
                     servo towards it
    """
    return 600.0 * min(float(clearance_m), 0.08) + 80.0 * min(float(margin_rad), 0.6)


def search_viewing_pose(ik, T_world_plate, q_start, ranges=None,
                        azimuths_deg=None, elevations_deg=None,
                        rolls_deg=(0.0,), aim=(0.0, 0.0, 0.0),
                        margin_px=MARGIN_PX, rng=RANGE_M,
                        err_pos=ERR_POS_M, err_rot_deg=ERR_ROT_DEG,
                        min_clearance=MIN_CLEARANCE_M, lift=LIFT_M,
                        enough=4, shortlist=14, verbose=True):
    """
    Find a pose to drive to blind. Returns (best, tried); `tried` holds every
    candidate with the reason it was rejected, so "no pose found" can be read.

    THREE STAGES, CHEAPEST FIRST, because the costs differ by three orders of
    magnitude:
        framing          21 projections of 500 hull vertices -- microseconds
        reach            one path solve with NO obstacle constraint -- 0.1 s
        the real move    the three-segment collision-aware route -- 1 s
    Running the full move on every candidate spends almost all of its time
    proving that unreachable poses would have looked nice. Stage two uses an
    obstacle-free model to ask only "can the arm hold the camera there", and
    checks the ENDPOINT's clearance directly, which is cheap and throws out
    poses that stand inside something.

    AND IT STOPS EARLY. Once `enough` poses have passed every gate, the search
    takes the best of them and returns. Seeing the plate is a requirement, not a
    contest -- so there is no reason to keep paying for route solves once
    several acceptable answers are in hand. The default grid is the coarse one
    for the same reason: measured against a grid 12x finer, it picks a different
    pose of the same worth in a fifth of the time.
    """
    ranges = np.arange(rng[0], rng[1] - 0.04, 0.060) if ranges is None else ranges
    azimuths_deg = np.arange(-180, 180, 30.0) if azimuths_deg is None else azimuths_deg
    elevations_deg = np.arange(15.0, 76.0, 15.0) if elevations_deg is None else elevations_deg
    perturb = perturbations(err_pos, err_rot_deg)
    free = ApproachIK(boxes=(), arm=ik.arm)      # stage two: no obstacle limit

    cands = candidate_cameras(T_world_plate, ranges, azimuths_deg,
                              elevations_deg, rolls_deg, aim)
    tried, framed = [], []
    for key, T_cam in cands:
        v = view_quality(T_cam, T_world_plate, perturb, margin_px, rng)
        rec = {"key": key, "T_world_cam": T_cam, "view": v, "ik": None}
        if v["ok"]:
            framed.append(rec)
        else:
            rec["reject"] = "margin" if v["margin_px"] < margin_px else "range"
            tried.append(rec)
    if verbose:
        print(f"[search] {len(cands)} camera poses tried; {len(framed)} keep the "
              f"plate fully in shot over the whole "
              f"+/-{err_pos*1000:.0f} mm / +/-{err_rot_deg:.0f} deg error ball")

    # Free, and it removes work for nothing: a TCP target further from the
    # shoulder than the arm can EVER put the TCP needs no solver to rule out.
    # It is only a partial filter -- most unreachable poses are unreachable in
    # ORIENTATION, which no test on position can predict -- so the real saving
    # is the early stop below.
    shoulder, far = free.reach_envelope()
    for rec in framed:
        rec["target"] = ik.tcp_target_for_camera(rec["T_world_cam"])
        rec["reach_use"] = float(np.linalg.norm(rec["target"][:3, 3] - shoulder)) / far
    # Nearest the shoulder first: a free proxy for both reachability and for
    # having joint range left over, and it replaces sorting by framing margin,
    # which is a gate and not something to optimise.
    framed.sort(key=lambda r: r["reach_use"])

    reachable = []
    for rec in framed:
        if rec["reach_use"] > 1.0:
            rec["reject"] = "out of reach"
            tried.append(rec)
            continue
        # 30 waypoints, and DO NOT cut it to make the search faster. Measured
        # over 120 framed candidates: 30 waypoints finds 13 reachable poses,
        # 18 finds 1, and 12 or 8 find NONE, while agreeing with the 30-waypoint
        # verdict only ~89% of the time. A local solver needs the path to
        # converge over a large reorientation, so a cheaper screen does not
        # approximate this one -- it throws away every pose worth having.
        r = free.solve(rec["target"], q_start, waypoints=30, iters=12)
        rec["reach"] = r
        if r["pos_err_m"] > 0.005 or r["rot_err_deg"] > 3.0:
            rec["reject"] = "unreachable"
            tried.append(rec)
            continue
        c, at = ik.clearance(r["q"])
        rec["endpoint_clearance_m"], rec["endpoint_clearance_at"] = c, at
        if c < min_clearance:
            rec["reject"] = "the pose itself is too close to something"
            tried.append(rec)
            continue
        reachable.append(rec)
        if len(reachable) >= shortlist:
            break
    if verbose:
        print(f"[search] {len(reachable)} of those the arm can hold the camera at, "
              f"clear of everything the depth found"
              + (f" (stopped looking at {shortlist})" if len(reachable) >= shortlist
                 else ""))

    # Try the roomiest first, so the early stop keeps a good answer.
    for rec in reachable:
        rec["prescore"] = score(rec["endpoint_clearance_m"],
                                free.limit_margin(rec["reach"]["q"])[0])
    reachable.sort(key=lambda r: -r["prescore"])
    best, accepted, done = None, 0, 0
    for rec in reachable[:shortlist]:
        res = ik.solve_via(rec["target"], q_start, lift=lift)
        rec["ik"] = res
        done += 1
        if not res["ok"]:
            rec["reject"] = "the route to it does not arrive"
        elif res["path_clearance_m"] < min_clearance:
            rec["reject"] = "the route to it passes too close"
        else:
            rec["reject"] = ""
            rec["score"] = score(res["path_clearance_m"], res["margin_rad"])
            accepted += 1
            if best is None or rec["score"] > best["score"]:
                best = rec
        tried.append(rec)
        if accepted >= enough:
            break
    for rec in reachable[done:]:
        rec["reject"] = "not needed -- enough poses already passed"
        tried.append(rec)

    if verbose:
        if best is None:
            print("[search] NOTHING both frames the plate and can be flown to. "
                  "Widen --range/--elevation, or the plate is out of reach.")
        else:
            r, az, el, roll = best["key"]
            v, k = best["view"], best["ik"]
            print(f"[search] CHOSEN: {r*1000:.0f} mm from the plate, azimuth "
                  f"{az:+.0f} deg, elevation {el:+.0f} deg, roll {roll:+.0f} deg")
            print(f"[search]   the plate stays fully in shot at "
                  f"{v['z_min']*1000:.0f}-{v['z_max']*1000:.0f} mm, "
                  f"{v['margin_px']:.0f} px clear of the frame edge at worst -- "
                  f"both over the whole error ball")
            print(f"[search]   route clears everything by "
                  f"{k['path_clearance_m']*1000:.0f} mm (closest: "
                  f"{k['path_clearance_at']}), over the top at "
                  f"z={k['safe_z']*1000:.0f} mm")
            print(f"[search]   joint margin {k['margin_rad']:.2f} rad on "
                  f"{k['tight_joint']}, arrives {k['pos_err_m']*1000:.1f} mm / "
                  f"{k['rot_err_deg']:.1f} deg from the target")
    return best, tried


# --- checks -------------------------------------------------------------------

def selfcheck():
    ok = True

    def say(good, label, detail=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"  [{'ok ' if good else 'FAIL'}] {label}" + (f"   {detail}" if detail else ""))

    path, fr = AS.build()
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    AS.set_arm_q(model, data, AS.rest_arm_q(model))

    print("=== the head camera's depth, back-projected ===")
    P, st = scene_points(model, data)
    say(len(P) > 20000, "the depth image gives a point cloud",
        f"{st['points']} points from {st['px']} px, {st['robot_px']} px were the robot")
    top = fr["table_top"]
    near = P[np.abs(P[:, 2] - top) < 0.004]
    say(len(near) > 5000, "the table top comes back where the model puts it",
        f"{len(near)} points within 4 mm of z={top*1000:.0f} mm")
    # If MuJoCo's depth were ray LENGTH rather than z, a back-projected plane
    # would bow by centimetres towards the image edges. This is the test.
    band = P[(np.abs(P[:, 2] - top) < 0.02) & (P[:, 0] > 0.26) & (P[:, 0] < 0.64)]
    say(len(band) > 1000 and float(np.std(band[:, 2])) < 0.003,
        "...and it is FLAT, so the depth really is z and not ray length",
        f"sigma {np.std(band[:, 2])*1000:.2f} mm over {len(band)} points")

    print("\n=== the props are found as obstacles ===")
    boxes, bst = obstacle_boxes(
        P, exclude=[(fr["T_world_plate"][:3, 3], PLATE_CARVE_M)],
        keep_near=None, max_boxes=10 ** 6, floor_z=top - 0.05)
    C = np.array([c for c, _ in boxes]) if boxes else np.zeros((0, 3))
    say(len(boxes) > 200, "the scene voxelises",
        f"{bst['voxels']} voxels -> {bst['boxes']} boxes at {VOXEL_M*1000:.0f} mm")
    for name, _, size, (x, y, dz), _ in AS.PROPS:
        c = np.array([x, y, top + dz])
        d = np.linalg.norm(C - c, axis=1).min() if len(C) else np.inf
        say(d < 0.09, f"{name} is in the obstacle set",
            f"nearest voxel {d*1000:.0f} mm from its centre")
    pl = np.linalg.norm(C - fr["T_world_plate"][:3, 3], axis=1).min() if len(C) else np.inf
    say(pl > PLATE_CARVE_M - 1e-9, "the plate is carved OUT of the obstacle set",
        f"nearest voxel {pl*1000:.0f} mm from the plate, carve radius "
        f"{PLATE_CARVE_M*1000:.0f} mm")

    print("\n=== the robot is not an obstacle to itself ===")
    AS.set_arm_q(model, data, np.zeros(7))      # arm out over the table, in view
    P2, st2 = scene_points(model, data)
    b2, _ = obstacle_boxes(P2, keep_near=None, max_boxes=10 ** 6, floor_z=top - 0.05)
    C2 = np.array([c for c, _ in b2])
    T_site = AS.pose(data.site("right_tcp").xpos, data.site("right_tcp").xmat)
    d_tcp = np.linalg.norm(C2 - T_site[:3, 3], axis=1).min()
    say(st2["robot_px"] > 10000, "the arm is visible to the head camera and masked",
        f"{st2['robot_px']} px masked as robot")
    say(d_tcp > 0.05, "no obstacle voxel lands on the arm's own TCP",
        f"nearest voxel {d_tcp*1000:.0f} mm from it")

    print("\n=== the solver ===")
    AS.set_arm_q(model, data, AS.rest_arm_q(model))
    ik = ApproachIK(boxes=boxes[:MAX_BOXES])
    say(ik.model.ngeom > model.ngeom - 20, "the planning model compiles",
        f"{ik.model.ngeom} geoms, {len(ik.hand_geoms)} on the hand, "
        f"{len(ik.obstacle_geoms)} obstacles, {ik.n_pairs} pairs")
    q_rest = AS.rest_arm_q(ik.model)
    c0, _ = ik.clearance(q_rest)
    say(c0 > 0.0, "the rest pose is itself clear", f"{c0*1000:.0f} mm")

    # The straight-line failure, kept as a REGRESSION TEST rather than a note.
    # It is the reason solve_via exists, and someone reading solve() on its own
    # would reasonably think it was enough.
    T_site0 = AS.pose(data.site("right_tcp").xpos, data.site("right_tcp").xmat)
    d_line = segment_distance(np.array([c for c, _ in boxes]),
                              T_site0[:3, 3], fr["T_world_plate"][:3, 3]).min()
    say(d_line < 0.025,
        "the straight line from rest to the plate really does go through the table",
        f"nearest obstacle voxel {d_line*1000:.0f} mm from it -- hence the "
        f"up/across/in route")

    print("\n" + ("all checks passed" if ok else "SOMETHING IS WRONG -- read the failures above"))
    return ok


def search_check():
    """
    The whole thing end to end: depth -> obstacles -> a pose -> a route to it.

    Separate from selfcheck() only because it takes about half a minute, which
    is long enough that it would stop being run. It is the test that matters:
    everything else checks a part.
    """
    import time
    path, fr = AS.build()
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    q_rest = AS.rest_arm_q(model)
    AS.set_arm_q(model, data, q_rest)
    T_site0 = AS.pose(data.site("right_tcp").xpos, data.site("right_tcp").xmat)
    P, _ = scene_points(model, data)
    boxes, _ = obstacle_boxes(
        P, exclude=[(fr["T_world_plate"][:3, 3], PLATE_CARVE_M)],
        keep_near=(T_site0[:3, 3], fr["T_world_plate"][:3, 3]),
        floor_z=fr["table_top"] - 0.05)
    ik = ApproachIK(boxes=boxes)
    t0 = time.time()
    best, tried = search_viewing_pose(ik, fr["T_world_plate"], q_rest)
    print(f"\n[{time.time()-t0:.0f} s over {len(tried)} candidates]")
    if best is None:
        print("FAIL: no pose found")
        return False
    res = ik.solve_via(best["target"], q_rest, record=True)
    # The camera must really see the plate from where the arm ended up -- read
    # off the MODEL's own camera, not off the pose the search was aiming at.
    AS.set_arm_q(model, data, res["q"])
    T_opt = AS.pose(data.body("right_hand_cam_optical").xpos,
                    data.body("right_hand_cam_optical").xmat)
    f = AS.framing(np.linalg.inv(T_opt) @ fr["T_world_plate"])
    good = (f["visible"] and f["z_max"] <= RANGE_M[1]
            and res["ok"] and res["path_clearance_m"] >= MIN_CLEARANCE_M)
    print(f"  the wrist camera sees the plate: {f['visible']}, "
          f"{f['z_min']*1000:.0f}-{f['z_max']*1000:.0f} mm away "
          f"(limit {RANGE_M[1]*1000:.0f}), {f['margin_px']:.0f} px inside the frame")
    print(f"  the route arrives {res['pos_err_m']*1000:.1f} mm / "
          f"{res['rot_err_deg']:.1f} deg off and clears everything by "
          f"{res['path_clearance_m']*1000:.0f} mm over {len(res['traj'])} steps")
    print("\n" + ("end to end: it works" if good else "FAIL"))
    return bool(good)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", action="store_true",
                    help="also run the end-to-end search (about half a minute)")
    args = ap.parse_args()
    ok = selfcheck()
    if args.search:
        print()
        ok = search_check() and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
