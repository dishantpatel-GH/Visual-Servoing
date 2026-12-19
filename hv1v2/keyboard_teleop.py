#!/usr/bin/env python3
"""
Keyboard teleoperation of one HV1V2 arm with a Dex1-1 gripper, using mink
differential IK, in simulation or on the real robot.

    ~/miniforge3/envs/tv/bin/python hv1v2/keyboard_teleop.py [--arm left]
    ~/miniforge3/envs/tv/bin/python hv1v2/keyboard_teleop.py --head-view --hand-view
    ~/miniforge3/envs/tv/bin/python hv1v2/keyboard_teleop.py --selftest [--arm left]

The real robot, through the merai SDK (hv1v2/merai_arm.py has the details). The
SDK needs Python 3.12, hence the other interpreter:

    export MERAI_DOMAIN_ID=...  MERAI_INTERFACE=...
    ~/hv1v2-venv/bin/python hv1v2/keyboard_teleop.py --real debug --check-real   # reads only
    ~/hv1v2-venv/bin/python hv1v2/keyboard_teleop.py --real debug                # crane, upper body only
    ~/hv1v2-venv/bin/python hv1v2/keyboard_teleop.py --real walk                 # standing, WALK_TELEOP

On the real robot the program reads first, asks before it takes the arm, asks
before it moves the arm to the READY pose, and asks again before it lets go.
It never puts the robot into DEBUG or a walking mode: that is done at the robot.
hv1v2/check_real_teleop.py runs all of it against the SDK's fake robot.

The scene is hv1v2/sim/hv1v2_dex1_teleop.xml, built by
hv1v2/make_hv1v2_dex1_urdf.py and then hv1v2/build_teleop_scene.py.

The keys, the motion they give and the IK behind them are those of
teleop/keyboard_teleop.py (the G1's), ported rather than imported because that
file loads the Unitree SDK and the G1's joint order at the top. Four things
differ, all because the robot does:

  the gripper     the Dex1 here is the mode 15 one, whose finger joints OPEN
                  with +q (the G1 teleop's close with +q). The limits and the
                  gap are read from the model, not written down.
  the body        which links count as "the body" the arm must not hit: this
                  robot's own (two head links, no head_link).
  the upper arm   is in the collision check, as it is in
                  teleop/tibial_base_plate_pick_place_VS.py since 2026-11-27.
  the hand        the camera mount and the D405 are part of the model, so the
                  table and body distances in the status line include them.
"""
import argparse
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")      # the MuJoCo viewer segfaults on Wayland
# The camera windows (--head-view, --hand-view) render off-screen through EGL, so they never share
# a GL context with the viewer's own GLFW window. Sharing one crashed on exit about every other run.
os.environ.setdefault("MUJOCO_GL", "egl")

import mink
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
XML = HERE / "sim" / "hv1v2_dex1_teleop.xml"
TEACH_DIR = ROOT / "data" / "teach"

KEY_HELP = """Keys -- the TERMINAL needs keyboard focus:
    w / s    TCP forward / back           robot +x / -x   (pelvis frame: x forward, y left, z up)
    a / d    TCP left / right             robot +y / -y
    q / e    TCP up / down                robot +z / -z
    z / x    turn gripper about vertical  counter-clockwise / clockwise seen from above
    u / o    turn gripper about vertical  (same as z / x)
    i / k    tilt gripper tip up / down   about the horizontal axis across the gripper
    j / l    roll gripper about its axis  counter-clockwise / clockwise looking along the fingers
             tap = one fine step; hold = continuous motion; rotations pivot about the TCP
    [ / ]    halve / double speed         v / b   open / close gripper
    h        re-anchor target on TCP      r       record pose      p   print pose
    esc      quit
"""

TORSO_BODIES = ["pelvis", "waist_yaw_link", "waist_roll_link", "torso_link", "head_yaw_link", "head_pitch_link"]
LEG_BODIES = [f"{s}_{b}" for s in ("left", "right") for b in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link")]
# Right arm q -> the same pose on the left arm: the two arms' joint axes are parallel, so the joints
# about x and z change sign and the ones about y do not. --selftest checks it on the left arm.
MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
GRIP_INSIDE = 0.0005                                         # open / closed stop this far inside the joint limits
MOTION_KEYS = {"w": (0, +1), "s": (0, -1), "a": (1, +1), "d": (1, -1), "q": (2, +1), "e": (2, -1),
               "z": (3, +1), "x": (3, -1), "u": (3, +1), "o": (3, -1),
               "i": (4, -1), "k": (4, +1), "j": (5, -1), "l": (5, +1)}
MAX_TILT = np.deg2rad(89.5)
LIMIT_WARN = 0.2
R_MJ2CV = np.diag([1.0, -1.0, -1.0])
HAND_CLEAR_M = 0.005          # forearm, wrist, gripper, mount and camera to the body or the table
UPPER_ARM_CLEAR_M = 0.020     # upper arm to the body; 60 mm at the home pose


def arm_joint_names(side):
    return [f"{side}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw",
                                          "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def axis_angle(axis, angle):
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat, np.asarray(axis, float), float(angle))
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def rotvec(R):
    quat, vec = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, np.asarray(R, float).flatten())
    if quat[0] < 0:
        quat = -quat
    mujoco.mju_quat2Vel(vec, quat, 1.0)
    return vec


def orthonormal(R):
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_mat2Quat(quat, np.asarray(R, float).flatten())
    mujoco.mju_normalize4(quat)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def tilted(R, delta):
    approach = R[:, 0]
    tilt = np.arcsin(np.clip(-approach[2], -1.0, 1.0))
    delta = float(np.clip(tilt + delta, -MAX_TILT, MAX_TILT) - tilt)
    across = np.cross([0.0, 0.0, 1.0], approach)
    n = np.linalg.norm(across)
    across = across / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
    return axis_angle(across, delta) @ R


def gripper_angles(R):
    approach, jaw = R[:, 0], R[:, 1]
    return (float(np.degrees(np.arcsin(np.clip(-approach[2], -1.0, 1.0)))),
            float(np.degrees(np.arctan2(approach[1], approach[0]))),
            float(np.degrees(np.arcsin(np.clip(jaw[2], -1.0, 1.0)))))


def collidable(model, geoms):
    return [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]]


def subtree_geoms(model, root_name):
    root = model.body(root_name).id
    out = []
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        while b not in (0, root):
            b = model.body_parentid[b]
        if b == root:
            out.append(g)
    return collidable(model, out)


def body_geoms(model, body_names):
    ids = {model.body(n).id for n in body_names}
    return collidable(model, [g for g in range(model.ngeom) if model.geom_bodyid[g] in ids])


def pose(xpos, xmat):
    T = np.eye(4)
    T[:3, :3] = np.asarray(xmat).reshape(3, 3)
    T[:3, 3] = xpos
    return T


class TeleopCore:
    def __init__(self, xml=XML, arm="right", rate_hz=200.0, lin_speed=0.03, ang_speed_deg=20.0, step_lin=0.005,
                 step_ang_deg=2.0, hold_delay=0.30, leash_lin=0.04, leash_ang_deg=15.0, max_joint_vel=1.5,
                 upper_arm_clear=UPPER_ARM_CLEAR_M, avoid_table=True, hand_clear=HAND_CLEAR_M, joint_limits=None):
        m = self.model = mujoco.MjModel.from_xml_path(str(xml))
        # The real robot accepts a little less than the URDF's range (the SDK's limits): the IK
        # must plan inside what will actually be sent.
        for name, (lo, hi) in (joint_limits or {}).items():
            m.jnt_range[m.joint(name).id] = lo, hi
        self.arm, self.arm_joints = arm, arm_joint_names(arm)
        self.tcp_site = f"{arm}_tcp"
        self.cfg = mink.Configuration(m)
        self.cfg.update_from_keyframe("home")
        if arm == "left":
            qpos = self.cfg.q.copy()
            right = [m.jnt_qposadr[m.joint(j).id] for j in arm_joint_names("right")]
            left = [m.jnt_qposadr[m.joint(j).id] for j in arm_joint_names("left")]
            qpos[left], qpos[right] = MIRROR * qpos[right], MIRROR * qpos[left]
            self.cfg.update(qpos)
        self.data = self.cfg.data
        self.data_measured = mujoco.MjData(m)                # the real robot as measured, beside the commanded one
        self.joint_qadr = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt)
                           if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
        self.dt = 1.0 / rate_hz
        self.lin_speed, self.ang_speed = lin_speed, np.deg2rad(ang_speed_deg)
        self.step_lin, self.step_ang = step_lin, np.deg2rad(step_ang_deg)
        self.hold_delay = hold_delay
        self.leash_lin, self.leash_ang = leash_lin, np.deg2rad(leash_ang_deg)
        self.speed_scale = 1.0

        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.arm_joints])
        self.arm_range = np.array([m.jnt_range[m.joint(j).id] for j in self.arm_joints])
        fingers = [m.joint(f"{arm}_dex1_finger_joint_{k}").id for k in (1, 2)]
        self.finger_qadr = [m.jnt_qposadr[j] for j in fingers]
        self.arm_dofadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in self.arm_joints])
        arm_dofs = {int(a) for a in self.arm_dofadr}

        # The gripper, read off the model: on this hand +q OPENS, so "open" is the upper limit.
        lo, hi = m.jnt_range[fingers[0]]
        self.grip_closed, self.grip_open = float(lo) + GRIP_INSIDE, float(hi) - GRIP_INSIDE
        self.gap0_mm, self.gap_per_q = self._measure_gap()

        self.tcp_task = mink.FrameTask(self.tcp_site, "site", position_cost=1.0, orientation_cost=0.5, lm_damping=1e-2)
        self.posture = mink.PostureTask(m, cost=1e-3)
        self.posture.set_target_from_configuration(self.cfg)
        self.constraints = [mink.DofFreezingTask(m, dof_indices=[i for i in range(m.nv) if i not in arm_dofs])]

        self.hand_geoms = subtree_geoms(m, f"{arm}_elbow_link")
        self.upper_geoms = body_geoms(m, [f"{arm}_shoulder_yaw_link"])
        self.robot_geoms = body_geoms(m, TORSO_BODIES + LEG_BODIES)
        self.table_geom = m.geom("table").id
        # avoid_table=False is the real robot's situation, where the table is not in the model:
        # hv1v2/tibial_base_plate_pick_place_VS.py asks for it, and lets physics do the touching.
        pairs = [(self.hand_geoms, self.robot_geoms)]
        if avoid_table:
            pairs.append((self.hand_geoms, [self.table_geom]))
        self.limits = [mink.ConfigurationLimit(m),
                       mink.VelocityLimit(m, {j: max_joint_vel for j in self.arm_joints}),
                       mink.CollisionAvoidanceLimit(m, geom_pairs=pairs,
                                                    minimum_distance_from_collisions=hand_clear,
                                                    collision_detection_distance=0.05)]
        # A second limit rather than one more pair in the first, because the margin is different:
        # a limit has one minimum distance for all its pairs.
        if upper_arm_clear and self.upper_geoms:
            self.limits.append(mink.CollisionAvoidanceLimit(
                m, geom_pairs=[(self.upper_geoms, self.robot_geoms)],
                minimum_distance_from_collisions=upper_arm_clear,
                collision_detection_distance=upper_arm_clear + 0.05))
        self.target_mocap = m.body("tcp_target").mocapid[0]
        self.grip_q = float(self.data.qpos[self.finger_qadr[0]])
        self.ik_failures = 0
        self.solve_times = []
        self.anchor()

    def _measure_gap(self):
        """Jaw gap as a function of the finger joint: (gap at q = 0 in mm, mm of gap per metre of q)."""
        m, d = self.model, mujoco.MjData(self.model)
        geoms = []
        for k in (1, 2):
            b = m.body(f"{self.arm}_dex1_finger_link_{k}").id
            geoms.append(next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]))
        fromto, gaps = np.zeros(6), []
        for q in (0.0, self.grip_open):
            d.qpos[:] = self.cfg.q
            d.qpos[self.finger_qadr] = q
            mujoco.mj_kinematics(m, d)
            gaps.append(mujoco.mj_geomDistance(m, d, geoms[0], geoms[1], 0.3, fromto) * 1000.0)
        return gaps[0], (gaps[1] - gaps[0]) / self.grip_open

    def jaw_gap_mm(self, q=None):
        return self.gap0_mm + self.gap_per_q * (self.grip_q if q is None else q)

    def tcp_pose(self):
        return self.cfg.get_transform_frame_to_world(self.tcp_site, "site").as_matrix()

    def pelvis_pose(self):
        return pose(self.data.body("pelvis").xpos, self.data.body("pelvis").xmat)

    def arm_q(self):
        return self.cfg.q[self.arm_qadr].copy()

    def anchor(self):
        T = self.tcp_pose()
        self.p_t = T[:3, 3].copy()
        self.R_t = T[:3, :3].copy()

    def reset_posture(self):
        self.posture.set_target_from_configuration(self.cfg)

    def set_joints(self, q_by_name, skip=()):
        """Put named joint angles into the commanded model (the real robot's body, or its arm)."""
        qpos = self.cfg.q.copy()
        for name, value in q_by_name.items():
            if name in self.joint_qadr and name not in skip:
                qpos[self.joint_qadr[name]] = value
        self.cfg.update(qpos)

    def measured(self, q_by_name):
        """Kinematics of the robot as measured, on a second MjData: (pelvis pose, TCP pose)."""
        d = self.data_measured
        d.qpos[:] = self.cfg.q
        for name, value in q_by_name.items():
            if name in self.joint_qadr:
                d.qpos[self.joint_qadr[name]] = value
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        return (pose(d.body("pelvis").xpos, d.body("pelvis").xmat),
                pose(d.site(self.tcp_site).xpos, d.site(self.tcp_site).xmat))

    def gravity_torque(self):
        """Torque that holds the arm still against gravity in the pose last given to measured(), N.m.

        From this model's masses, so it counts the Dex1, the camera mount and the D405. The pelvis
        is taken as upright."""
        d = self.data_measured
        mujoco.mj_comVel(self.model, d)
        out = np.zeros(self.model.nv)
        mujoco.mj_rne(self.model, d, 0, out)
        return out[self.arm_dofadr]

    def path_clearance(self, q_by_name, q_arm_to, steps=30):
        """The arm against the body on the straight joint-space line from q_by_name to q_arm_to:
        (nearest distance, how far along the line that is, 0 .. 1, distance at the start)."""
        start = np.array([q_by_name[j] for j in self.arm_joints])
        dist = []
        for s in np.linspace(0.0, 1.0, steps + 1):
            self.measured({**q_by_name, **dict(zip(self.arm_joints, (1 - s) * start + s * np.asarray(q_arm_to)))})
            dist.append(self.min_body_distance(self.data_measured)[0])
        i = int(np.argmin(dist))
        return dist[i], i / steps, dist[0]

    def hide_scene(self):
        """The real robot's surroundings are not this model's: do not draw the table and the cube."""
        for name in ("table", "cube"):
            body = self.model.body(name).id
            self.model.geom_rgba[self.model.geom_bodyid == body, 3] = 0.0

    def min_body_distance(self, data=None):
        """Nearest any part of the arm is to the body, upper arm included: (metres, body name)."""
        d = self.data if data is None else data
        fromto = np.zeros(6)
        dist, g = min((mujoco.mj_geomDistance(self.model, d, h, o, 0.5, fromto), o)
                      for h in self.hand_geoms + self.upper_geoms for o in self.robot_geoms)
        return dist, self.model.body(self.model.geom_bodyid[g]).name

    def min_hand_table_distance(self):
        fromto = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.model, self.data, g, self.table_geom, 1.0, fromto)
                   for g in self.hand_geoms)

    def limiting_joint(self):
        q = self.cfg.q[self.arm_qadr]
        margins = np.minimum(q - self.arm_range[:, 0], self.arm_range[:, 1] - q)
        i = int(np.argmin(margins))
        return self.arm_joints[i], float(margins[i])

    def arm_limit_margin(self):
        return self.limiting_joint()[1]

    def tracking_error(self):
        T = self.tcp_pose()
        return (float(np.linalg.norm(self.p_t - T[:3, 3])),
                float(np.degrees(np.linalg.norm(rotvec(self.R_t @ T[:3, :3].T)))))

    def set_gripper(self, q):
        self.grip_q = float(np.clip(q, self.grip_closed, self.grip_open))
        qpos = self.cfg.q.copy()
        qpos[self.finger_qadr] = self.grip_q
        self.cfg.update(qpos)

    def change_speed(self, factor):
        self.speed_scale = float(np.clip(self.speed_scale * factor, 0.125, 4.0))

    def apply(self, dt, held, taps):
        v, w = self.lin_speed * self.speed_scale, self.ang_speed * self.speed_scale
        steps = [(k, self.step_lin * self.speed_scale, self.step_ang * self.speed_scale) for k in taps]
        steps += [(k, v * dt, w * dt) for k in held]
        for key, amount_lin, amount_ang in steps:
            axis, sign = MOTION_KEYS[key]
            if axis < 3:
                self.p_t[axis] += sign * amount_lin
            elif axis == 3:
                self.R_t = rot_z(sign * amount_ang) @ self.R_t
            elif axis == 4:
                self.R_t = tilted(self.R_t, sign * amount_ang)
            else:
                self.R_t = self.R_t @ rot_x(sign * amount_ang)
        self.R_t = orthonormal(self.R_t)

        # the leash: the target never runs more than this far ahead of where the arm actually is
        T_now = self.tcp_pose()
        offset = self.p_t - T_now[:3, 3]
        n = np.linalg.norm(offset)
        if n > self.leash_lin:
            self.p_t = T_now[:3, 3] + offset * (self.leash_lin / n)
        err = rotvec(self.R_t @ T_now[:3, :3].T)
        angle = np.linalg.norm(err)
        if angle > self.leash_ang:
            self.R_t = axis_angle(err / angle, self.leash_ang) @ T_now[:3, :3]

        self.data.mocap_pos[self.target_mocap] = self.p_t
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.R_t.flatten())
        self.data.mocap_quat[self.target_mocap] = quat

        self.tcp_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(self.R_t), self.p_t))
        t0 = time.perf_counter()
        try:
            vel = mink.solve_ik(self.cfg, [self.tcp_task, self.posture], dt, "daqp", damping=1e-3,
                                limits=self.limits, constraints=self.constraints)
        except mink.NoSolutionFound:
            vel = np.zeros(self.model.nv)
            self.ik_failures += 1
        self.solve_times.append(time.perf_counter() - t0)
        self.cfg.integrate_inplace(vel, dt)

    def record(self, path, extra=None, scene=True):
        m, d = self.model, self.data
        T_w_tcp = self.tcp_pose()
        T_w_pelvis = self.pelvis_pose()
        T_p_tcp = np.linalg.inv(T_w_pelvis) @ T_w_tcp
        tilt, heading, roll = gripper_angles(T_p_tcp[:3, :3])
        pos_err, rot_err = self.tracking_error()
        joint, margin = self.limiting_joint()
        cams = {}
        if scene:                      # the simulated cube, table and cameras; not the real robot's
            mujoco.mj_camlight(m, d)
            T_w_obj = pose(d.body("cube").xpos, d.body("cube").xmat)
            for name in ("head_cam", "hand_cam"):
                c = m.camera(name).id
                T_w_cam = pose(d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3) @ R_MJ2CV)
                cams[f"T_{name.replace('_', '')}_cube"] = (np.linalg.inv(T_w_cam) @ T_w_obj).tolist()
            cams.update(T_pelvis_cube=(np.linalg.inv(T_w_pelvis) @ T_w_obj).tolist(),
                        T_tcp_cube=(np.linalg.inv(T_w_tcp) @ T_w_obj).tolist(),
                        hand_to_table_mm=self.min_hand_table_distance() * 1000)
        rec = dict(
            time=datetime.datetime.now().isoformat(timespec="seconds"),
            robot="HV1V2", arm=self.arm,
            frames="pelvis = robot base (x forward, y left, z up); cameras in OpenCV optical convention",
            T_pelvis_tcp=T_p_tcp.tolist(),
            tcp_xyz_in_pelvis_m=T_p_tcp[:3, 3].tolist(),
            gripper_tilt_deg=tilt, gripper_heading_deg=heading, jaw_roll_deg=roll,
            arm_q={j: float(self.cfg.q[a]) for j, a in zip(self.arm_joints, self.arm_qadr)},
            gripper_q_urdf=self.grip_q, gripper_gap_mm=self.jaw_gap_mm(),
            limiting_joint=joint, arm_limit_margin_rad=margin,
            tracking_error=dict(pos_mm=pos_err * 1000, rot_deg=rot_err),
            **cams)
        rec.update(extra or {})
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def status(self, n_recorded, extra="", table=True):
        T = np.linalg.inv(self.pelvis_pose()) @ self.tcp_pose()
        tilt, heading, roll = gripper_angles(T[:3, :3])
        pos_err, rot_err = self.tracking_error()
        joint, margin = self.limiting_joint()
        short = joint.replace(f"{self.arm}_", "").replace("_joint", "")
        limit = f"| NEAR LIMIT {short} {margin:.2f} rad  " if margin < LIMIT_WARN else f"| margin {margin:.2f} rad  "
        return (f"{self.arm} TCP x{T[0, 3]:+.3f} y{T[1, 3]:+.3f} z{T[2, 3]:+.3f} m  "
                f"tilt{tilt:+4.0f}° head{heading:+5.0f}° roll{roll:+4.0f}°  "
                f"| err {pos_err*1000:4.1f} mm {rot_err:4.1f}°  "
                + (f"| table {self.min_hand_table_distance()*1000:4.0f} mm  " if table else "") +
                f"| body {self.min_body_distance()[0]*1000:4.0f} mm  "
                + limit + f"| speed x{self.speed_scale:g}  | grip {self.jaw_gap_mm():3.0f} mm  "
                f"| recorded {n_recorded}{extra}")


class TerminalKeys:
    def __init__(self, hold_delay, release_delay):
        self.hold_delay, self.release_delay = hold_delay, release_delay
        self.lock = threading.Lock()
        self.pressed, self.taps, self.commands = {}, [], []
        self.finished = False

    def _on_press(self, key):
        with self.lock:
            if key in MOTION_KEYS:
                if key not in self.pressed:
                    self.pressed[key] = time.perf_counter()
                    self.taps.append(key)
            else:
                self.commands.append(key)

    def _on_release(self, key):
        with self.lock:
            self.pressed.pop(key, None)

    def _listen(self):
        from sshkeyboard import listen_keyboard
        try:
            listen_keyboard(on_press=self._on_press, on_release=self._on_release, until="esc", sequential=True,
                            delay_second_char=self.release_delay)
        finally:
            self.finished = True

    def start(self):
        threading.Thread(target=self._listen, daemon=True).start()

    def stop(self):
        """End the listener and wait until it has given the terminal back."""
        from sshkeyboard import stop_listening
        stop_listening()
        end = time.perf_counter() + 2.0
        while not self.finished and time.perf_counter() < end:
            time.sleep(0.02)

    def poll(self):
        now = time.perf_counter()
        with self.lock:
            taps, commands = self.taps, self.commands
            self.taps, self.commands = [], []
            held = [k for k, t in self.pressed.items() if now - t >= self.hold_delay]
        return taps, held, commands


class CameraView:
    """A window showing one of the model's cameras, refreshed at 10 Hz."""

    def __init__(self, model, camera):
        import cv2
        self.cv2, self.camera, self.next = cv2, camera, 0.0
        self.renderer = mujoco.Renderer(model, 480, 848)

    def show(self, data):
        now = time.perf_counter()
        if self.renderer is None or now < self.next:
            return
        self.next = now + 0.1
        try:
            self.renderer.update_scene(data, camera=self.camera)
            self.cv2.imshow(self.camera, self.renderer.render()[..., ::-1])
            self.cv2.waitKey(1)
        except Exception as exc:
            print(f"\n{self.camera} view disabled: {exc}")
            self.close()

    def close(self):
        """Free the GL context here, in order, rather than leaving it to interpreter exit."""
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None


def handle_common_key(core, c, record):
    if c == "[":
        core.change_speed(0.5)
    elif c == "]":
        core.change_speed(2.0)
    elif c == "v":
        core.set_gripper(core.grip_open)
    elif c == "b":
        core.set_gripper(core.grip_closed)
    elif c == "h":
        core.anchor()
    elif c == "r":
        record()
    elif c == "p":
        print("\n" + np.array2string(np.linalg.inv(core.pelvis_pose()) @ core.tcp_pose(), precision=4, suppress_small=True))
    else:
        return False
    return True


class open_viewer:
    """MuJoCo's passive viewer as a context manager that also WAITS for its window thread to end.

    mujoco's own handle only asks the window to close. The window thread is then still tearing down
    its GL context when the interpreter exits, which crashed the process (exit code 139) after
    everything else had finished."""

    def __init__(self, core):
        import mujoco.viewer
        before = set(threading.enumerate())
        self.viewer = mujoco.viewer.launch_passive(core.model, core.data, show_left_ui=False, show_right_ui=False)
        self.threads = [t for t in threading.enumerate() if t not in before]
        self.viewer.cam.lookat[:] = core.tcp_pose()[:3, 3]
        self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 1.8, 140, -22

    def __enter__(self):
        return self.viewer

    def __exit__(self, *exc):
        self.viewer.close()
        for thread in self.threads:
            thread.join(timeout=5.0)


def run_sim(core, args):
    if not sys.stdin.isatty():
        sys.exit("keyboard teleop needs an interactive terminal; use --selftest for a headless check")
    from sshkeyboard import stop_listening

    path = TEACH_DIR / f"hv1v2_sim_{core.arm}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    keys = TerminalKeys(core.hold_delay, args.release_delay)
    views = [CameraView(core.model, name) for name, on in (("head_cam", args.head_view), ("hand_cam", args.hand_view)) if on]
    n_recorded = 0

    def record():
        nonlocal n_recorded
        rec = core.record(path, dict(mode="sim"))
        n_recorded += 1
        p = np.array(rec["T_tcp_cube"])[:3, 3]
        print(f"\n[recorded #{n_recorded}] TCP {np.round(rec['tcp_xyz_in_pelvis_m'], 4)} m in pelvis | "
              f"cube in TCP frame {np.round(p * 1000, 1)} mm | gap {rec['gripper_gap_mm']:.0f} mm")

    print(KEY_HELP)
    print(f"simulation, HV1V2 {core.arm} arm; recording to {path}\n")
    keys.start()
    try:
        with open_viewer(core) as viewer:
            next_status = 0.0
            while viewer.is_running() and not keys.finished:
                t0 = time.perf_counter()
                taps, held, commands = keys.poll()
                for c in commands:
                    handle_common_key(core, c, record)
                core.apply(core.dt, held, taps)
                viewer.sync()
                now = time.perf_counter()
                if now >= next_status:
                    print("\r" + core.status(n_recorded), end="", flush=True)
                    next_status = now + 0.2
                for view in views:
                    view.show(core.data)
                time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
    finally:
        stop_listening()
        for view in views:
            view.close()
        if views:
            views[0].cv2.destroyAllWindows()
    print(f"\n{n_recorded} poses recorded -> {path}" if n_recorded else "\nnothing recorded")


# ---------------------------------------------------------------------------------------------
# The real robot, through the merai SDK (hv1v2/merai_arm.py)
# ---------------------------------------------------------------------------------------------
PARK_TOL = 0.03               # rad: nearer the READY pose than this counts as being there
PATH_CLEAR_M = 0.010          # a move to READY that brings the arm nearer the body than this needs the word "move"
TRACK_WARN, TRACK_YIELD, TRACK_YIELD_S = 0.10, 0.20, 0.5      # rad away from where gravity alone puts the arm
STALE_NOTE_S = 0.5
TILT_NOTE = np.deg2rad(8.0)

REAL_HELP = """On the real robot the keys are the same, with these differences:
    v / b    open / close the Dex1 (closing stops on whatever is between the jaws, 0.6 N.m), if its
             service is running on the robot. The jaws let go 1 s after this program ends.
    h        re-anchor the target, and continue after the arm has given way to something
    esc      stop moving. The arm HOLDS; you are then asked before it goes to the READY pose and is released.
    Ctrl-C   release now, without going to READY first (debug: the arm sinks, damped; walk: the policy homes it)
"""


def real_report(core, q, ready):
    """What the robot looks like right now, and what the move to the READY pose would be.

    Returns True when that move brings the arm NEARER the body than PATH_CLEAR_M. An arm that is
    already that near and only moves away is not such a move: nothing it does adds a contact."""
    T_p, T_c = core.measured(q)
    T = np.linalg.inv(T_p) @ T_c
    tilt, heading, roll = gripper_angles(T[:3, :3])
    q_arm = np.array([q[j] for j in core.arm_joints])
    dist, body = core.min_body_distance(core.data_measured)
    margins = np.minimum(q_arm - core.arm_range[:, 0], core.arm_range[:, 1] - q_arm)
    print(f"  {core.arm} arm, deg: " + "  ".join(f"{j.replace(core.arm + '_', '').replace('_joint', '')} {np.degrees(v):+.1f}"
                                              for j, v in zip(core.arm_joints, q_arm)))
    print(f"  TCP in the pelvis frame {np.round(T[:3, 3], 3)} m, tilt {tilt:+.0f} deg, heading {heading:+.0f} deg, roll {roll:+.0f} deg")
    print(f"  arm to body {dist*1000:.0f} mm ({body}); nearest joint limit {np.degrees(margins.min()):.1f} deg away "
          f"({core.arm_joints[int(np.argmin(margins))]})")
    away = float(np.abs(ready - q_arm).max())
    if away <= PARK_TOL:
        print("  the arm is at the READY pose")
        return False
    clear, where, at_start = core.path_clearance(q, ready)
    core.measured(q)
    print("  to the READY pose, deg: " + "  ".join(f"{t:+.0f}" for t in np.degrees(ready - q_arm)) + "   (straight in joint space)")
    closer = clear < PATH_CLEAR_M and clear < at_start - 0.002
    if closer:
        print(f"  THAT MOVE BRINGS THE ARM TO {clear*1000:.0f} mm FROM THE BODY IN THE MODEL, {where:.0%} of the way "
              f"(it is {at_start*1000:.0f} mm away now).")
    elif where == 0.0:
        print(f"  on that move the arm is nearest the body where it is now ({at_start*1000:.0f} mm) and only moves away from it")
    elif where == 1.0:
        print(f"  on that move the arm is nearest the body at the READY pose itself ({clear*1000:.0f} mm)")
    else:
        print(f"  on that move the arm comes within {clear*1000:.0f} mm of the body, {where:.0%} of the way")
    print("  only the robot's own body is checked: a table or a person is not in the model")
    return closer


class RealRobot:
    """
    The real arm, and everything around a session on it that is not the session itself: look first,
    ask, take the arm, go to READY; at the end go back to READY and release. This file's teleop and
    hv1v2/tibial_base_plate_pick_place_VS.py both run inside it, so the two cannot differ in how
    they take the robot and give it back.

        robot = RealRobot(args)
        code = robot.look()              # reads only; an exit code when it should go no further
        try:
            if robot.take():             # 'yes', hold, READY
                ... a loop calling robot.service() once a cycle ...
                robot.finish()           # back to READY, asked first
        finally:
            robot.close()                # release
    """

    def __init__(self, args, ask=input, show=True):
        import merai_arm as MA
        self.MA, self.args, self.ask, self.show = MA, args, ask, show
        self.interface, self.domain = MA.network(args.interface, args.domain)
        # Also in the environment, before the SDK is imported: every part of it then agrees on the network.
        os.environ["MERAI_INTERFACE"], os.environ["MERAI_DOMAIN_ID"] = self.interface, str(self.domain)
        self.sdk = MA.load_sdk(args.sdk)
        J = self.J = self.sdk.joints
        m = self.sdk.merai
        self.errors = (RuntimeError, m.MeraiError, m.ConnectionTimeoutError, m.StaleDataError)
        self.mode = args.real
        self.core = TeleopCore(xml=args.xml, arm=args.arm, rate_hz=MA.RATE_HZ, lin_speed=args.speed,
                               max_joint_vel=MA.IK_JOINT_VEL, upper_arm_clear=args.upper_arm_clear, avoid_table=False,
                               hand_clear=MA.HAND_CLEAR_M, joint_limits=J.LIMITS)
        self.core.hide_scene()
        self.ready = np.array([J.HOME[j] for j in self.core.arm_joints])
        self.ff = float(np.clip(args.gravity_comp, 0.0, 1.0)) if self.mode == "debug" else 0.0
        self.link = self.viewer = self._viewer_cm = self.gripper = None
        self.q, self.g, self.tilt = None, np.zeros(7), None
        self.stale_since = None
        self._old_handlers = {}

    # ---- 1. look, without taking anything -------------------------------------------------
    def look(self):
        """Read the robot and print what it would do. Returns an exit code if this is as far as it
        goes (wrong mode, or --check-real), None to carry on."""
        MA, core, mode = self.MA, self.core, self.mode
        print(f"SDK {self.sdk.path}\nnetwork card {self.interface}, DDS domain {self.domain}; "
              "reading the robot (nothing is sent) ...")
        try:
            robot_mode, self.q, self.tilt = MA.look(self.sdk, self.interface, self.domain)
        except self.errors as exc:
            sys.exit(f"could not read the robot on {self.interface}, domain {self.domain}: {exc}\n"
                     "Is it switched on, is this machine on its network, are the card and the domain right?")
        self.robot_mode = robot_mode
        print(f"robot mode: {robot_mode}" + ("" if self.tilt is None else f" | pelvis tilt {np.degrees(self.tilt):.1f} deg"))
        real_report(core, self.q, self.ready)
        J = self.J
        outside = [j for j in J.JOINTS if not J.LIMITS[j][0] <= self.q[j] <= J.LIMITS[j][1]]
        if outside:
            print("  outside the limits the SDK accepts (move them inside by hand): " + ", ".join(outside))
        # The Dex1, if its service is running on the robot. Connecting only listens: the SDK's
        # client sends nothing until the first command.
        try:
            self.gripper = MA.Gripper(self.sdk, core.arm, self.interface, self.domain)
            print(f"  Dex1 ({core.arm}): connected, jaws {self.gripper.last_gap:.0f} mm open"
                  + (", holding something" if self.gripper.holding() else ""))
        except RuntimeError as exc:
            print(f"  Dex1 ({core.arm}): NOT available -- {exc}")
        if robot_mode != MA.MODES[mode]:
            print(f"--real {mode} needs the robot in {MA.MODES[mode]}; it is in {robot_mode}. Nothing was sent.\n"
                  + ("Hang the robot on the crane, then: python3 tools/mode.py debug   (in the SDK folder)" if mode == "debug"
                     else "On the pad: LB+B (READY), then LB + D-pad right (WALK_TELEOP)"))
            self.drop_gripper()
            return 1
        if self.args.check_real:
            print("check only: the robot is in the right mode; nothing was sent")
            self.drop_gripper()
            return 0 if not outside else 1
        return None

    def drop_gripper(self):
        if self.gripper is not None:
            self.gripper.shutdown()
            self.gripper = None

    def jaw_q(self):
        """The model's finger joint value that shows the real jaws' gap, or None without a gripper."""
        if self.gripper is None:
            return None
        gap = self.gripper.gap_mm()
        gap = self.gripper.last_gap if gap is None else gap
        core = self.core
        return float(np.clip((gap - core.gap0_mm) / core.gap_per_q, core.grip_closed, core.grip_open))

    # ---- 2 and 3. take the arm, go to READY -----------------------------------------------
    def take(self):
        """Ask, take the arm (it holds where it is), then ask and move it to READY. False if the
        operator declined either; the caller's `finally: close()` releases whatever was taken."""
        import signal
        MA, core, mode, ask = self.MA, self.core, self.mode, self.ask
        print(f"\nAbout to take the robot's upper body in {self.robot_mode}: the {core.arm} arm for teleop, the other arm,")
        print("the head and the waist yaw held where they are. Nothing moves when it is taken.")
        if mode == "debug":
            print(f"Gravity compensation {self.ff:.0%} of the model (Dex1, camera mount and D405 included)."
                  + ("" if self.tilt is None or self.tilt < TILT_NOTE else
                     f"\n  NOTE the pelvis is tilted {np.degrees(self.tilt):.0f} deg and the model assumes upright: it will be approximate."))
            print("When this program ends the robot goes to DAMPING: the shoulder and elbow are then damped, not held.")
        else:
            print("No gravity compensation in this mode (the policy takes positions only): expect the hand to")
            print("hang up to about 9 cm below the target at full reach. 0.25 s after this program stops sending,")
            print("for any reason, the robot brings both arms home by itself at up to 2 rad/s.")
        print("Hands clear, someone at the pad / the stop.")
        if ask("Type 'yes' to take the arm: ").strip().lower() != "yes":
            print("not taken; nothing was sent")
            return False

        self.link = link = MA.ArmLink(self.sdk, mode, core.arm, self.interface, self.domain)

        def stop_signal(signum, frame):
            raise KeyboardInterrupt
        self._old_handlers = {sig: signal.signal(sig, stop_signal) for sig in (signal.SIGTERM, signal.SIGHUP)}
        if self.show:
            self._viewer_cm = open_viewer(core)
            self.viewer = self._viewer_cm.__enter__()

        link.start()
        self.service()
        self.follow_command()
        t_end = time.perf_counter() + MA.GAIN_RAMP_S + 0.5
        while not link.stiff and time.perf_counter() < t_end:
            self.service()
            self.draw()
            time.sleep(core.dt)
        print(f"the {core.arm} arm is held" + (f" (gains up, feed-forward {np.round(link.feedforward(), 1)} N.m)" if mode == "debug" else ""))

        # To the READY pose, where the IK starts with known clearance.
        q_arm = np.array([self.q[j] for j in core.arm_joints])
        if np.abs(q_arm - self.ready).max() > PARK_TOL:
            go = "move" if real_report(core, self.q, self.ready) else ""
            answer = ask(("Press Enter" if go == "" else "Move the arm clear by hand and start again, or type move")
                         + " to move the arm to READY; type q to release it and quit: ").strip().lower()
            if answer != go:
                print("released without moving")
                return False
            self.park("start")
        return True

    # ---- once a cycle ---------------------------------------------------------------------
    def service(self, extra_tau=None):
        """Fresh state into the two models, and the gravity torque (plus extra_tau, N.m on the arm's
        joints: a held part's weight) onto the wire. False when the newest joint state is too old."""
        core, link = self.core, self.link
        link.check()
        fresh = link.read()
        if fresh is None:
            self.stale_since = self.stale_since or time.perf_counter()
            return False
        self.stale_since = None
        self.q = fresh
        core.measured(fresh)
        self.g = core.gravity_torque()
        if self.mode == "debug" and (self.ff or extra_tau is not None):
            link.set_feedforward(self.ff * self.g + (0.0 if extra_tau is None else np.asarray(extra_tau, float)))
        core.set_joints(fresh, skip=core.arm_joints)
        if self.gripper is not None:
            self.gripper.check()
            core.set_gripper(self.jaw_q())                     # the model's jaws are where the real ones read
        return True

    def arm_q(self):
        """The arm as last measured, 7 values."""
        return np.array([self.q[j] for j in self.core.arm_joints])

    def follow_command(self):
        """Put the IK on the command being sent, and its target on that pose."""
        core = self.core
        core.set_joints(dict(zip(core.arm_joints, self.link.command())))
        core.reset_posture()
        core.anchor()

    def draw(self):
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()

    def running(self):
        """False once the window has been closed."""
        return self.viewer is None or self.viewer.is_running()

    def park(self, what):
        core, link = self.core, self.link
        seconds = link.move_to(self.ready)
        print(f"{what}: moving to READY over {seconds:.1f} s ...")
        try:
            while link.moving:
                t0 = time.perf_counter()
                self.service()
                self.follow_command()
                self.draw()
                time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
        except BaseException:
            link.halt()
            raise
        end = time.perf_counter() + 0.5
        while time.perf_counter() < end:
            self.service()
            time.sleep(core.dt)
        self.follow_command()

    # ---- 5. finished: the arm holds until told what to do -----------------------------------
    def finish(self):
        link = self.link
        link.check()
        link.halt()
        self.follow_command()
        if self.gripper is not None and self.gripper.holding():
            print("\nTHE JAWS ARE HOLDING SOMETHING. 1 s after this program ends the robot switches the gripper's motor "
                  "off and it is let go. Press Ctrl-C now to keep it from moving to READY first, or take the part.")
        if np.abs(link.command() - self.ready).max() > PARK_TOL:
            self.service()
            print("\nthe arm is holding where it is.")
            go = "move" if real_report(self.core, self.q, self.ready) else ""
            after = ("then DAMPING" if self.mode == "debug" else "then the policy keeps it there")
            while True:
                answer = self.ask(("Press Enter" if go == "" else "Type move") + f" to move it to READY and release ({after}), "
                                  "or type stay to release it right here: ").strip().lower()
                if answer in (go, "stay"):
                    break
            if answer == go:
                self.park("end")

    def close(self, note=""):
        """Release the arm and close the window. Safe to call whatever happened before."""
        import signal
        link = self.link
        try:
            if link is not None:
                if self.mode == "debug" and link.error is None and link.live:
                    print(f"gains down over {self.MA.RELEASE_S:.0f} s, then DAMPING ...")
                link.release()
        finally:
            if self._viewer_cm is not None:
                self._viewer_cm.__exit__(None, None, None)
                self._viewer_cm = self.viewer = None
            for sig, handler in self._old_handlers.items():
                signal.signal(sig, handler)
            self._old_handlers = {}
            try:
                self.drop_gripper()                            # its motor goes off 1 s later
            except Exception as exc:
                print(f"[gripper] {exc}", file=sys.stderr)
            if link is not None:
                print(f"released after {link.sent} commands. " + note)


def run_real(args, keys=None, ask=input, show=True):
    """Teleoperate the real arm. keys / ask / show exist so hv1v2/check_real_teleop.py can drive this
    against the SDK's fake robot without a terminal or a window."""
    robot = RealRobot(args, ask, show)
    code = robot.look()
    if code is not None:
        return code
    core, mode = robot.core, robot.mode
    if keys is None:
        if not sys.stdin.isatty():
            sys.exit("keyboard teleop needs an interactive terminal")
        keys = TerminalKeys(core.hold_delay, args.release_delay)
    path = TEACH_DIR / f"hv1v2_real_{core.arm}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    state = dict(n_recorded=0, yielded=False, over_since=None, resyncs=0, paused=False, note_grip=True)

    def record():
        link = robot.link
        T_p, T_c = core.measured(robot.q)
        rec = core.record(path, dict(mode=f"real-{mode}", T_pelvis_tcp_measured=(np.linalg.inv(T_p) @ T_c).tolist(),
                                     measured_q=robot.q, arm_q_sent=link.command().tolist(),
                                     feedforward_nm=link.feedforward().tolist()), scene=False)
        state["n_recorded"] += 1
        meas = np.array(rec["T_pelvis_tcp_measured"])[:3, 3]
        print(f"\n[recorded #{state['n_recorded']}] TCP commanded {np.round(rec['tcp_xyz_in_pelvis_m'], 4)} m, "
              f"measured {np.round(meas, 4)} m in pelvis")

    def real_key(c):
        if c in ("v", "b") and robot.gripper is not None:
            robot.gripper.open() if c == "v" else robot.gripper.close()
        elif c in ("v", "b"):
            if state["note_grip"]:
                print("\nno Dex1 is connected (see the line printed at the start); v / b do nothing")
                state["note_grip"] = False
        elif c == "h":
            robot.follow_command()
            if state["yielded"]:
                state["yielded"], state["over_since"] = False, None
                print("\ncontinuing from where the arm is")
        else:
            handle_common_key(core, c, record)

    listening, taken = False, False
    try:
        taken = robot.take()
        if not taken:
            return 1
        link = robot.link

        # 4. Teleop.
        print("\n" + KEY_HELP + REAL_HELP)
        print(f"real robot ({mode}), {core.arm} arm; poses recorded with r go to {path}\n")
        keys.start()
        listening = True
        next_status = 0.0
        while robot.running() and not keys.finished:
            t0 = time.perf_counter()
            fresh = robot.service()
            taps, held, commands = keys.poll()
            for c in commands:
                real_key(c)

            # walk mode only: WALK_DECOUPLED pauses the stream and the policy takes the arms home
            if not link.live or link.resyncs != state["resyncs"]:
                if not state["paused"]:
                    print(f"\nthe robot is in {link.mode_name()}: paused, the policy holds the arms")
                state["paused"] = True
                if link.live:
                    state["resyncs"], state["paused"] = link.resyncs, False
                    robot.follow_command()
                    print("\nresumed from where the arm is")
                elif fresh:
                    core.set_joints({j: robot.q[j] for j in core.arm_joints})
                    core.reset_posture()
                    core.anchor()
            stale = robot.stale_since is not None
            if stale or state["yielded"] or state["paused"]:
                taps, held = [], []
            core.apply(core.dt, held, taps)
            if link.live:
                link.set_target(core.arm_q())

            # The arm against its command, less what gravity explains: what is left is something pushing.
            q_arm = robot.arm_q()
            kp = link.kp()
            sag = -(robot.g - link.feedforward()) / kp
            dev = q_arm - link.command()
            push = float(np.abs(dev - sag).max())
            if fresh and link.live and not state["yielded"] and push > TRACK_YIELD:
                state["over_since"] = state["over_since"] or time.perf_counter()
                if time.perf_counter() - state["over_since"] > TRACK_YIELD_S:
                    # Put the command where the arm is (plus its sag), so it stops pushing and stays there.
                    worst = core.arm_joints[int(np.argmax(np.abs(dev - sag)))]
                    core.set_joints(dict(zip(core.arm_joints, np.clip(q_arm - sag, core.arm_range[:, 0], core.arm_range[:, 1]))))
                    core.reset_posture()
                    core.anchor()
                    link.set_target(core.arm_q())
                    state["yielded"] = True
                    print(f"\n{worst} is {push:.2f} rad from where it should be: the arm has stopped pushing and holds "
                          "where it is. Clear it, then press h to continue.")
            else:
                state["over_since"] = None

            robot.draw()
            now = time.perf_counter()
            if now >= next_status:
                T_p, T_c = core.measured(robot.q)
                droop = float(np.linalg.norm(T_c[:3, 3] - core.tcp_pose()[:3, 3]))
                real_body = core.min_body_distance(core.data_measured)[0]
                flag = ("  NO STATE" if stale and now - robot.stale_since > STALE_NOTE_S else
                        "  GAVE WAY: press h" if state["yielded"] else "  PAUSED" if state["paused"] else
                        "  PUSHING?" if push > TRACK_WARN else "")
                print("\r" + core.status(state["n_recorded"], f" | real: {droop*1000:3.0f} mm off, body {real_body*1000:3.0f} mm, "
                                         f"push {push:.2f} rad{flag}", table=False), end="", flush=True)
                next_status = now + 0.2
            time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))

        if listening:
            keys.stop()
            listening = False
        robot.finish()
    except KeyboardInterrupt:
        print("\nstopped: releasing the arm where it is")
    except robot.errors as exc:
        print(f"\nstopped: {exc}")
    finally:
        if listening:
            keys.stop()
        n = state["n_recorded"]
        robot.close(f"{n} poses recorded -> {path}" if n else "nothing recorded")
    return 0


def run_selftest(core):
    """Every motion key, tapped and held, from the home pose: did the TCP do that and nothing else?"""
    script = [("w", 1.0), ("s", 0.5), ("a", 0.8), ("d", 0.4), ("q", 0.6),
              ("z", 1.0), ("x", 0.5), ("i", 1.0), ("k", 0.5), ("j", 1.0), ("l", 0.5),
              ("s", 0.05), ("k", 0.05), ("e", 6.0)]
    T_home = np.linalg.inv(core.pelvis_pose()) @ core.tcp_pose()
    print(f"HV1V2 {core.arm} arm | home TCP in pelvis {np.round(T_home[:3, 3], 3)} m | jaws "
          f"{core.jaw_gap_mm(core.grip_closed):.1f} mm closed .. {core.jaw_gap_mm(core.grip_open):.1f} mm open "
          f"(q {core.grip_closed:+.4f} .. {core.grip_open:+.4f})")
    print(f"{'key':>3} {'hold s':>6} {'expected':>10} {'moved':>10} {'position':>9} {'other rot':>9}  result")
    passed = True
    for key, hold in script:
        T0 = core.tcp_pose()
        taps = [key]
        for i in range(max(1, int(round(hold / core.dt)))):
            held = [key] if i * core.dt >= core.hold_delay else []
            core.apply(core.dt, held, taps)
            taps = []
        for _ in range(int(0.5 / core.dt)):
            core.apply(core.dt, [], [])
        T1 = core.tcp_pose()
        axis, sign = MOTION_KEYS[key]
        held_time = max(0.0, hold - core.hold_delay)
        note = "tap = one step" if hold < core.hold_delay else ""
        total_rot = float(np.degrees(np.linalg.norm(rotvec(T1[:3, :3] @ T0[:3, :3].T))))
        if axis < 3:
            expected = core.step_lin + core.lin_speed * held_time
            moved = sign * (T1[axis, 3] - T0[axis, 3])
            off = float(np.linalg.norm(np.delete(T1[:3, 3] - T0[:3, 3], axis)))
            if key == "e" and hold > 2:
                # held down into the table: it must go down, and stop above the table rather than in it
                clear = core.min_hand_table_distance()
                ok = moved > 0.02 and clear > 0.5 * HAND_CLEAR_M
                note = f"long hold down; stopped {clear*1000:.1f} mm above the table"
            else:
                ok = moved > 0.6 * expected and off < 0.003 + 0.2 * abs(moved) and total_rot < 1.0
            print(f"{key:>3} {hold:6.2f} {expected*1000:8.1f}mm {moved*1000:8.1f}mm {off*1000:7.1f}mm {total_rot:8.1f}°  "
                  f"{'PASS' if ok else 'FAIL'} {note}")
        else:
            expected = np.degrees(core.step_ang + core.ang_speed * held_time)
            R0, R1 = T0[:3, :3], T1[:3, :3]
            if axis == 3:
                R_rel = R1 @ R0.T
                change, kind = float(np.degrees(np.arctan2(R_rel[1, 0], R_rel[0, 0]))), "yaw"
            elif axis == 4:
                change, kind = gripper_angles(R1)[0] - gripper_angles(R0)[0], "tilt"
            else:
                R_rel = R0.T @ R1
                change, kind = float(np.degrees(np.arctan2(R_rel[2, 1], R_rel[1, 1]))), "roll"
            moved = sign * change
            off = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
            other = abs(total_rot - abs(change))
            ok = moved > 0.6 * expected and off < 0.003 and other < 1.0
            print(f"{key:>3} {hold:6.2f} {expected:8.1f}°  {moved:8.1f}°  {off*1000:7.1f}mm {other:8.1f}°  "
                  f"{'PASS' if ok else 'FAIL'} {kind} {note}")
        passed &= bool(ok)

    # the gripper keys, and that they do what they say on a hand whose +q opens
    core.set_gripper(core.grip_closed)
    closed = core.jaw_gap_mm()
    core.set_gripper(core.grip_open)
    opened = core.jaw_gap_mm()
    ok = opened > closed + 80.0 and closed < 2.0
    passed &= ok
    print(f"  b / v  jaws {closed:.1f} mm closed, {opened:.1f} mm open  {'PASS' if ok else 'FAIL'}")

    t = np.array(core.solve_times) * 1000.0
    budget = core.dt * 1000.0
    ok = core.ik_failures == 0 and float(np.percentile(t, 99)) < budget
    passed &= ok
    print(f"  IK: {len(t)} solves, mean {t.mean():.2f} ms, 99% {np.percentile(t, 99):.2f} ms, worst {t.max():.2f} ms "
          f"(one cycle at {1.0/core.dt:.0f} Hz is {budget:.1f} ms), {core.ik_failures} without a solution  "
          f"{'PASS' if ok else 'FAIL'}")
    dist, name = core.min_body_distance()
    print(f"  end of test: arm to body {dist*1000:.0f} mm ({name}), hand to table {core.min_hand_table_distance()*1000:.0f} mm, "
          f"limiting joint {core.limiting_joint()[0]} with {np.degrees(core.limiting_joint()[1]):.1f} deg left")
    print("\nSELFTEST " + ("PASSED" if passed else "FAILED"))
    return passed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=KEY_HELP)
    ap.add_argument("--arm", choices=("right", "left"), default="right")
    ap.add_argument("--xml", default=str(XML))
    ap.add_argument("--rate", type=float, default=200.0, help="IK / control rate, Hz")
    ap.add_argument("--speed", type=float, default=0.03, help="held-key linear speed, m/s")
    ap.add_argument("--release-delay", type=float, default=0.55)
    ap.add_argument("--head-view", action="store_true", help="show the head camera image")
    ap.add_argument("--hand-view", action="store_true", help="show the right hand's D405 image")
    ap.add_argument("--upper-arm-clear", type=float, default=UPPER_ARM_CLEAR_M, metavar="M",
                    help="upper arm to body clearance the IK keeps, metres (0 = off)")
    ap.add_argument("--selftest", action="store_true", help="headless scripted check")
    real = ap.add_argument_group("the real robot (merai SDK, Python 3.12: run with ~/hv1v2-venv/bin/python)")
    real.add_argument("--real", choices=("debug", "walk"),
                      help="debug: robot hung on the crane in DEBUG, upper body only, gravity compensation. "
                           "walk: robot standing in WALK_TELEOP, balanced by its policy")
    real.add_argument("--check-real", action="store_true",
                      help="with --real: read the robot, print what it would do, and stop. Sends nothing")
    real.add_argument("--gravity-comp", type=float, default=1.0, metavar="FRACTION",
                      help="debug mode: share of the model's gravity torque sent as feed-forward, 0 .. 1")
    real.add_argument("--sdk", default=None, help="folder of merai_sdk2 (default $MERAI_SDK, then the one in ~/Pictures)")
    real.add_argument("--interface", default=None, help="network card on the robot's network (default $MERAI_INTERFACE)")
    real.add_argument("--domain", type=int, default=None, help="the robot's DDS domain (default $MERAI_DOMAIN_ID)")
    args = ap.parse_args()
    if not Path(args.xml).exists():
        sys.exit(f"{args.xml} is missing; run hv1v2/make_hv1v2_dex1_urdf.py and then hv1v2/build_teleop_scene.py")
    if args.check_real and not args.real:
        ap.error("--check-real needs --real debug or --real walk")
    if args.real:
        if args.selftest or args.head_view or args.hand_view:
            ap.error("--selftest, --head-view and --hand-view are for the simulation (the views are simulated cameras)")
        sys.exit(run_real(args))
    core = TeleopCore(xml=args.xml, arm=args.arm, rate_hz=args.rate, lin_speed=args.speed,
                      upper_arm_clear=args.upper_arm_clear)
    if args.selftest:
        sys.exit(0 if run_selftest(core) else 1)
    run_sim(core, args)


if __name__ == "__main__":
    main()
