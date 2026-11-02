#!/usr/bin/env python3
"""Keyboard teleoperation of both G1 arms in the wrist-camera scene (scene.xml).

Same keys and mink differential IK as teleop/keyboard_teleop.py, but here the IK
output drives the scene's position servos and the physics runs, so the grippers
push and grasp the hex rod and the tube. Both arms are solved together: the
active arm follows the keys, the other holds its pose, and each hand keeps clear
of the body, the table and the other hand.

    ~/miniforge3/envs/tv/bin/python g1_wristcam_scene/keyboard_teleop.py [--arm left]
    ~/miniforge3/envs/tv/bin/python g1_wristcam_scene/keyboard_teleop.py --selftest

The terminal needs keyboard focus; the viewer and the wrist-camera window only display.
"""
import argparse
import datetime
import json
import sys
import threading
import time
from pathlib import Path

import mink
import mujoco
import numpy as np

from view_scene import SCENE, render_cams

ROOT = Path(__file__).resolve().parent.parent
TEACH_DIR = ROOT / "data" / "teach"

KEY_HELP = """Keys -- the TERMINAL needs keyboard focus:
    t        switch active arm (left / right); the other arm holds its pose
    w / s    TCP forward / back           robot +x / -x   (pelvis frame: x forward, y left, z up)
    a / d    TCP left / right             robot +y / -y
    q / e    TCP up / down                robot +z / -z
    z / x    turn gripper about vertical  counter-clockwise / clockwise seen from above
    u / o    turn gripper about vertical  (same as z / x)
    i / k    tilt gripper tip up / down   about the horizontal axis across the gripper
    j / l    roll gripper about its axis  counter-clockwise / clockwise looking along the fingers
             tap = one fine step; hold = continuous motion; rotations pivot about the TCP
    [ / ]    halve / double speed         v / b   open / close active gripper (slowly, --grip-speed)
    h        re-anchor target on TCP      r       record pose      p   print pose
    n        reset robot and objects to the home keyframe
    esc      quit
"""

SIDES = ("left", "right")
OBJECTS = ("hex_rod", "tube")
BODY_BODIES = ["torso_link", "logo_link", "head_link"] + [
    f"{s}_{b}" for s in SIDES for b in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link")]
MOTION_KEYS = {"w": (0, +1), "s": (0, -1), "a": (1, +1), "d": (1, -1), "q": (2, +1), "e": (2, -1),
               "z": (3, +1), "x": (3, -1), "u": (3, +1), "o": (3, -1),
               "i": (4, -1), "k": (4, +1), "j": (5, -1), "l": (5, +1)}
MAX_TILT = np.deg2rad(89.5)
LIMIT_WARN = 0.2
MIN_DIST, DETECT_DIST = 0.005, 0.05     # IK keeps hands / upper arms this far from obstacles
# The fingertips may go much closer to the table: the rod lying on it is only
# 8.4 mm tall, widest 4.2 mm up, and a pinch above that squeezes it into the table.
FINGER_TABLE_DIST = 0.001
CLEARANCE_FLOOR, FINGER_TABLE_FLOOR = 0.003, 0.0005   # IK steps that get closer than these are rejected
MAX_TICK = 0.05     # a slow frame (both wrist cameras take ~30 ms to render) still moves keys in real time
# Jaw closing / opening speed, m/s (the URDF allows 0.2 m/s per finger). Closing on the
# tube moved the TCP 0.33 mm when instant and 0.17 mm at this speed; it takes ~1.5 s
# from the home opening down to the tube and ~4.7 s for the full stroke.
GRIP_SPEED = 0.02
# This scene's Dex1 (bundled with the mode 15 URDF) opens with +q, so closed and open
# are the lower and upper limits of its finger joints, read from the model.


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


def pose(xpos, xmat):
    T = np.eye(4)
    T[:3, :3] = np.asarray(xmat).reshape(3, 3)
    T[:3, 3] = xpos
    return T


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


class TwoArmTeleop:
    """mink IK on a kinematic reference (self.cfg) whose arm joints are the servo
    targets of the physics (self.data)."""

    def __init__(self, xml=SCENE, arm="right", rate_hz=100.0, lin_speed=0.03, ang_speed_deg=20.0,
                 step_lin=0.005, step_ang_deg=2.0, hold_delay=0.30, leash_lin=0.04, leash_ang_deg=15.0,
                 max_joint_vel=1.5, grip_speed=GRIP_SPEED):
        m = self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.grip_rate = grip_speed / 2          # per finger: both fingers move, so the jaw closes twice as fast
        self.data = mujoco.MjData(m)
        self.cfg = mink.Configuration(m)
        self.active = arm
        self.dt = 1.0 / rate_hz
        self.lin_speed, self.ang_speed = lin_speed, np.deg2rad(ang_speed_deg)
        self.step_lin, self.step_ang = step_lin, np.deg2rad(step_ang_deg)
        self.hold_delay = hold_delay
        self.leash_lin, self.leash_ang = leash_lin, np.deg2rad(leash_ang_deg)
        self.speed_scale = 1.0

        act_of_joint = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)
                        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
        self.arm_joints = {s: arm_joint_names(s) for s in SIDES}
        self.arm_qadr = {s: np.array([m.jnt_qposadr[m.joint(j).id] for j in self.arm_joints[s]]) for s in SIDES}
        self.arm_range = {s: np.array([m.jnt_range[m.joint(j).id] for j in self.arm_joints[s]]) for s in SIDES}
        self.arm_act = {s: np.array([act_of_joint[m.joint(j).id] for j in self.arm_joints[s]]) for s in SIDES}
        fingers = {s: [m.joint(f"{s}_dex1_finger_joint_{k}").id for k in (1, 2)] for s in SIDES}
        self.finger_qadr = {s: [m.jnt_qposadr[j] for j in fingers[s]] for s in SIDES}
        self.grip_act = {s: act_of_joint[fingers[s][0]] for s in SIDES}
        self.grip_closed, self.grip_open = (float(v) for v in m.jnt_range[fingers["right"][0]])
        self.finger_geoms = {s: [subtree_geoms(m, f"{s}_dex1_finger_link_{k}")[0] for k in (1, 2)] for s in SIDES}
        arm_dofs = {int(m.jnt_dofadr[m.joint(j).id]) for s in SIDES for j in self.arm_joints[s]}

        self.tcp_task = {s: mink.FrameTask(f"{s}_tcp", "site", position_cost=1.0, orientation_cost=0.5,
                                           lm_damping=1e-2) for s in SIDES}
        self.posture = mink.PostureTask(m, cost=1e-3)
        self.constraints = [mink.DofFreezingTask(m, dof_indices=[i for i in range(m.nv) if i not in arm_dofs])]

        self.hand_geoms = {s: subtree_geoms(m, f"{s}_elbow_link") for s in SIDES}
        self.table_geom = m.geom("table_top").id
        body = body_geoms(m, BODY_BODIES)
        torso = body_geoms(m, ["torso_link"])
        pairs = [(self.hand_geoms["left"], self.hand_geoms["right"])]
        finger_pairs = []
        for s in SIDES:
            upper_arm = body_geoms(m, [f"{s}_shoulder_roll_link", f"{s}_shoulder_yaw_link"])
            palm = [g for g in self.hand_geoms[s] if g not in self.finger_geoms[s]]
            pairs += [(self.hand_geoms[s], body), (palm, [self.table_geom]), (upper_arm, torso)]
            finger_pairs.append((self.finger_geoms[s], [self.table_geom]))
        collision = mink.CollisionAvoidanceLimit(m, geom_pairs=pairs, minimum_distance_from_collisions=MIN_DIST,
                                                 collision_detection_distance=DETECT_DIST)
        finger_table = mink.CollisionAvoidanceLimit(m, geom_pairs=finger_pairs,
                                                    minimum_distance_from_collisions=FINGER_TABLE_DIST,
                                                    collision_detection_distance=DETECT_DIST)
        self.clearance_pairs = ([(a, b, CLEARANCE_FLOOR) for a, b in collision.geom_id_pairs]
                                + [(a, b, FINGER_TABLE_FLOOR) for a, b in finger_table.geom_id_pairs])
        self.limits = [mink.ConfigurationLimit(m),
                       mink.VelocityLimit(m, {j: max_joint_vel for s in SIDES for j in self.arm_joints[s]}),
                       collision, finger_table]
        self.blocked = False
        self.ik_failures = 0
        self.solve_times = []
        self.reset()

    # -- state ---------------------------------------------------------------
    def reset(self):
        """Robot and objects back to the home keyframe; targets on the TCPs."""
        key = self.model.key("home").id
        mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        mujoco.mj_forward(self.model, self.data)
        self.cfg.update_from_keyframe("home")
        self.posture.set_target_from_configuration(self.cfg)
        self.grip_q = {s: float(self.data.qpos[self.finger_qadr[s][0]]) for s in SIDES}
        self.grip_goal = dict(self.grip_q)
        self.p_t, self.R_t = {}, {}
        for s in SIDES:
            self.anchor(s)
            self.data.ctrl[self.arm_act[s]] = self.cfg.q[self.arm_qadr[s]]
            self.data.ctrl[self.grip_act[s]] = self.grip_q[s]

    def ref_tcp(self, side):
        return self.cfg.get_transform_frame_to_world(f"{side}_tcp", "site").as_matrix()

    def tcp(self, side):
        """Physical TCP pose (world)."""
        site = self.data.site(f"{side}_tcp")
        return pose(site.xpos, site.xmat)

    def pelvis(self):
        b = self.data.body("pelvis")
        return pose(b.xpos, b.xmat)

    def body_pose(self, name):
        b = self.data.body(name)
        return pose(b.xpos, b.xmat)

    def anchor(self, side=None):
        for s in [side] if side else SIDES:
            T = self.ref_tcp(s)
            self.p_t[s], self.R_t[s] = T[:3, 3].copy(), T[:3, :3].copy()

    def switch_arm(self):
        self.active = "left" if self.active == "right" else "right"

    def set_gripper(self, q, side=None):
        """Set where the gripper should go; update_grippers() walks it there at grip_speed."""
        side = side or self.active
        self.grip_goal[side] = float(np.clip(q, self.grip_closed, self.grip_open))

    def gripper_moving(self, side):
        return self.grip_q[side] != self.grip_goal[side]

    def grip_arrow(self, side):
        """Status-line marker: > closing, < opening."""
        if not self.gripper_moving(side):
            return " "
        return ">" if self.grip_goal[side] < self.grip_q[side] else "<"

    def update_grippers(self, dt):
        """Ramp each gripper target toward its goal. A step target snaps the fingers shut
        (~1 m/s) and the impact shoves the arm and the part being grasped."""
        changed = False
        for s in SIDES:
            if self.gripper_moving(s):
                step = self.grip_rate * dt
                self.grip_q[s] = float(np.clip(self.grip_goal[s], self.grip_q[s] - step, self.grip_q[s] + step))
                self.data.ctrl[self.grip_act[s]] = self.grip_q[s]
                changed = True
        if changed:
            qpos = self.cfg.q.copy()
            for s in SIDES:
                qpos[self.finger_qadr[s]] = self.grip_q[s]
            self.cfg.update(qpos)

    def change_speed(self, factor):
        self.speed_scale = float(np.clip(self.speed_scale * factor, 0.125, 4.0))

    # -- control -------------------------------------------------------------
    def apply(self, dt, held, taps):
        """Move the active target by the keys, solve IK for both arms, update the servo targets."""
        self.update_grippers(dt)
        side = self.active
        v, w = self.lin_speed * self.speed_scale, self.ang_speed * self.speed_scale
        steps = [(k, self.step_lin * self.speed_scale, self.step_ang * self.speed_scale) for k in taps]
        steps += [(k, v * dt, w * dt) for k in held]
        for key, amount_lin, amount_ang in steps:
            axis, sign = MOTION_KEYS[key]
            if axis < 3:
                self.p_t[side][axis] += sign * amount_lin
            elif axis == 3:
                self.R_t[side] = rot_z(sign * amount_ang) @ self.R_t[side]
            elif axis == 4:
                self.R_t[side] = tilted(self.R_t[side], sign * amount_ang)
            else:
                self.R_t[side] = self.R_t[side] @ rot_x(sign * amount_ang)
        self.R_t[side] = orthonormal(self.R_t[side])

        for s in SIDES:
            T_now = self.ref_tcp(s)
            offset = self.p_t[s] - T_now[:3, 3]
            n = np.linalg.norm(offset)
            if n > self.leash_lin:
                self.p_t[s] = T_now[:3, 3] + offset * (self.leash_lin / n)
            err = rotvec(self.R_t[s] @ T_now[:3, :3].T)
            angle = np.linalg.norm(err)
            if angle > self.leash_ang:
                self.R_t[s] = axis_angle(err / angle, self.leash_ang) @ T_now[:3, :3]
            self.tcp_task[s].set_target(
                mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(self.R_t[s]), self.p_t[s]))

        t0 = time.perf_counter()
        try:
            vel = mink.solve_ik(self.cfg, [self.tcp_task["left"], self.tcp_task["right"], self.posture], dt,
                                "daqp", damping=1e-3, limits=self.limits, constraints=self.constraints)
        except mink.NoSolutionFound:
            vel = np.zeros(self.model.nv)
            self.ik_failures += 1
        # The collision limit only stops the closest point of each pair from
        # approaching, so a rotating link can still creep in as its next hull
        # vertex comes round. Reject any step that ends inside a floor and closer.
        q_prev, before = self.cfg.q.copy(), self.clearance_margin()
        self.cfg.integrate_inplace(vel, dt)
        after = self.clearance_margin()
        self.blocked = after < 0.0 and after < before
        if self.blocked:
            self.cfg.update(q_prev)
        self.solve_times.append(time.perf_counter() - t0)
        for s in SIDES:
            self.data.ctrl[self.arm_act[s]] = self.cfg.q[self.arm_qadr[s]]

    def step_until(self, t):
        while self.data.time < t:
            mujoco.mj_step(self.model, self.data)

    # -- measurements --------------------------------------------------------
    def clearance_margin(self):
        """Smallest (distance - floor) over the IK's collision pairs, on the reference configuration."""
        fromto = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.model, self.cfg.data, a, b, DETECT_DIST, fromto) - floor
                   for a, b, floor in self.clearance_pairs)

    def tracking_error(self, side):
        """Physical TCP vs its target."""
        T = self.tcp(side)
        return (float(np.linalg.norm(self.p_t[side] - T[:3, 3])),
                float(np.degrees(np.linalg.norm(rotvec(self.R_t[side] @ T[:3, :3].T)))))

    def jaw_gap(self, side):
        fromto = np.zeros(6)
        g1, g2 = self.finger_geoms[side]
        return mujoco.mj_geomDistance(self.model, self.data, g1, g2, 0.2, fromto)

    def hand_table_distance(self, side):
        fromto = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.model, self.data, g, self.table_geom, 1.0, fromto)
                   for g in self.hand_geoms[side])

    def limiting_joint(self, side):
        q = self.data.qpos[self.arm_qadr[side]]
        r = self.arm_range[side]
        margins = np.minimum(q - r[:, 0], r[:, 1] - q)
        i = int(np.argmin(margins))
        return self.arm_joints[side][i], float(margins[i])

    def record(self, path):
        T_w_p = self.pelvis()
        inv = np.linalg.inv
        rec = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), mode="sim", scene=str(SCENE),
                   active_arm=self.active,
                   frames="pelvis = robot base (x forward, y left, z up); cameras in OpenCV optical convention")
        for s in SIDES:
            T_w_tcp = self.tcp(s)
            T_w_cam = self.body_pose(f"{s}_wrist_cam_optical")
            tilt, heading, roll = gripper_angles((inv(T_w_p) @ T_w_tcp)[:3, :3])
            pos_err, rot_err = self.tracking_error(s)
            rec[s] = dict(
                T_pelvis_tcp=(inv(T_w_p) @ T_w_tcp).tolist(),
                gripper_tilt_deg=tilt, gripper_heading_deg=heading, jaw_roll_deg=roll,
                arm_q={j: float(self.data.qpos[a]) for j, a in zip(self.arm_joints[s], self.arm_qadr[s])},
                gripper_q_urdf=float(self.data.qpos[self.finger_qadr[s][0]]),
                gripper_gap_mm=self.jaw_gap(s) * 1000,
                tracking_error=dict(pos_mm=pos_err * 1000, rot_deg=rot_err),
                hand_to_table_mm=self.hand_table_distance(s) * 1000,
                **{f"T_tcp_{o}": (inv(T_w_tcp) @ self.body_pose(o)).tolist() for o in OBJECTS},
                **{f"T_cam_{o}": (inv(T_w_cam) @ self.body_pose(o)).tolist() for o in OBJECTS})
        for o in OBJECTS:
            rec[f"T_pelvis_{o}"] = (inv(T_w_p) @ self.body_pose(o)).tolist()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def status(self, n_recorded):
        s = self.active
        T = np.linalg.inv(self.pelvis()) @ self.tcp(s)
        tilt, heading, roll = gripper_angles(T[:3, :3])
        pos_err, rot_err = self.tracking_error(s)
        joint, margin = self.limiting_joint(s)
        short = joint.replace(f"{s}_", "").replace("_joint", "")
        limit = f"| NEAR LIMIT {short} {margin:.2f} rad  " if margin < LIMIT_WARN else f"| margin {margin:.2f} rad  "
        return (f"[{s.upper():5s}] TCP x{T[0, 3]:+.3f} y{T[1, 3]:+.3f} z{T[2, 3]:+.3f} m  "
                f"tilt{tilt:+4.0f}° head{heading:+5.0f}° roll{roll:+4.0f}°  "
                f"| err {pos_err * 1000:4.1f} mm {rot_err:4.1f}°  "
                f"| table {self.hand_table_distance(s) * 1000:4.0f} mm  " + limit
                + ("| BLOCKED  " if self.blocked else "")
                + f"| speed x{self.speed_scale:g}  "
                f"| grip L {self.jaw_gap('left') * 1000:3.0f}{self.grip_arrow('left')} "
                f"R {self.jaw_gap('right') * 1000:3.0f}{self.grip_arrow('right')} mm  "
                f"| recorded {n_recorded}   ")


class TerminalKeys:
    """Key taps, holds and commands from the terminal via sshkeyboard."""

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

    def poll(self):
        now = time.perf_counter()
        with self.lock:
            taps, commands = self.taps, self.commands
            self.taps, self.commands = [], []
            held = [k for k, t in self.pressed.items() if now - t >= self.hold_delay]
        return taps, held, commands


def draw_targets(viewer, core):
    """Target of each arm: a ball plus an arrow along the approach axis (active arm in red)."""
    scn = viewer.user_scn
    scn.ngeom = 0
    for s in SIDES:
        rgba = np.array([1.0, 0.2, 0.2, 0.7] if s == core.active else [0.7, 0.7, 0.7, 0.5], np.float32)
        p = core.p_t[s]
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.007, 0, 0]),
                            p, np.eye(3).ravel(), rgba)
        scn.ngeom += 1
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                            np.zeros(9), rgba)
        mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.003, p, p + 0.05 * core.R_t[s][:, 0])
        scn.ngeom += 1


def handle_key(core, c, record):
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
    elif c == "t":
        core.switch_arm()
        print(f"\n[active arm: {core.active}]")
    elif c == "n":
        core.reset()
        print("\n[reset to home]")
    elif c == "r":
        record()
    elif c == "p":
        T = np.linalg.inv(core.pelvis()) @ core.tcp(core.active)
        print(f"\n{core.active} T_pelvis_tcp\n" + np.array2string(T, precision=4, suppress_small=True))


def run_sim(core, args):
    if not sys.stdin.isatty():
        sys.exit("keyboard teleop needs an interactive terminal; use --selftest for a headless check")
    import cv2
    import mujoco.viewer
    from sshkeyboard import stop_listening

    path = TEACH_DIR / f"wristcam_sim_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    keys = TerminalKeys(core.hold_delay, args.release_delay)
    m = core.model
    renderer = None
    if not args.no_cam_window:
        w, h = m.cam_resolution[m.camera("right_wrist_cam").id]
        renderer = mujoco.Renderer(m, h, w)
    n_recorded = 0

    def record():
        nonlocal n_recorded
        rec = core.record(path)
        n_recorded += 1
        s = core.active
        lines = "  ".join(f"{o} in {s} cam {np.round(np.array(rec[s][f'T_cam_{o}'])[:3, 3] * 1000, 1)} mm"
                          for o in OBJECTS)
        print(f"\n[recorded #{n_recorded}] {s} TCP {np.round(np.array(rec[s]['T_pelvis_tcp'])[:3, 3], 4)} m | {lines}")

    print(KEY_HELP)
    print(f"active arm: {core.active}; recording to {path}\n")
    keys.start()
    with mujoco.viewer.launch_passive(m, core.data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = (core.tcp("left")[:3, 3] + core.tcp("right")[:3, 3]) / 2
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.3, 150, -25
        wall0, sim0 = time.perf_counter(), core.data.time
        next_status = next_cam = 0.0
        last = time.perf_counter()
        while viewer.is_running() and not keys.finished:
            t0 = time.perf_counter()
            dt = float(np.clip(t0 - last, core.dt, MAX_TICK))
            last = t0
            taps, held, commands = keys.poll()
            with viewer.lock():
                for c in commands:
                    if c == "n":
                        wall0, sim0 = time.perf_counter(), 0.0
                    handle_key(core, c, record)
                core.apply(dt, held, taps)
                core.step_until(sim0 + (time.perf_counter() - wall0))
                draw_targets(viewer, core)
            viewer.sync()

            now = time.perf_counter()
            if renderer is not None and now >= next_cam:
                cv2.imshow("left_wrist_cam | right_wrist_cam", render_cams(renderer, core.data))
                cv2.waitKey(1)
                next_cam = now + 1.0 / args.cam_hz
            if now >= next_status:
                print("\r" + core.status(n_recorded), end="", flush=True)
                next_status = now + 0.2
            time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
    stop_listening()
    if renderer is not None:
        renderer.close()
        cv2.destroyAllWindows()
    print(f"\n{n_recorded} poses recorded -> {path}" if n_recorded else "\nnothing recorded")


def run_selftest(core):
    """Headless: scripted key holds through IK + physics, checked on the physical TCP.
    The objects are parked at the far corners of the table so the check covers the
    teleop alone; the TCP is raised before the rotations so they run clear of the
    table, and the final long 'e' hold must stop at the table."""
    script = [("w", 1.0), ("s", 0.5), ("a", 0.8), ("d", 0.4), ("q", 3.0),
              ("z", 1.0), ("x", 0.5), ("i", 1.0), ("k", 0.5), ("j", 1.0), ("l", 0.5),
              ("s", 0.05), ("k", 0.05), ("e", 6.0)]

    def park_objects():
        m, d = core.model, core.data
        table = d.body("table").xpos
        for obj, y in zip(OBJECTS, (-0.4, 0.4)):
            adr = m.jnt_qposadr[m.body(obj).jntadr[0]]
            d.qpos[adr:adr + 2] = [table[0] + 0.25, y]
        mujoco.mj_forward(m, d)

    def run(seconds, held_key=None):
        taps = [held_key] if held_key else []
        for i in range(max(1, int(round(seconds / core.dt)))):
            held = [held_key] if held_key and i * core.dt >= core.hold_delay else []
            core.apply(core.dt, held, taps)
            core.step_until(core.data.time + core.dt)
            taps = []

    passed = True
    t_start, n_ticks = time.perf_counter(), 0
    for side in ("right", "left"):
        core.reset()
        park_objects()
        core.active = side
        other = "left" if side == "right" else "right"
        T_other0 = core.tcp(other)
        print(f"\n{side} arm (physical TCP, after 0.5 s settle)")
        print(f"{'key':>3} {'hold s':>6} {'expected':>10} {'moved':>10} {'position':>9} {'other rot':>9}  result")
        for key, hold in script:
            T0 = core.tcp(side)
            run(hold, key)
            run(0.5)
            n_ticks += int(round(hold / core.dt)) + int(round(0.5 / core.dt))
            T1 = core.tcp(side)
            axis, sign = MOTION_KEYS[key]
            held_time = max(0.0, hold - core.hold_delay)
            note = "tap = one step" if hold < core.hold_delay else ""
            total_rot = float(np.degrees(np.linalg.norm(rotvec(T1[:3, :3] @ T0[:3, :3].T))))
            if axis < 3:
                expected = core.step_lin + core.lin_speed * held_time
                moved = sign * (T1[axis, 3] - T0[axis, 3])
                off = float(np.linalg.norm(np.delete(T1[:3, 3] - T0[:3, 3], axis)))
                if key == "e" and hold > 2:
                    gap = core.hand_table_distance(side)
                    ok = moved > 0.015 and gap > 0.002
                    note = f"long hold down: stopped {gap * 1000:.1f} mm above the table"
                else:
                    ok = moved > 0.6 * expected and off < 0.003 + 0.2 * abs(moved) and total_rot < 1.0
                print(f"{key:>3} {hold:6.2f} {expected * 1000:8.1f}mm {moved * 1000:8.1f}mm {off * 1000:7.1f}mm "
                      f"{total_rot:8.1f}°  {'PASS' if ok else 'FAIL'} {note}")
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
                other_rot = abs(total_rot - abs(change))
                ok = moved > 0.6 * expected and off < 0.003 and other_rot < 1.0
                print(f"{key:>3} {hold:6.2f} {expected:8.1f}°  {moved:8.1f}°  {off * 1000:7.1f}mm {other_rot:8.1f}°  "
                      f"{'PASS' if ok else 'FAIL'} {kind} {note}")
            passed &= bool(ok)

        drift = np.linalg.norm(core.tcp(other)[:3, 3] - T_other0[:3, 3])
        ok = drift < 0.002
        print(f"{other} arm held still while {side} moved: drift {drift * 1000:.2f} mm  {'PASS' if ok else 'FAIL'}")
        passed &= ok

        gaps = []
        for q in (core.grip_closed, core.grip_open):
            core.set_gripper(q)
            while core.gripper_moving(side):
                run(core.dt)
            run(0.5)
            gaps.append(core.jaw_gap(side) * 1000)
        ok = gaps[0] < 0.5 and gaps[1] > 90.0
        print(f"{side} gripper: closed {gaps[0]:.1f} mm, open {gaps[1]:.1f} mm  {'PASS' if ok else 'FAIL'}")
        passed &= ok

    wall = time.perf_counter() - t_start
    sim = n_ticks * core.dt
    print(f"\nIK solve {np.mean(core.solve_times) * 1000:.2f} ms mean, {np.max(core.solve_times) * 1000:.2f} ms max; "
          f"IK + physics ran {sim / wall:.1f}x real time; IK failures {core.ik_failures}")
    print("\nSELFTEST " + ("PASSED" if passed else "FAILED"))
    return passed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=KEY_HELP)
    ap.add_argument("--arm", choices=SIDES, default="right", help="arm active at start (t switches)")
    ap.add_argument("--xml", default=str(SCENE))
    ap.add_argument("--rate", type=float, default=100.0, help="IK / control rate, Hz")
    ap.add_argument("--speed", type=float, default=0.03, help="held-key linear speed, m/s")
    ap.add_argument("--grip-speed", type=float, default=GRIP_SPEED * 1000,
                    help="jaw closing / opening speed, mm/s (lower = gentler)")
    ap.add_argument("--release-delay", type=float, default=0.55)
    ap.add_argument("--no-cam-window", action="store_true", help="do not show the wrist cameras")
    ap.add_argument("--cam-hz", type=float, default=15.0, help="wrist-camera window refresh rate")
    ap.add_argument("--selftest", action="store_true", help="headless scripted check of both arms")
    args = ap.parse_args()

    core = TwoArmTeleop(xml=args.xml, arm=args.arm, rate_hz=args.rate, lin_speed=args.speed,
                        grip_speed=args.grip_speed / 1000)
    if args.selftest:
        sys.exit(0 if run_selftest(core) else 1)
    run_sim(core, args)


if __name__ == "__main__":
    main()
