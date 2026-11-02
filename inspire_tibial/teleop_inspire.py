#!/usr/bin/env python3
"""
Keyboard teleoperation of the G1 right arm with an Inspire FTP hand, mink IK.

Simulation:
    python inspire_tibial/teleop_inspire.py
    python inspire_tibial/teleop_inspire.py --selftest

Real robot:
    python inspire_tibial/teleop_inspire.py --real --dry-run
    python inspire_tibial/teleop_inspire.py --real
    python inspire_tibial/teleop_inspire.py --real --hold

The hand needs its own driver running on THIS laptop first, which talks Modbus
to the hands and bridges them onto DDS:

    python ~/Projects/xr_teleoperate/inspire_hand_ws/inspire_hand_sdk/example/Headless_driver_double.py

Keys match teleop/keyboard_teleop.py so the muscle memory carries over, with one
difference: v / b no longer open and close two jaws. They move the hand between
the PRE-GRASP and GRASP shapes that find_tcp.py solved for the tibial plate, and
everything between is interpolated.
"""

import argparse
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path

import mink
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "teleop"))

from hand_kinematics import Hand, WRIST                 # noqa: E402
from find_tcp import solve, PLATE                       # noqa: E402

XML = ROOT / "sim" / "g1_inspire_teleop.xml"
TEACH_DIR = ROOT / "data" / "teach_inspire"
URDF = ("/home/dishant/Documents/unitree_ros/robots/g1_description/"
        "g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf")

KEY_HELP = """Keys -- the TERMINAL needs keyboard focus:
    w / s    TCP forward / back           robot +x / -x   (pelvis frame)
    a / d    TCP left / right             robot +y / -y
    q / e    TCP up / down                robot +z / -z
    z / x    turn hand about vertical     counter-clockwise / clockwise seen from above
    u / o    turn hand about vertical     (same as z / x)
    i / k    tilt hand tip up / down      about the horizontal axis across the pinch
    j / l    roll hand about its axis     counter-clockwise / clockwise along the approach
             tap = one fine step; hold = continuous; rotations pivot about the TCP
    [ / ]    halve / double speed
    v / b    open toward PRE-GRASP / close toward GRASP   (the solved pinch shapes)
    h        re-anchor target on TCP      r   record pose      p   print pose
    esc      quit
"""

MOTION_KEYS = {"w": (0, +1), "s": (0, -1), "a": (1, +1), "d": (1, -1),
               "q": (2, +1), "e": (2, -1), "z": (3, +1), "x": (3, -1),
               "u": (3, +1), "o": (3, -1), "i": (4, -1), "k": (4, +1),
               "j": (5, -1), "l": (5, +1)}
MAX_TILT = np.deg2rad(89.5)
LIMIT_WARN = 0.2
TRACK_WARN, TRACK_ABORT, TRACK_ABORT_S = 0.25, 0.5, 0.5
ARM_JOINTS = [f"right_{j}_joint" for j in
              ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
               "wrist_roll", "wrist_pitch", "wrist_yaw")]
OTHER_FINGERS = 1.2          # middle/ring/little curled clear of the pinch

# Inspire FTP control vector, from the SDK's own naming: fingerone is the little
# finger and fingerfive the thumb, so angle_set is
#     [little, ring, middle, index, thumb_bend, thumb_rotation]
# with 1000 fully open and 0 fully closed.
IDX_LITTLE, IDX_RING, IDX_MIDDLE, IDX_INDEX, IDX_THUMB_BEND, IDX_THUMB_ROT = range(6)
CTRL_TOPIC = "rt/inspire_hand/ctrl/r"
STATE_TOPIC = "rt/inspire_hand/state/r"


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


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
    across = np.cross([0., 0., 1.], approach)
    n = np.linalg.norm(across)
    across = across / n if n > 1e-6 else np.array([0., 1., 0.])
    return axis_angle(across, delta) @ R


def hand_angles(R):
    approach, across = R[:, 0], R[:, 1]
    return (float(np.degrees(np.arcsin(np.clip(-approach[2], -1., 1.)))),
            float(np.degrees(np.arctan2(approach[1], approach[0]))),
            float(np.degrees(np.arcsin(np.clip(across[2], -1., 1.)))))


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


class HandShape:
    """
    The hand's one commanded number: 0 = pre-grasp, 1 = grasp.

    Both ends come from find_tcp.py rather than being typed in here, so the
    shape the teleop holds is the shape the TCP was solved at. Everything in
    between is a straight interpolation of the three drivers, and the coupled
    joints are resolved from them -- MuJoCo will not do it, because it does not
    import URDF mimic and its equality constraints do not move qpos when you set
    it directly.
    """

    def __init__(self, span_mm, clearance_mm, squeeze_mm, curl_ratio):
        self.hand = Hand(URDF)
        span = span_mm / 1000.0
        ends = {}
        for name, target in (("pre", span + clearance_mm / 1000.0),
                             ("grasp", span - squeeze_mm / 1000.0)):
            tr, best = solve(self.hand, target, curl_ratio=curl_ratio)
            if best is None:
                raise SystemExit(f"no opposed {name} pose at {target*1000:.0f} mm")
            tc, ic, opp, opening = best
            ends[name] = dict(thumb_rot=tr, thumb_curl=tc, index_curl=ic,
                              opening=opening, opposition=opp)
        self.ends = ends
        self.t = 0.0

    def drivers(self, t=None):
        t = self.t if t is None else t
        a, b = self.ends["pre"], self.ends["grasp"]
        return {"right_thumb_1_joint": a["thumb_rot"] + t * (b["thumb_rot"] - a["thumb_rot"]),
                "right_thumb_2_joint": a["thumb_curl"] + t * (b["thumb_curl"] - a["thumb_curl"]),
                "right_index_1_joint": a["index_curl"] + t * (b["index_curl"] - a["index_curl"]),
                "right_middle_1_joint": OTHER_FINGERS,
                "right_ring_1_joint": OTHER_FINGERS,
                "right_little_1_joint": OTHER_FINGERS}

    def joints(self, t=None):
        return self.hand.resolve(self.drivers(t))

    def opening_mm(self, t=None):
        d = self.drivers(t)
        return self.hand.opening(d["right_thumb_1_joint"], d["right_thumb_2_joint"],
                                 d["right_index_1_joint"]) * 1000.0

    def tcp_in_wrist(self, t=None):
        d = self.drivers(t)
        return self.hand.tcp(d["right_thumb_1_joint"], d["right_thumb_2_joint"],
                             d["right_index_1_joint"], stop=WRIST)

    def to_inspire(self, t=None):
        """
        Drivers -> the 6 integers the FTP hand takes, 1000 open / 0 closed.

        UNVERIFIED ON HARDWARE. The index order comes from the SDK's own finger
        naming (fingerone = little ... fingerfive = thumb) and the open/closed
        sense from the test script's comment, not from a datasheet. Run
        --calibrate-hand before trusting it: that walks one DOF at a time so the
        mapping can be watched rather than assumed.
        """
        d = self.drivers(t)
        v = [1000] * 6
        lim = self.hand.joints

        def frac(joint, q):
            hi = lim[joint]["upper"]
            return int(round(1000 * (1.0 - np.clip(q / hi, 0.0, 1.0)))) if hi > 1e-9 else 1000

        v[IDX_LITTLE] = frac("right_little_1_joint", d["right_little_1_joint"])
        v[IDX_RING] = frac("right_ring_1_joint", d["right_ring_1_joint"])
        v[IDX_MIDDLE] = frac("right_middle_1_joint", d["right_middle_1_joint"])
        v[IDX_INDEX] = frac("right_index_1_joint", d["right_index_1_joint"])
        v[IDX_THUMB_BEND] = frac("right_thumb_2_joint", d["right_thumb_2_joint"])
        v[IDX_THUMB_ROT] = frac("right_thumb_1_joint", d["right_thumb_1_joint"])
        return v


class InspireHand:
    """Right FTP hand over the DDS bridge that Headless_driver_double.py serves."""

    def __init__(self):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from inspire_sdkpy import inspire_dds, inspire_hand_defaut
        self._defaults = inspire_hand_defaut
        self.pub = ChannelPublisher(CTRL_TOPIC, inspire_dds.inspire_hand_ctrl)
        self.pub.Init()
        self.sub = ChannelSubscriber(STATE_TOPIC, inspire_dds.inspire_hand_state)
        self.sub.Init()

    def command(self, values):
        cmd = self._defaults.get_inspire_hand_ctrl()
        cmd.angle_set = [int(v) for v in values]
        cmd.mode = 0b0001
        self.pub.Write(cmd)

    def read(self):
        m = self.sub.Read()
        return None if m is None else list(m.angle_act)


class TeleopCore:
    def __init__(self, xml=XML, rate_hz=200.0, lin_speed=0.03, ang_speed_deg=20.0,
                 step_lin=0.005, step_ang_deg=2.0, hold_delay=0.30, leash_lin=0.04,
                 leash_ang_deg=15.0, max_joint_vel=1.5, virtual_scene=True,
                 shape=None, position_cost=20.0):
        m = self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.shape = shape
        self.tcp_site = "right_tcp"
        self.virtual_scene = virtual_scene
        self.cfg = mink.Configuration(m)
        self.cfg.update_from_keyframe("home")
        self.data = self.cfg.data
        self.data_measured = mujoco.MjData(m)
        self.dt = 1.0 / rate_hz
        self.lin_speed, self.ang_speed = lin_speed, np.deg2rad(ang_speed_deg)
        self.step_lin, self.step_ang = step_lin, np.deg2rad(step_ang_deg)
        self.hold_delay = hold_delay
        self.leash_lin, self.leash_ang = leash_lin, np.deg2rad(leash_ang_deg)
        self.speed_scale = 1.0
        self.site_id = m.site("right_tcp").id
        self.pelvis_body = ("pelvis" if mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "pelvis") >= 0 else None)

        self.arm_joints = ARM_JOINTS
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self.arm_range = np.array([m.jnt_range[m.joint(j).id] for j in ARM_JOINTS])
        self.hand_qadr = {j: m.jnt_qposadr[m.joint(j).id] for j in
                          [n for n in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
                                       for i in range(m.njnt))
                           if n and n.startswith("right_") and any(
                               f in n for f in ("thumb", "index", "middle", "ring", "little"))]}
        arm_dofs = {int(m.jnt_dofadr[m.joint(j).id]) for j in ARM_JOINTS}

        # position_cost is 20x the Dex1's, and the lever arm is why. This TCP sits
        # 225 mm out from the wrist; the Dex1's sits almost on it. In a weighted
        # least-squares the two tasks trade against each other, and at that radius
        # a few tenths of a degree of orientation is worth centimetres of position,
        # so the solver cheerfully pays them. At cost 1.0 a roll key settled 12 mm
        # off the commanded point and STAYED there -- flat for 3 s, so not lag --
        # while the orientation target was met to 0.8 deg. At 20.0 the same roll
        # holds 0.12 mm. The roll pose itself was always reachable (0.01 mm when
        # solved to convergence), so this is purely how the error got shared out.
        self.tcp_task = mink.FrameTask(self.tcp_site, "site", position_cost=position_cost,
                                       orientation_cost=0.5, lm_damping=1e-2)
        self.posture = mink.PostureTask(m, cost=1e-3)
        self.posture.set_target_from_configuration(self.cfg)
        self.constraints = [mink.DofFreezingTask(
            m, dof_indices=[i for i in range(m.nv) if i not in arm_dofs])]

        self.hand_geoms = subtree_geoms(m, "right_elbow_link")
        torso = [b for b in ("pelvis", "waist_yaw_link", "waist_roll_link",
                             "torso_link") if mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, b) >= 0]
        ids = {m.body(n).id for n in torso}
        self.robot_geoms = collidable(m, [g for g in range(m.ngeom)
                                          if m.geom_bodyid[g] in ids])
        pairs = [(self.hand_geoms, self.robot_geoms)] if self.robot_geoms else []
        self.table_geom = m.geom("table").id
        if virtual_scene:
            pairs.append((self.hand_geoms, [self.table_geom]))
        self.limits = [mink.ConfigurationLimit(m),
                       mink.VelocityLimit(m, {j: max_joint_vel for j in ARM_JOINTS})]
        if pairs:
            self.limits.append(mink.CollisionAvoidanceLimit(
                m, geom_pairs=pairs, minimum_distance_from_collisions=0.005,
                collision_detection_distance=0.05))
        self.target_mocap = m.body("tcp_target").mocapid[0]
        self.ik_failures = 0
        self.set_hand(0.0)
        self.anchor()

    # -- hand ---------------------------------------------------------------
    def set_hand(self, t):
        """
        Move the hand and KEEP THE TCP SITE HONEST.

        The site lives on the wrist, so the arm alone decides where it is -- but
        the pinch point it stands for moves as the fingers close. Updating
        site_pos here means the thing the IK drives is always the real pinch,
        not the pinch the hand had when the scene was written.
        """
        self.shape.t = float(np.clip(t, 0.0, 1.0))
        q = self.cfg.q.copy()
        for j, v in self.shape.joints().items():
            if j in self.hand_qadr:
                q[self.hand_qadr[j]] = v
        self.cfg.update(q)
        p, R = self.shape.tcp_in_wrist()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(R, float).flatten())
        self.model.site_pos[self.site_id] = p
        self.model.site_quat[self.site_id] = quat
        mujoco.mj_kinematics(self.model, self.data)

    def tcp_pose(self):
        return self.cfg.get_transform_frame_to_world(self.tcp_site, "site").as_matrix()

    def pelvis_pose(self):
        """
        The pelvis frame.

        MuJoCo's URDF importer folds the root link into worldbody when the base
        is fixed, so there is no body called 'pelvis' in this model -- the
        pelvis frame IS the world frame. The Dex1 scene was hand-written with an
        explicit pelvis body, which is why the same call works there and not
        here. Resolved once in __init__ rather than guessed at per call.
        """
        if self.pelvis_body is None:
            return np.eye(4)
        b = self.data.body(self.pelvis_body)
        return pose(b.xpos, b.xmat)

    def arm_q(self):
        return self.cfg.q[self.arm_qadr].copy()

    def anchor(self):
        T = self.tcp_pose()
        self.p_t, self.R_t = T[:3, 3].copy(), T[:3, :3].copy()

    def reset_posture(self):
        self.posture.set_target_from_configuration(self.cfg)

    def set_arm(self, q7):
        q = self.cfg.q.copy()
        q[self.arm_qadr] = q7
        self.cfg.update(q)

    def limiting_joint(self):
        q = self.cfg.q[self.arm_qadr]
        margins = np.minimum(q - self.arm_range[:, 0], self.arm_range[:, 1] - q)
        i = int(np.argmin(margins))
        return ARM_JOINTS[i], float(margins[i])

    def tracking_error(self):
        T = self.tcp_pose()
        return (float(np.linalg.norm(self.p_t - T[:3, 3])),
                float(np.degrees(np.linalg.norm(rotvec(self.R_t @ T[:3, :3].T)))))

    def min_table_distance(self):
        if not self.virtual_scene:
            return None
        ft = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.model, self.data, g, self.table_geom,
                                          1.0, ft) for g in self.hand_geoms)

    def change_speed(self, f):
        self.speed_scale = float(np.clip(self.speed_scale * f, 0.125, 4.0))

    def apply(self, dt, held, taps):
        v, w = self.lin_speed * self.speed_scale, self.ang_speed * self.speed_scale
        steps = [(k, self.step_lin * self.speed_scale, self.step_ang * self.speed_scale)
                 for k in taps]
        steps += [(k, v * dt, w * dt) for k in held]
        for key, al, aa in steps:
            axis, sign = MOTION_KEYS[key]
            if axis < 3:
                self.p_t[axis] += sign * al
            elif axis == 3:
                self.R_t = rot_z(sign * aa) @ self.R_t
            elif axis == 4:
                self.R_t = tilted(self.R_t, sign * aa)
            else:
                self.R_t = self.R_t @ rot_x(sign * aa)
        self.R_t = orthonormal(self.R_t)

        T_now = self.tcp_pose()
        off = self.p_t - T_now[:3, 3]
        n = np.linalg.norm(off)
        if n > self.leash_lin:
            self.p_t = T_now[:3, 3] + off * (self.leash_lin / n)
        err = rotvec(self.R_t @ T_now[:3, :3].T)
        a = np.linalg.norm(err)
        if a > self.leash_ang:
            self.R_t = axis_angle(err / a, self.leash_ang) @ T_now[:3, :3]

        self.data.mocap_pos[self.target_mocap] = self.p_t
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.R_t.flatten())
        self.data.mocap_quat[self.target_mocap] = quat
        self.tcp_task.set_target(mink.SE3.from_rotation_and_translation(
            mink.SO3.from_matrix(self.R_t), self.p_t))
        try:
            vel = mink.solve_ik(self.cfg, [self.tcp_task, self.posture], dt, "daqp",
                                damping=1e-3, limits=self.limits,
                                constraints=self.constraints)
        except mink.NoSolutionFound:
            vel = np.zeros(self.model.nv)
            self.ik_failures += 1
        self.cfg.integrate_inplace(vel, dt)

    def record(self, path, extra=None):
        T_p_tcp = np.linalg.inv(self.pelvis_pose()) @ self.tcp_pose()
        tilt, heading, roll = hand_angles(T_p_tcp[:3, :3])
        pos_err, rot_err = self.tracking_error()
        joint, margin = self.limiting_joint()
        rec = dict(time=datetime.datetime.now().isoformat(timespec="seconds"),
                   arm="right", hand="inspire_ftp",
                   T_pelvis_tcp=T_p_tcp.tolist(),
                   tcp_xyz_in_pelvis_m=T_p_tcp[:3, 3].tolist(),
                   hand_tilt_deg=tilt, hand_heading_deg=heading, hand_roll_deg=roll,
                   arm_q={j: float(self.cfg.q[a])
                          for j, a in zip(ARM_JOINTS, self.arm_qadr)},
                   hand_t=self.shape.t, opening_mm=self.shape.opening_mm(),
                   inspire_angle_set=self.shape.to_inspire(),
                   limiting_joint=joint, arm_limit_margin_rad=margin,
                   tracking_error=dict(pos_mm=pos_err * 1000, rot_deg=rot_err))
        if self.virtual_scene:
            T_w_plate = pose(self.data.body("plate").xpos, self.data.body("plate").xmat)
            rec.update(T_tcp_plate=(np.linalg.inv(self.tcp_pose()) @ T_w_plate).tolist(),
                       hand_to_table_mm=self.min_table_distance() * 1000)
        rec.update(extra or {})
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def status(self, n_recorded, extra=""):
        T = np.linalg.inv(self.pelvis_pose()) @ self.tcp_pose()
        tilt, heading, roll = hand_angles(T[:3, :3])
        pos_err, rot_err = self.tracking_error()
        table = self.min_table_distance()
        joint, margin = self.limiting_joint()
        short = joint.replace("right_", "").replace("_joint", "")
        lim = (f"| NEAR LIMIT {short} {margin:.2f} rad  " if margin < LIMIT_WARN
               else f"| margin {margin:.2f} rad  ")
        return (f"TCP x{T[0,3]:+.3f} y{T[1,3]:+.3f} z{T[2,3]:+.3f} m  "
                f"tilt{tilt:+4.0f} head{heading:+5.0f} roll{roll:+4.0f}  "
                f"| err {pos_err*1000:4.1f} mm {rot_err:4.1f}deg  "
                + (f"| table {table*1000:4.0f} mm  " if table is not None else "")
                + lim + f"| speed x{self.speed_scale:g}  "
                f"| hand {self.shape.t:4.2f} ({self.shape.opening_mm():4.1f} mm)  "
                f"| rec {n_recorded}{extra}")


class TerminalKeys:
    def __init__(self, hold_delay, release_delay):
        self.hold_delay, self.release_delay = hold_delay, release_delay
        self.lock = threading.Lock()
        self.taps, self.commands, self.pressed = [], [], {}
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
            listen_keyboard(on_press=self._on_press, on_release=self._on_release,
                            until="esc", sequential=True,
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


def open_viewer(core):
    import mujoco.viewer
    v = mujoco.viewer.launch_passive(core.model, core.data, show_left_ui=False,
                                     show_right_ui=False)
    v.cam.lookat[:] = core.tcp_pose()[:3, 3]
    v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.9, 140, -22
    return v


def handle_key(core, c, record, hand_step):
    if c == "[":
        core.change_speed(0.5)
    elif c == "]":
        core.change_speed(2.0)
    elif c == "v":
        hand_step(-0.15)
    elif c == "b":
        hand_step(+0.15)
    elif c == "h":
        core.anchor()
    elif c == "r":
        record()
    elif c == "p":
        print("\n" + np.array2string(
            np.linalg.inv(core.pelvis_pose()) @ core.tcp_pose(), precision=4,
            suppress_small=True))
    else:
        return False
    return True


def run_sim(core, args):
    if not sys.stdin.isatty():
        sys.exit("keyboard teleop needs an interactive terminal; use --selftest")
    from sshkeyboard import stop_listening
    path = TEACH_DIR / f"sim_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    keys = TerminalKeys(core.hold_delay, args.release_delay)
    n = 0

    def record():
        nonlocal n
        rec = core.record(path, dict(mode="sim"))
        n += 1
        print(f"\n[recorded #{n}] TCP {np.round(rec['tcp_xyz_in_pelvis_m'],4)} m | "
              f"opening {rec['opening_mm']:.1f} mm | angle_set {rec['inspire_angle_set']}")

    print(KEY_HELP)
    print(f"simulation; recording to {path}")
    print(f"pre-grasp {core.shape.ends['pre']['opening']*1000:.1f} mm, "
          f"grasp {core.shape.ends['grasp']['opening']*1000:.1f} mm\n")
    keys.start()
    with open_viewer(core) as viewer:
        nxt = 0.0
        while viewer.is_running() and not keys.finished:
            t0 = time.perf_counter()
            taps, held, commands = keys.poll()
            for c in commands:
                handle_key(core, c, record, lambda d: core.set_hand(core.shape.t + d))
            core.apply(core.dt, held, taps)
            viewer.sync()
            now = time.perf_counter()
            if now >= nxt:
                print("\r" + core.status(n), end="", flush=True)
                nxt = now + 0.2
            time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
    stop_listening()
    print(f"\n{n} poses recorded -> {path}" if n else "\nnothing recorded")


def run_real(core, args):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    import g1_real as real
    from keyboard_teleop import UnifiedBody, release_mode

    ChannelFactoryInitialize(0, args.network)
    service, fsm = real.query_robot_mode()
    print(f"motion service: {service or '(none: debug mode)'} | FSM {fsm}")
    motion_mode = bool(service) and not args.debug
    if not motion_mode and not args.dry_run:
        release_mode()
    body = UnifiedBody(mode="motion" if motion_mode else "debug")
    hand = None if args.dry_run else InspireHand()
    time.sleep(0.3)

    q_cur, mode_machine = body.read()
    if q_cur is None:
        sys.exit("[net] no rt/lowstate -- robot on? NIC right?")
    body.cmd.mode_machine = mode_machine
    q_hold = q_cur.copy()
    core.set_arm(q_cur[real.ARM_MOTORS["right"]])
    core.reset_posture()
    core.anchor()
    if hand is not None:
        st = hand.read()
        print(f"hand state angle_act: {st}" if st else
              "hand state: NOT received -- is Headless_driver_double.py running?")

    if args.check_real:
        return
    if not args.dry_run:
        print("\nAbout to drive the right arm. Hands clear, remote in hand (L2+B = damping).")
        if input("Type 'yes' to enable: ").strip().lower() != "yes":
            sys.exit("not enabled")
    if not sys.stdin.isatty():
        sys.exit("keyboard teleop needs an interactive terminal")
    from sshkeyboard import stop_listening

    mode = "dry-run" if args.dry_run else "real"
    path = TEACH_DIR / f"{mode}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    keys = TerminalKeys(core.hold_delay, args.release_delay)
    n, over_since, listening = 0, None, False

    def hand_step(d):
        core.set_hand(core.shape.t + d)
        if hand is not None:
            hand.command(core.shape.to_inspire())

    def record():
        nonlocal n
        q_now, _ = body.read()
        rec = core.record(path, dict(mode=mode, measured_body_q=q_now.tolist(),
                                     hand_angle_act=None if hand is None else hand.read()))
        n += 1
        print(f"\n[recorded #{n}] TCP {np.round(rec['tcp_xyz_in_pelvis_m'],4)} m | "
              f"opening {rec['opening_mm']:.1f} mm")

    print("\n" + KEY_HELP)
    print(f"{mode}; recording to {path}\n")
    try:
        keys.start()
        listening = True
        if hand is not None:
            hand.command(core.shape.to_inspire())
        with open_viewer(core) as viewer:
            nxt = 0.0
            while viewer.is_running() and not keys.finished:
                t0 = time.perf_counter()
                q_cur, _ = body.read()
                taps, held, commands = keys.poll()
                for c in commands:
                    handle_key(core, c, record, hand_step)
                core.apply(core.dt, held, taps)
                track = float(np.abs(q_cur[real.ARM_MOTORS["right"]] - core.arm_q()).max())
                if not args.dry_run:
                    q_hold[22:29] = core.arm_q()
                    body.send(q_hold)
                    if track > TRACK_ABORT:
                        over_since = over_since or time.perf_counter()
                        if time.perf_counter() - over_since > TRACK_ABORT_S:
                            print(f"\narm is {track:.2f} rad from the command for "
                                  f"{TRACK_ABORT_S} s; stopping")
                            break
                    else:
                        over_since = None
                viewer.sync()
                now = time.perf_counter()
                if now >= nxt:
                    warn = "  TRACKING!" if track > TRACK_WARN and not args.dry_run else ""
                    print("\r" + core.status(n, f" | real-vs-cmd {track:.2f} rad{warn}"),
                          end="", flush=True)
                    nxt = now + 0.2
                time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
    finally:
        if listening:
            stop_listening()
        if args.hold and not args.dry_run:
            print("\n\n[HOLD] arm holding position. CTRL+C to release.")
            try:
                while True:
                    body.send(q_hold)
                    time.sleep(core.dt)
            except KeyboardInterrupt:
                pass
        body.release()
        print(f"\n{n} poses recorded -> {path}" if n else "\nnothing recorded")


def run_calibrate_hand(core, args):
    """Walk one Inspire DOF at a time so the index mapping can be WATCHED."""
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(0, args.network)
    hand = InspireHand()
    time.sleep(1.0)
    names = ["little", "ring", "middle", "index", "thumb_bend", "thumb_rot"]
    print("Each DOF moves on its own, 1000 -> 0 -> 1000. WATCH THE HAND and note")
    print("which finger actually moves; the order below is inferred from the SDK's")
    print("naming, not from a datasheet.\n")
    for i, nm in enumerate(names):
        print(f"  [{i}] expecting: {nm}")
        for v in (1000, 500, 0, 500, 1000):
            vals = [1000] * 6
            vals[i] = v
            for _ in range(5):
                hand.command(vals)
                time.sleep(0.02)
            time.sleep(0.5)
        st = hand.read()
        print(f"      angle_act now {st}")
    print("\nIf a different finger moved than the label says, fix the IDX_* "
          "constants at the top of this file.")


DEX1_TELEOP = ROOT / "teleop" / "keyboard_teleop.py"


def check_key_table(path=DEX1_TELEOP):
    """
    MOTION_KEYS must match teleop/keyboard_teleop.py key for key and sign for
    sign, because that table IS the operation contract.

    Nothing else in the selftest can catch a direction error. The expectation is
    derived from the same table being measured -- `moved = sign * change` -- so
    flipping a key's sign flips the command and the measurement together and
    cancels out. A mutation test proved that: inverting j and l passed every
    other check. So the table is compared directly against the Dex1's, read with
    ast rather than imported, since importing it would pull in a different
    scene for no benefit.
    """
    import ast
    if not path.exists():
        return True, f"cannot compare: {path} not found"
    table = None
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "MOTION_KEYS" for t in node.targets):
            table = ast.literal_eval(node.value)
    if table is None:
        return True, f"cannot compare: no MOTION_KEYS in {path.name}"
    diffs = [f"{k}: dex1 {table.get(k)} != {MOTION_KEYS.get(k)}"
             for k in sorted(set(table) | set(MOTION_KEYS))
             if table.get(k) != MOTION_KEYS.get(k)]
    return not diffs, ("matches all %d keys" % len(table) if not diffs
                       else "; ".join(diffs))


def rotation_about(axis, R0, R1):
    """
    Signed degrees of the rotation R0 -> R1 that `axis` names, decomposed exactly
    as teleop/keyboard_teleop.py does it, so a key that rotates about the wrong
    axis reads as a small number here rather than passing on total magnitude.
    """
    if axis == 3:
        Rr = R1 @ R0.T
        return float(np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0]))), "yaw"
    if axis == 4:
        return hand_angles(R1)[0] - hand_angles(R0)[0], "tilt"
    Rr = R0.T @ R1
    return float(np.degrees(np.arctan2(Rr[2, 1], Rr[1, 1]))), "roll"


def converged_pose(core, q_from, p_t, R_t, iters=2000):
    """
    Where the arm ends up if given unlimited time to reach (p_t, R_t) from q_from.

    This is how the selftest tells "the key is wired to the wrong axis" apart
    from "the arm has run out of room", which look identical if you only measure
    how far the TCP moved. Roll is where it matters: holding the pinch point
    fixed while turning the hand about an axis 225 mm from the wrist is a big
    arm excursion, and the travel is not symmetric -- from one pose the right
    hand had the full 16 deg one way and about 7 deg the other, with 17-25 deg
    of margin on every joint and the solver fully converged. That is geometry,
    not a defect, and a test that calls it a defect trains you to ignore it.
    """
    q_save = core.cfg.q.copy()
    core.cfg.update(q_from.copy())
    core.tcp_task.set_target(mink.SE3.from_rotation_and_translation(
        mink.SO3.from_matrix(R_t), p_t))
    for _ in range(iters):
        try:
            vel = mink.solve_ik(core.cfg, [core.tcp_task, core.posture], core.dt,
                                "daqp", damping=1e-3, limits=core.limits,
                                constraints=core.constraints)
        except mink.NoSolutionFound:
            break
        core.cfg.integrate_inplace(vel, core.dt)
    T = core.tcp_pose()
    core.cfg.update(q_save)
    return T


def run_selftest(core):
    script = [("w", 1.0), ("s", 0.5), ("a", 0.8), ("d", 0.4), ("q", 0.6),
              ("z", 1.0), ("x", 0.5), ("u", 0.6), ("o", 0.6),
              ("i", 1.0), ("k", 0.5), ("j", 1.0), ("l", 0.5)]
    print("Inspire FTP teleop selftest (right arm)")
    keys_ok, keys_msg = check_key_table()
    print(f"key table vs teleop/keyboard_teleop.py: "
          f"{'PASS' if keys_ok else 'FAIL'}  {keys_msg}")
    print(f"{'key':>3} {'hold':>5} {'expected':>10} {'moved':>10} {'off-axis':>9} "
          f"{'other':>6}  result")
    ok_all = keys_ok
    for key, hold in script:
        T0 = core.tcp_pose()
        q_before = core.cfg.q.copy()
        taps = [key]
        for i in range(max(1, int(round(hold / core.dt)))):
            core.apply(core.dt, [key] if i * core.dt >= core.hold_delay else [], taps)
            taps = []
        for _ in range(int(0.5 / core.dt)):
            core.apply(core.dt, [], [])
        T1 = core.tcp_pose()
        axis, sign = MOTION_KEYS[key]
        held_time = max(0.0, hold - core.hold_delay)
        tot = float(np.degrees(np.linalg.norm(rotvec(T1[:3, :3] @ T0[:3, :3].T))))
        if axis < 3:
            exp = core.step_lin + core.lin_speed * held_time
            moved = sign * (T1[axis, 3] - T0[axis, 3])
            off = float(np.linalg.norm(np.delete(T1[:3, 3] - T0[:3, 3], axis)))
            ok = moved > 0.6 * exp and off < 0.003 + 0.2 * abs(moved) and tot < 1.0
            print(f"{key:>3} {hold:5.2f} {exp*1000:8.1f}mm {moved*1000:8.1f}mm "
                  f"{off*1000:7.1f}mm {tot:6.1f}deg  {'PASS' if ok else 'FAIL'}")
        else:
            # Ported from teleop/keyboard_teleop.py: check the rotation is about
            # the axis the key claims, not merely that something rotated. The
            # frame convention is what makes these agree -- approach is R[:, 0]
            # and the closing axis R[:, 1], as on the Dex1.
            exp = np.degrees(core.step_ang + core.ang_speed * held_time)
            R0, R1 = T0[:3, :3], T1[:3, :3]
            change, kind = rotation_about(axis, R0, R1)
            moved = sign * change
            off = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
            other = abs(tot - abs(change))
            ok, note = moved > 0.6 * exp and off < 0.003 and other < 1.0, ""
            if not ok and off < 0.003 and moved > 0:
                # Short of the command, but turning the right way with the TCP
                # held. Ask the arm what it could have done before calling this
                # a fault -- and judge the off-axis rotation against that too,
                # because a solver that cannot deliver pure roll answers with a
                # mixture, so some off-axis rotation IS the limit showing up
                # rather than a second, separate defect.
                Tc = converged_pose(core, q_before, core.p_t, core.R_t)
                avail = sign * rotation_about(axis, R0, Tc[:3, :3])[0]
                tot_c = float(np.degrees(np.linalg.norm(rotvec(Tc[:3, :3] @ R0.T))))
                other_c = abs(tot_c - abs(avail))
                if (avail < 0.9 * exp and moved > 0.6 * avail
                        and other < max(1.0, other_c + 0.5)):
                    ok, note = True, f"LIMIT {avail:.1f} of {exp:.1f}deg available"
            print(f"{key:>3} {hold:5.2f} {exp:8.1f}deg {moved:8.1f}deg "
                  f"{off*1000:7.1f}mm {other:6.1f}deg  {'PASS' if ok else 'FAIL'} "
                  f"{kind} {note}")
        ok_all &= bool(ok)

    # the hand shape and the TCP site must stay consistent with each other
    for t in (0.0, 0.5, 1.0):
        core.set_hand(t)
        p_site = core.model.site_pos[core.site_id].copy()
        p_calc, _ = core.shape.tcp_in_wrist(t)
        d = float(np.linalg.norm(p_site - p_calc)) * 1000
        ok = d < 1e-6
        print(f"hand t={t:.1f}: site follows the pinch, {d:.2e} mm  "
              f"{'PASS' if ok else 'FAIL'}  opening {core.shape.opening_mm(t):.1f} mm, "
              f"angle_set {core.shape.to_inspire(t)}")
        ok_all &= ok
    core.set_hand(0.0)

    # status() and record() were the only callers of pelvis_pose(), and neither
    # was exercised here -- so a missing 'pelvis' body sailed through a green
    # selftest and failed on the first status line of a real run. Both are
    # called now, and record writes to a scratch file.
    try:
        line = core.status(0)
        ok = "TCP" in line and "hand" in line
        print(f"status() renders: {'PASS' if ok else 'FAIL'}")
        ok_all &= ok
    except Exception as e:
        print(f"status() renders: FAIL  {type(e).__name__}: {e}")
        ok_all = False
    try:
        import tempfile
        rec = core.record(Path(tempfile.mkdtemp()) / "selftest.jsonl", dict(mode="selftest"))
        ok = ("tcp_xyz_in_pelvis_m" in rec and len(rec["inspire_angle_set"]) == 6)
        print(f"record() writes a pose: {'PASS' if ok else 'FAIL'}  "
              f"TCP {np.round(rec['tcp_xyz_in_pelvis_m'],3)} m")
        ok_all &= ok
    except Exception as e:
        print(f"record() writes a pose: FAIL  {type(e).__name__}: {e}")
        ok_all = False

    print("\nSELFTEST " + ("PASSED" if ok_all else "FAILED"))
    return ok_all


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=KEY_HELP)
    ap.add_argument("--xml", default=str(XML))
    ap.add_argument("--rate", type=float, default=200.0)
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--release-delay", type=float, default=0.55)
    ap.add_argument("--span", type=float, default=PLATE["length"] * 1000)
    ap.add_argument("--clearance", type=float, default=10.0)
    ap.add_argument("--squeeze", type=float, default=2.0)
    ap.add_argument("--curl-ratio", type=float, default=2.0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--network", default="eno1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-real", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--hold", action="store_true")
    ap.add_argument("--calibrate-hand", action="store_true",
                    help="move one Inspire DOF at a time to verify the index mapping")
    args = ap.parse_args()
    if (args.dry_run or args.check_real) and not args.real:
        ap.error("--dry-run and --check-real need --real")

    shape = HandShape(args.span, args.clearance, args.squeeze, args.curl_ratio)
    speed = args.speed if args.speed is not None else (0.02 if args.real else 0.03)
    core = TeleopCore(xml=args.xml, rate_hz=args.rate, lin_speed=speed,
                      virtual_scene=not args.real, shape=shape)
    if args.calibrate_hand:
        run_calibrate_hand(core, args)
    elif args.selftest:
        sys.exit(0 if run_selftest(core) else 1)
    elif args.real:
        run_real(core, args)
    else:
        run_sim(core, args)


if __name__ == "__main__":
    main()
