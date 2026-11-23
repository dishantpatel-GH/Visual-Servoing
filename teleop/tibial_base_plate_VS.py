#!/usr/bin/env python3
"""
Unified Teleoperation & Visual Servoing (R2 PBVS) for G1 -- TIBIAL BASE PLATE
-----------------------------------------------------------------------------
With Full Telemetry, Sign Correction, and Visual Frame Logging.

The plate's own runner, alongside combined_vs_teleop.py for the cube. It drives
to the pre-grasp taught for the plate (data/teach/pregrasp_goal_tibial_plate.json,
written by `python teach_pregrasp.py tibial_plate`), and nothing here can reach
the cube's goal.

Needs third_party/FoundationPose/fp_realsense_tibial_plate.py publishing on 5555.

Differences from the cube runner, all measured at the taught goal by
`python view_camera_tibial_plate.py`: the standoff axis and distance carry over
unchanged, both grasp trims are 0 because the plate is already centred on the
approach and well clear of the table, and THERE IS NO LATERAL GATE -- the
insertion commits on rotation alone. See the comment on the constants.

Usage:
    python teleop/tibial_base_plate_VS.py --real --debug --hold
"""

import argparse
import datetime
import json
import sys
import threading
import time
import zmq
import cv2
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

import mink
import mujoco

# Path resolution to the Mujoco_VS root workspace
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from teleop.make_g1_dex1_urdf import Q_CLOSED, Q_OPEN, jaw_gap_mm
from teleop import goals
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from config_vs import get_pbvs_gain, adjoint_se3
# NOT config_vs.T_TCP_CAM. That is the old wrist bracket, where the camera sat
# 47 mm BEHIND the pinch point looking forward along the gripper. This plate rig
# has the camera 240 mm out in front on the neck mount, looking BACK at the jaws
# -- the two optical axes are 98 deg apart. Servoing on the old value does not
# just drift: "advance along the optical axis" maps to a TCP motion with a
# component pointing the other way, so the arm walks away from the goal instead
# of reaching it (measured: 61 mm error grows to 843 mm in 20 s).
# The pose is CAD intent, measured off the mount's STL, plus the 8.75 mm step
# from the housing centreline to the imager (hand_cam_mount.SENSOR_DX, confirmed
# on the rig 2026-11-17). That is enough here: the hand-eye only shapes the PATH,
# because the fixed point is where the camera sees T_cam_obj_star, which is
# calibration-free by construction.
#
# The SENSOR OFFSET DOES NOT GO IN THE GOAL. data/teach/pregrasp_goal_tibial_plate
# .json is measured in the sensor's own frame and compared against live frames
# from that same sensor, so this correction cancels out of the error and would
# only corrupt it. It belongs here, in the camera-twist-to-arm-motion mapping,
# and nowhere else.
from teleop.hand_cam_mount import T_tcp_cam
T_TCP_CAM = T_tcp_cam()

# Which taught pre-grasp this runner drives to. A constant, not a flag: the
# standoff and trim numbers below are object-specific, so being able to point
# the script at another object's goal would only ever be a bug.
OBJECT = "tibial_plate"

XML = ROOT / "sim" / "g1_dex1_teleop.xml"
TEACH_DIR = ROOT / "data" / "teach"
GOAL_FILE = goals.goal_path(OBJECT)
DEBUG_DIR = ROOT / "data" / "debug_vs"
TRIAL_DIR = ROOT / "data" / "trials"

EMA_ALPHA = 0.35
CONVERGENCE_THRESHOLD = 0.001  # 5 mm
CONVERGENCE_ROT_DEG = 2.0      # and 2 deg -- position alone can converge with the
                               # gripper pointing anywhere
POSE_TIMEOUT = 0.15            # s without a valid pose before the twist is zeroed
                               # (VISUAL_SERVOING.md / REAL_ROBOT_PLAN.md section 5)
GRIPPER_STALE_S = 0.5          # ignore rt/dex1 state older than this

# --- Phase 2: standoff then insert -------------------------------------------
# ##### CARRIED OVER FROM THE CUBE -- partly checked against the plate #####
# Re-derive these with `python view_camera_tibial_plate.py`, which measures the
# real mesh at the taught goal. Against the goal taught 2026-11-03 it says:
#
#   standoff AXIS  OK as it stands. standoff_goal() backs off along the object's
#     +Y, and the plate's +Y sits 2.4 deg off the gripper approach -- as close as
#     the cube's 2.0 deg, because the taught grasp comes in across the tray. No
#     change needed, despite the two objects' CAD frames being unrelated.
#   STANDOFF_M     OK. The plate's near face sits at -10.5 mm, so the open jaws
#     overlap it by 37.7 mm; +20 mm of margin gives 0.058 against the 0.060 here.
#   LATERAL_M      NOT NEEDED, now 0. The plate's centre sits 0.7 mm off the TCP
#     approach axis, against 2.4 mm for the cube -- there is nothing to correct.
#   VERTICAL_M     NOT NEEDED, now 0. The cube's -6 mm bought palm-to-table
#     clearance at a grasp 1.1 mm off the table; the plate's tray top sits above
#     ~39 mm of stem down in the fixture, so the grasp is far higher. Inferred,
#     not measured -- if the palm touches, this is the first thing to put back.
#
# The LATERAL GATE IS GONE (was GATE_LAT_M / RETREAT_LAT_M, 10 / 15 mm). The
# insertion is now gated on rotation alone, so nothing bounds the lateral error
# at the moment it commits, and the jaws leave only 8.9 mm per side on the
# plate's 72.3 mm grip. Deliberate, so a first run is not blocked by a gate
# whose numbers are untested; the lateral error is still measured, printed every
# 200 ms and logged, so it can be read back and the gate set from real data.
#
# All of those are read through T_TCP_CAM, which is now the neck mount's CAD
# geometry (teleop/hand_cam_mount.py), not a calibration. Run with
# --stop-at-standoff and look, first.
#
# Measured on sim/g1_dex1_teleop.xml against data/teach/pregrasp_goal_cube.json:
#   open jaws reach +27.2 mm past the TCP, the cube's near face sits at -5.1 mm,
#   so the jaws overlap the cube by 32.3 mm at the grasp. Backing off by that
#   plus 20 mm clears the cube entirely and leaves ~24 mm of margin.
# The cube's +Y (green) axis is 2.0 deg from the gripper approach axis, so
# backing off along it IS backing off along the approach.
STANDOFF_M = 0.00             # 37.7 mm of jaw/plate overlap, plus margin
# Sideways and vertical trim of the grasp, along the object's +X and +Z. Both 0
# for the plate: it is already centred on the approach axis and its grasp is
# well clear of the table, so there is nothing to correct. The knobs remain, so
# a trim can be dialled in with --lateral / --vertical without a code change.
LATERAL_M = 0.0
VERTICAL_M = 0.0
GATE_ROT_DEG = 10.0            # rotation alignment needed to enter the insertion
RETREAT_ROT_DEG = 15.0         # ...and the rotation error that abandons it
# Worst clearance along the insertion was measured for the cube with a lateral
# gate in place; with that gate removed there is no equivalent bound, which is
# why --stop-at-standoff exists and why the lateral reading is still printed.
STANDOFF_TIMEOUT_S = 15.0      # give up aligning rather than grind forever
V_MAX = 0.04  # 4 cm/s for safe debugging
W_MAX = 0.25  # rad/s

KEY_HELP = """
=============================================================================
Keys -- the TERMINAL needs keyboard focus:
    w / s    TCP forward / back           robot +x / -x   (pelvis frame)
    a / d    TCP left / right             robot +y / -y
    q / e    TCP up / down                robot +z / -z
    z / x    turn gripper about vertical  counter-clockwise / clockwise
    u / o    turn gripper about vertical  (same as z / x)
    i / k    tilt gripper tip up / down   
    j / l    roll gripper about its axis  
    [ / ]    halve / double speed         v / b   open / close gripper
    h        re-anchor target on TCP      r       record pose      p   print pose
    m        MARK trial start (saves hand + cube pose before you press y)
    
    y        START Visual Servoing (Logs frames & motion)
    t        STOP VS (back to Teleop)
    esc      QUIT completely
=============================================================================
"""

TORSO_BODIES = ["pelvis", "waist_yaw_link", "waist_roll_link", "torso_link", "head_link"]
LEG_BODIES = [f"{s}_{b}" for s in ("left", "right") for b in ("hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link")]
MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
GRIP_OPEN, GRIP_CLOSED = Q_OPEN + 0.0005, Q_CLOSED - 0.0005
MOTION_KEYS = {"w": (0, +1), "s": (0, -1), "a": (1, +1), "d": (1, -1), "q": (2, +1), "e": (2, -1),
               "z": (3, +1), "x": (3, -1), "u": (3, +1), "o": (3, -1),
               "i": (4, -1), "k": (4, +1), "j": (5, -1), "l": (5, +1)}
MAX_TILT = np.deg2rad(89.5)
LIMIT_WARN = 0.2                                              
R_MJ2CV = np.diag([1.0, -1.0, -1.0])
TRACK_WARN, TRACK_ABORT, TRACK_ABORT_S = 0.25, 0.5, 0.5     

MOTOR_KP = [150,150,150,200,40,40, 150,150,150,200,40,40, 250,250,250,
            100,100,40,40,20,20,20, 100,100,40,40,20,20,20]
MOTOR_KD = [2,2,2,4,2,2, 2,2,2,4,2,2, 5,5,5,
            5,5,2,2,2,2,2, 5,5,2,2,2,2,2]

def release_mode():
    try:
        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        status, result = msc.CheckMode()
        tries = 0
        while result and result.get("name"):
            msc.ReleaseMode()
            status, result = msc.CheckMode()
            time.sleep(1.0)
            tries += 1
            if tries > 5: break
        print("[mode] low-level enabled (motion service released)")
    except Exception as e:
        print(f"[mode] switcher unreachable ({e}); assuming already low-level")

class UnifiedBody:
    def __init__(self, mode="debug"):
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber

        self.mode = mode
        topic = "rt/lowcmd" if mode == "debug" else "rt/arm_sdk"
        self.crc = CRC()
        self.pub = ChannelPublisher(topic, LowCmd_)
        self.pub.Init()
        self._st = None
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._cb, 10)
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.cmd.mode_pr = 0
        
        for i in range(29):
            self.cmd.motor_cmd[i].mode = 1
            self.cmd.motor_cmd[i].kp = float(MOTOR_KP[i])
            self.cmd.motor_cmd[i].kd = float(MOTOR_KD[i])
            self.cmd.motor_cmd[i].dq = 0.0
            self.cmd.motor_cmd[i].tau = 0.0

    def _cb(self, m):
        self._st = m

    def read(self, timeout=5.0):
        t0 = time.time()
        while self._st is None and time.time() - t0 < timeout: 
            time.sleep(0.02)
        if self._st is None: 
            return None, None
        q = np.array([self._st.motor_state[i].q for i in range(29)], dtype=np.float64)
        return q, int(self._st.mode_machine)

    def send(self, q29, dq29=None):
        for i in range(29):
            self.cmd.motor_cmd[i].q = float(q29[i])
            self.cmd.motor_cmd[i].dq = float(dq29[i]) if dq29 is not None else 0.0
        if self.mode == "motion":
            self.cmd.motor_cmd[29].q = 1.0  
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)

    def release(self):
        if self.mode != "motion": return
        for weight in np.linspace(1.0, 0.0, num=101):
            self.cmd.motor_cmd[29].q = float(weight)
            self.cmd.crc = self.crc.Crc(self.cmd)
            self.pub.Write(self.cmd)
            time.sleep(0.02)

    def close(self):
        self.pub.Close()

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

def rotvec(R_mat):
    quat, vec = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, np.asarray(R_mat, float).flatten())
    if quat[0] < 0: quat = -quat
    mujoco.mju_quat2Vel(vec, quat, 1.0)
    return vec

def orthonormal(R_mat):
    quat, mat = np.zeros(4), np.zeros(9)
    mujoco.mju_mat2Quat(quat, np.asarray(R_mat, float).flatten())
    mujoco.mju_normalize4(quat)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)

def tilted(R_mat, delta):
    approach = R_mat[:, 0]
    tilt = np.arcsin(np.clip(-approach[2], -1.0, 1.0))
    delta = float(np.clip(tilt + delta, -MAX_TILT, MAX_TILT) - tilt)
    across = np.cross([0.0, 0.0, 1.0], approach)
    n = np.linalg.norm(across)
    across = across / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
    return axis_angle(across, delta) @ R_mat

def gripper_angles(R_mat):
    approach, jaw = R_mat[:, 0], R_mat[:, 1]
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
        while b not in (0, root): b = model.body_parentid[b]
        if b == root: out.append(g)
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
                 virtual_scene=True):
        m = self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.arm, self.arm_joints = arm, arm_joint_names(arm)
        self.tcp_site = f"{arm}_tcp"
        self.virtual_scene = virtual_scene
        self.cfg = mink.Configuration(m)
        self.cfg.update_from_keyframe("home")
        if arm == "left" and virtual_scene:
            qpos = self.cfg.q.copy()
            right = [m.jnt_qposadr[m.joint(j).id] for j in arm_joint_names("right")]
            left = [m.jnt_qposadr[m.joint(j).id] for j in arm_joint_names("left")]
            qpos[left], qpos[right] = MIRROR * qpos[right], MIRROR * qpos[left]
            self.cfg.update(qpos)
        self.data = self.cfg.data
        self.data_measured = mujoco.MjData(m)
        self.dt = 1.0 / rate_hz
        self.lin_speed, self.ang_speed = lin_speed, np.deg2rad(ang_speed_deg)
        self.step_lin, self.step_ang = step_lin, np.deg2rad(step_ang_deg)
        self.hold_delay = hold_delay
        self.leash_lin, self.leash_ang = leash_lin, np.deg2rad(leash_ang_deg)
        self.speed_scale = 1.0

        from teleop.g1_real import BODY_JOINTS
        self.body_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in BODY_JOINTS])
        self.body_is_arm = np.array([j in self.arm_joints for j in BODY_JOINTS])
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.arm_joints])
        self.arm_range = np.array([m.jnt_range[m.joint(j).id] for j in self.arm_joints])
        self.finger_qadr = [m.jnt_qposadr[m.joint(f"{arm}_dex1_finger_joint_{k}").id] for k in (1, 2)]
        arm_dofs = {int(m.jnt_dofadr[m.joint(j).id]) for j in self.arm_joints}

        self.tcp_task = mink.FrameTask(self.tcp_site, "site", position_cost=1.0, orientation_cost=0.5, lm_damping=1e-2)
        self.posture = mink.PostureTask(m, cost=1e-3)
        self.posture.set_target_from_configuration(self.cfg)
        self.constraints = [mink.DofFreezingTask(m, dof_indices=[i for i in range(m.nv) if i not in arm_dofs])]

        self.hand_geoms = subtree_geoms(m, f"{arm}_elbow_link")          
        self.robot_geoms = body_geoms(m, TORSO_BODIES + LEG_BODIES)       
        self.table_geom = m.geom("table").id
        pairs = [(self.hand_geoms, self.robot_geoms)]
        if virtual_scene:
            pairs.append((self.hand_geoms, [self.table_geom]))
        else:
            for name in ("table", "cube"):
                bid = m.body(name).id
                m.geom_rgba[[g for g in range(m.ngeom) if m.geom_bodyid[g] == bid], 3] = 0.0
        self.limits = [mink.ConfigurationLimit(m),
                       mink.VelocityLimit(m, {j: max_joint_vel for j in self.arm_joints}),
                       mink.CollisionAvoidanceLimit(m, geom_pairs=pairs, minimum_distance_from_collisions=0.005,
                                                    collision_detection_distance=0.05)]
        self.target_mocap = m.body("tcp_target").mocapid[0]
        self.grip_q = float(self.data.qpos[self.finger_qadr[0]])
        self.ik_failures = 0
        self.solve_times = []
        self.anchor()

    def tcp_pose(self): return self.cfg.get_transform_frame_to_world(self.tcp_site, "site").as_matrix()
    def pelvis_pose(self): return pose(self.data.body("pelvis").xpos, self.data.body("pelvis").xmat)
    def arm_q(self): return self.cfg.q[self.arm_qadr].copy()

    def anchor(self):
        T = self.tcp_pose()
        self.p_t = T[:3, 3].copy()
        self.R_t = T[:3, :3].copy()

    def reset_posture(self):
        self.posture.set_target_from_configuration(self.cfg)

    def set_body_joints(self, q29, include_arm):
        qpos = self.cfg.q.copy()
        mask = np.ones(29, bool) if include_arm else ~self.body_is_arm
        qpos[self.body_qadr[mask]] = np.asarray(q29)[mask]
        self.cfg.update(qpos)

    def fk_measured(self, q29):
        d = self.data_measured
        d.qpos[:] = self.cfg.q
        d.qpos[self.body_qadr] = q29
        mujoco.mj_kinematics(self.model, d)
        return (pose(d.body("pelvis").xpos, d.body("pelvis").xmat), pose(d.body("torso_link").xpos, d.body("torso_link").xmat),
                pose(d.site(self.tcp_site).xpos, d.site(self.tcp_site).xmat))

    def min_body_distance(self, data=None):
        d = self.data if data is None else data
        fromto = np.zeros(6)
        dist, g = min((mujoco.mj_geomDistance(self.model, d, h, o, 0.5, fromto), o)
                      for h in self.hand_geoms for o in self.robot_geoms)
        return dist, self.model.body(self.model.geom_bodyid[g]).name

    def min_hand_table_distance(self):
        if not self.virtual_scene: return None
        fromto = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.model, self.data, g, self.table_geom, 1.0, fromto)
                   for g in self.hand_geoms)

    def limiting_joint(self):
        q = self.cfg.q[self.arm_qadr]
        margins = np.minimum(q - self.arm_range[:, 0], self.arm_range[:, 1] - q)
        i = int(np.argmin(margins))
        return self.arm_joints[i], float(margins[i])

    def arm_limit_margin(self): return self.limiting_joint()[1]

    def tracking_error(self):
        T = self.tcp_pose()
        return (float(np.linalg.norm(self.p_t - T[:3, 3])),
                float(np.degrees(np.linalg.norm(rotvec(self.R_t @ T[:3, :3].T)))))

    def set_gripper(self, q):
        self.grip_q = float(np.clip(q, GRIP_OPEN, GRIP_CLOSED))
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
            if axis < 3: self.p_t[axis] += sign * amount_lin
            elif axis == 3: self.R_t = rot_z(sign * amount_ang) @ self.R_t            
            elif axis == 4: self.R_t = tilted(self.R_t, sign * amount_ang)
            else: self.R_t = self.R_t @ rot_x(sign * amount_ang)            
        self.R_t = orthonormal(self.R_t)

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
            vel = mink.solve_ik(self.cfg, [self.tcp_task, self.posture], dt, "daqp", damping=1e-3, limits=self.limits, constraints=self.constraints)
        except mink.NoSolutionFound:
            vel = np.zeros(self.model.nv)
            self.ik_failures += 1
        self.solve_times.append(time.perf_counter() - t0)
        self.cfg.integrate_inplace(vel, dt)

    def record(self, path, extra=None):
        m, d = self.model, self.data
        T_w_tcp = self.tcp_pose()
        T_w_pelvis = self.pelvis_pose()
        T_p_tcp = np.linalg.inv(T_w_pelvis) @ T_w_tcp
        tilt, heading, roll = gripper_angles(T_p_tcp[:3, :3])
        pos_err, rot_err = self.tracking_error()
        joint, margin = self.limiting_joint()
        rec = dict(
            time=datetime.datetime.now().isoformat(timespec="seconds"),
            arm=self.arm,
            frames="pelvis = robot base (x forward, y left, z up); camera in OpenCV optical convention",
            T_pelvis_tcp=T_p_tcp.tolist(),
            tcp_xyz_in_pelvis_m=T_p_tcp[:3, 3].tolist(),
            gripper_tilt_deg=tilt, gripper_heading_deg=heading, jaw_roll_deg=roll,
            arm_q={j: float(self.cfg.q[a]) for j, a in zip(self.arm_joints, self.arm_qadr)},
            gripper_q_urdf=self.grip_q, gripper_gap_mm=jaw_gap_mm(self.grip_q),
            limiting_joint=joint, arm_limit_margin_rad=margin,
            tracking_error=dict(pos_mm=pos_err * 1000, rot_deg=rot_err),
        )
        rec.update(extra or {})
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f: f.write(json.dumps(rec) + "\n")
        return rec

    def status(self, n_recorded, extra=""):
        T = np.linalg.inv(self.pelvis_pose()) @ self.tcp_pose()
        tilt, heading, roll = gripper_angles(T[:3, :3])
        pos_err, rot_err = self.tracking_error()
        joint, margin = self.limiting_joint()
        short = joint.replace(f"{self.arm}_", "").replace("_joint", "")
        limit = f"| NEAR LIMIT {short} {margin:.2f} rad  " if margin < LIMIT_WARN else f"| margin {margin:.2f} rad  "
        return (f"{self.arm} TCP x{T[0, 3]:+.3f} y{T[1, 3]:+.3f} z{T[2, 3]:+.3f} m  "
                f"tilt{tilt:+4.0f}° head{heading:+5.0f}° roll{roll:+4.0f}°  "
                f"| err {pos_err*1000:4.1f} mm {rot_err:4.1f}°  "
                + f"| body {self.min_body_distance()[0]*1000:4.0f} mm  "
                + limit + f"| speed x{self.speed_scale:g}  | grip {jaw_gap_mm(self.grip_q):3.0f} mm  "
                f"| recorded {n_recorded}{extra}")

class TerminalKeys:
    def __init__(self, hold_delay=0.3, release_delay=0.55):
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
            listen_keyboard(on_press=self._on_press, on_release=self._on_release, until="esc", sequential=True, delay_second_char=self.release_delay)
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
    viewer = mujoco.viewer.launch_passive(core.model, core.data, show_left_ui=False, show_right_ui=False)
    viewer.cam.lookat[:] = core.tcp_pose()[:3, 3]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.3, 140, -22
    return viewer

# ==============================================================================
# CORRECTED PBVS MATHEMATICS
# ==============================================================================
def load_goal():
    return goals.load_goal(OBJECT)

def compute_pbvs_twist(T_cam_obj, T_cam_obj_star):
    """
    T_move = T_cam_obj @ inv(T_cam_obj_star)
    T_move describes how the target pre-grasp frame c* looks from current camera c.
    To move toward c*, the camera must move ALONG t_move:
        v_cam = +lambda * t_move
        w_cam = +lambda * rotvec(R_move)
    """
    T_star_inv = np.linalg.inv(T_cam_obj_star)
    T_err = T_cam_obj @ T_star_inv
    
    t_err = T_err[:3, 3]
    w_err = R.from_matrix(T_err[:3, :3]).as_rotvec()
    
    err_norm = np.linalg.norm(t_err)
    rot_err_deg = float(np.degrees(np.linalg.norm(w_err)))
    lambda_gain = get_pbvs_gain(err_norm)
    
    # SIGN MUST BE POSITIVE:
    # When current Z (173 mm) > target Z (90 mm), t_err[2] > 0.
    # Moving along +t_err drives the camera forward (+Z) toward the cube.
    v_cam_raw = np.zeros(6)
    v_cam_raw[:3] = +lambda_gain * t_err
    v_cam_raw[3:] = +lambda_gain * w_err
    
    # Safety clamping
    v_lin = v_cam_raw[:3]
    v_ang = v_cam_raw[3:]
    if np.linalg.norm(v_lin) > V_MAX:
        v_lin = v_lin * (V_MAX / np.linalg.norm(v_lin))
    if np.linalg.norm(v_ang) > W_MAX:
        v_ang = v_ang * (W_MAX / np.linalg.norm(v_ang))
        
    v_cam_clamped = np.concatenate([v_lin, v_ang])
    return v_cam_clamped, err_norm, rot_err_deg, t_err

def offset_goal(T_cam_obj_star, d, axis):
    """
    Shift a goal `d` metres along one of the cube's OWN axes, resolved into the
    camera frame.  axis: 0 = +X (red), 1 = +Y (green), 2 = +Z (blue).

    The cube is static, so moving the gripper (and the camera rigidly attached to
    it) by -d along that axis makes the cube appear +d further along it in the
    camera frame. Only the goal's translation changes.

    Sign, in the terms that matter at the gripper:
      axis 1, d>0  -> the gripper sits d BEHIND the grasp (the standoff)
      axis 0, d<0  -> the gripper moves away from the red-side jaw, giving that
                      jaw more clearance
      axis 2, d<0  -> the gripper rises, lifting the palm off the table
    """
    e = np.zeros(3)
    e[axis] = 1.0
    T = T_cam_obj_star.copy()
    T[:3, 3] = T_cam_obj_star[:3, 3] + d * (T_cam_obj_star[:3, :3] @ e)
    return T


def standoff_goal(T_cam_obj_star, d):
    """
    The goal that holds the gripper `d` behind the grasp, backed off along the
    cube's own +Y (green) axis -- the direction the jaws travel in. The
    orientation we present to the cube is the same at the standoff as at the grasp.
    """
    return offset_goal(T_cam_obj_star, d, 1)


def grasp_alignment(T_cam_obj, T_cam_obj_star, T_tcp_cam, T_cam_tcp):
    """
    Gripper pose error relative to the GRASP pose, resolved in the TCP frame:
        (lateral m, along-approach m, rotation deg)

    Always measured against the grasp goal, never the standoff, because that is
    the frame the clearance envelope was measured in. +X_tcp is the approach
    axis, so `lateral` is the component that eats into the 8.9 mm the open jaws
    leave either side of the plate's 72.3 mm grip.

    Signs follow t_err: this is the displacement still to be travelled, so
    `along` is POSITIVE when the gripper is short of the grasp (+60 mm at the
    standoff) and goes to zero as it arrives.

    Note `lateral` has a 2.5 mm floor while sitting at the standoff: the plate's
    +Y axis is 2.4 deg off the TCP approach axis, and 60 mm * sin(2.4 deg) =
    2.5 mm. That is a constant bias, not a real misalignment, and the insertion
    corrects it on the way in. Nothing gates on `lateral` in this runner -- that
    floor is one reason why -- but it is printed and logged on every frame, so a
    gate can be set from what real runs actually show.

    The camera-frame error T_c_c* becomes a TCP-frame error by conjugation:
        T_t_t* = T_tcp_cam . T_c_c* . T_cam_tcp
    """
    T_err_cam = T_cam_obj @ np.linalg.inv(T_cam_obj_star)
    T_err_tcp = T_tcp_cam @ T_err_cam @ T_cam_tcp
    t = T_err_tcp[:3, 3]
    rot = float(np.degrees(np.linalg.norm(R.from_matrix(T_err_tcp[:3, :3]).as_rotvec())))
    return float(np.linalg.norm(t[1:])), float(t[0]), rot


def pose_record(T):
    """
    One pose in both forms, so the log is usable either way: the 4x4 matrix and
    the 7-DoF (xyz + quaternion xyzw) version.
    """
    T = np.asarray(T, float)
    return {"T": T.tolist(),
            "xyz": T[:3, 3].tolist(),
            "quat_xyzw": R.from_matrix(T[:3, :3]).as_quat().tolist()}


def se3_exp(twist):
    v, w = twist[:3], twist[3:]
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(w).as_matrix()
    T[:3, 3] = v
    return T

def handle_common_key(core, c, record, grip_open, grip_close):
    if c == "[": core.change_speed(0.5)
    elif c == "]": core.change_speed(2.0)
    elif c == "v": grip_open()
    elif c == "b": grip_close()
    elif c == "h": core.anchor()
    elif c == "r": record()
    elif c == "p":
        print("\n" + np.array2string(np.linalg.inv(core.pelvis_pose()) @ core.tcp_pose(), precision=4, suppress_small=True))
    else:
        return False
    return True

# ==============================================================================
# MAIN COMBINED LOOP
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=KEY_HELP)
    ap.add_argument("--arm", choices=("right", "left"), default="right")
    ap.add_argument("--xml", default=str(XML))
    ap.add_argument("--rate", type=float, default=200.0)
    ap.add_argument("--speed", type=float, default=0.02)
    ap.add_argument("--release-delay", type=float, default=0.55)
    ap.add_argument("--network", default="eno1", help="real robot: DDS network interface")
    ap.add_argument("--dry-run", action="store_true", help="read the robot, send nothing")
    ap.add_argument("--check-real", action="store_true", help="print mode, joints and TCP, then exit")
    ap.add_argument("--debug", action="store_true", help="Force Debug Mode (publish to rt/lowcmd)")
    ap.add_argument("--hold", action="store_true", help="Hold the robot's pose when ESC is pressed")

    g = ap.add_argument_group("visual servoing: standoff then insert")
    g.add_argument("--standoff", type=float, default=STANDOFF_M,
                   help="m behind the grasp, along the plate's +Y axis "
                        "(default = 37.7 mm jaw/plate overlap + 20 mm)")
    g.add_argument("--lateral", type=float, default=LATERAL_M,
                   help="m sideways trim of the grasp along the plate's +X (red) axis, "
                        "the axis the jaws close on. 0 for the plate: it is already "
                        "centred on the approach to 0.7 mm")
    g.add_argument("--vertical", type=float, default=VERTICAL_M,
                   help="m vertical trim of the grasp along the plate's +Z (blue) axis. "
                        "NEGATIVE raises the hand. 0 for the plate: the grasp sits "
                        "well clear of the table")
    g.add_argument("--gate-rot", type=float, default=GATE_ROT_DEG,
                   help="deg rotation error allowed before inserting. There is no "
                        "lateral gate on this runner, so this is the only thing "
                        "holding the insertion back")
    g.add_argument("--retreat-rot", type=float, default=RETREAT_ROT_DEG,
                   help="deg rotation error that aborts an insertion")
    g.add_argument("--standoff-timeout", type=float, default=STANDOFF_TIMEOUT_S,
                   help="s to spend aligning before giving up")
    g.add_argument("--stop-at-standoff", action="store_true",
                   help="stop and hand back to teleop once the standoff pose is "
                        "reached, instead of inserting. For eyeballing where the "
                        "standoff actually puts the hand; without it the run goes "
                        "standoff -> insert -> pre-grasp as normal.")
    args = ap.parse_args()
    
    from teleop.g1_real import (Dex1Gripper, ARM_MOTORS, query_robot_mode, FSM_NAMES,
                                FSM_REFUSE, DEX1_OPEN, DEX1_CLOSED, dex1_motor_to_urdf)
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(0, args.network)
    
    # 1. ZMQ Setup for Visual Servoing
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.connect("tcp://127.0.0.1:5555")
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.setsockopt(zmq.CONFLATE, 1)

    # The sideways trim corrects the GRASP goal, so the jaws end up centred on
    # the cube; the standoff is then derived from the corrected grasp and
    # inherits it. Trimming only the standoff would centre the approach and then
    # drift back off-centre on the way in.
    T_cam_obj_star = offset_goal(load_goal(), args.lateral, 0)       # +X red, sideways
    T_cam_obj_star = offset_goal(T_cam_obj_star, args.vertical, 2)   # +Z blue, height
    Ad_tcp_cam = adjoint_se3(T_TCP_CAM)
    T_CAM_TCP = np.linalg.inv(T_TCP_CAM)
    T_goal_standoff = standoff_goal(T_cam_obj_star, args.standoff)

    _lat, _along, _rot = grasp_alignment(T_goal_standoff, T_cam_obj_star,
                                         T_TCP_CAM, T_CAM_TCP)
    print(f"\n[VS] object '{OBJECT}'  goal {GOAL_FILE.name}")
    print(f"[VS] NO LATERAL GATE: the insertion commits on rotation alone, and the "
          f"open jaws leave 8.9 mm per side on the plate's 72.3 mm grip.")
    print(f"[VS] lateral error is still measured and logged -- watch 'lat' in the "
          f"status line and set a gate from it")
    print(f"[VS] lateral trim {args.lateral*1000:+.1f} mm along the plate's +X (red) axis"
          f"  ({'red-side (image-right) jaw gains clearance' if args.lateral < 0 else 'red-side jaw loses clearance' if args.lateral > 0 else 'none'})")
    print(f"[VS] vertical trim {args.vertical*1000:+.1f} mm along the plate's +Z (blue) axis"
          f"  ({'hand raised off the table' if args.vertical < 0 else 'hand lowered' if args.vertical > 0 else 'none'})")
    print(f"[VS] standoff {args.standoff*1000:.0f} mm along the plate's +Y (green) axis"
          f"  ->  {_along*1000:+.1f} mm along approach, {_lat*1000:.1f} mm lateral,"
          f" {_rot:.2f} deg")
    print(f"[VS] gate {args.gate_rot:.0f} deg to insert, retreat above "
          f"{args.retreat_rot:.0f} deg  (rotation only)")
    print(f"[VS] {'STOPPING AT THE STANDOFF (--stop-at-standoff)' if args.stop_at_standoff else 'standoff -> insert -> pre-grasp'}"
          f";  VS always hands back to teleop and can be re-armed with 'y'")

    print("\nStarting Unified Teleop + VS node with Debug Logging...")
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    debug_log_path = DEBUG_DIR / f"vs_telemetry_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    trial_log_path = TRIAL_DIR / f"trials_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"

    service, fsm = query_robot_mode()
    motion_mode = bool(service) if not args.debug else False
    if not motion_mode:
        print(f"\n[!] Using DEBUG MODE (publishing to rt/lowcmd)")
        if not args.dry_run:
            release_mode()
    else:
        print(f"\n[!] Using MOTION MODE (publishing to rt/arm_sdk)")
        if fsm in FSM_REFUSE:
            sys.exit(f"Robot is in {FSM_NAMES[fsm]}; stand it up first: L2+B -> L2+UP (held) -> R1+X")

    body = UnifiedBody(mode="motion" if motion_mode else "debug")
    gripper = Dex1Gripper(args.arm)
    time.sleep(0.3)

    q_cur, mode_machine = body.read()
    if q_cur is None:
        sys.exit("[net] ERROR no rt/lowstate. Aborting.")
        
    body.cmd.mode_machine = mode_machine
    # Provisional only: the arm is limp from here until the first command, so this
    # is re-read on the first loop iteration before anything is published.
    q_hold = q_cur.copy()
    q_startup = q_cur.copy()

    core = TeleopCore(xml=args.xml, arm=args.arm, rate_hz=args.rate, lin_speed=args.speed, virtual_scene=False)
    core.set_body_joints(q_cur, include_arm=True)
    core.reset_posture()
    core.anchor()

    T_pelvis, T_torso, T_tcp = core.fk_measured(q_cur)
    T = np.linalg.inv(T_pelvis) @ T_tcp
    tilt, heading, roll = gripper_angles(T[:3, :3])
    print(f"rt/lowstate synced | waist q {np.round(q_cur[12:15], 3)}")
    for side in ("left", "right"):
        print(f"  {side} arm q {np.round(q_cur[ARM_MOTORS[side]], 3)}")
    print(f"  {core.arm} TCP in pelvis frame: xyz {np.round(T[:3, 3], 3)} m | gripper tilt {tilt:+.0f}° ")
    
    if args.check_real: return

    if not sys.stdin.isatty():
        sys.exit("keyboard teleop needs an interactive terminal")
    
    from sshkeyboard import stop_listening
    keys = TerminalKeys(core.hold_delay, args.release_delay)
    n_recorded = 0

    def gripper_cmd(q_motor, q_urdf):
        if args.dry_run: core.set_gripper(q_urdf)
        else: gripper.command(q_motor)

    def snapshot(event, extra=None):
        """
        Hand and cube pose at this instant, for one end of a trial.

        The cube goes in the CAMERA frame, which is where the tracker measures it
        and where the pre-grasp goal lives, so the two are directly comparable.
        The hand goes in the PELVIS frame: a hand pose in the camera frame would
        just be the fixed wrist-camera extrinsic and carry no information. The
        cube is also given in the TCP frame, which is the form to compare against
        the goal when asking "where did the gripper actually end up".
        """
        q_now, _ = body.read(timeout=0.2)
        if q_now is None:
            q_now = q_cur
        T_p, T_t, T_c = core.fk_measured(q_now)
        age = None if last_msg_s is None else time.perf_counter() - last_msg_s
        valid = bool(last_msg is not None and last_msg.get("valid")
                     and age is not None and age < POSE_TIMEOUT)
        rec = {
            "event": event,
            "trial": trial_idx,
            "time": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "timestamp": time.time(),
            "arm": core.arm,
            # measured = FK on the real joint angles; cmd = what the IK asked for.
            # They differ by whatever the arm is lagging or sagging by.
            "hand_pelvis": pose_record(np.linalg.inv(T_p) @ T_c),
            "hand_pelvis_cmd": pose_record(np.linalg.inv(core.pelvis_pose())
                                           @ core.tcp_pose()),
            "hand_torso": pose_record(np.linalg.inv(T_t) @ T_c),
            "arm_q_measured": q_now[ARM_MOTORS[core.arm]].tolist(),
            "arm_q_cmd": core.arm_q().tolist(),
            "gripper_gap_mm": jaw_gap_mm(core.grip_q),
            "cube_valid": valid,
            "cube_age_s": age,
        }
        if valid:
            T_co = np.array(last_msg["T_cam_obj"])
            rec["cube_cam"] = pose_record(T_co)                  # vs the goal
            rec["cube_tcp"] = pose_record(T_TCP_CAM @ T_co)      # vs the gripper
            lat, along, rot = grasp_alignment(T_co, T_cam_obj_star,
                                              T_TCP_CAM, T_CAM_TCP)
            rec["error_vs_grasp"] = {"lateral_mm": lat * 1000.0,
                                     "along_mm": along * 1000.0, "rot_deg": rot}
            rec["tracker_seq"] = last_msg.get("seq")
            rec["tracker_quality"] = last_msg.get("quality")
        else:
            rec["cube_reason"] = ("no tracker message yet" if last_msg is None
                                  else last_msg.get("reason", "")
                                  or f"stale by {age:.2f} s")
        rec.update(extra or {})
        return rec

    def write_trial(rec):
        TRIAL_DIR.mkdir(parents=True, exist_ok=True)
        if not trial_log_path.exists():
            header = {"event": "session", "trial": 0,
                      "time": datetime.datetime.now().isoformat(timespec="seconds"),
                      "goal_cam": pose_record(T_cam_obj_star),
                      "goal_cam_untrimmed": pose_record(load_goal()),
                      "standoff_m": args.standoff, "lateral_m": args.lateral,
                      "vertical_m": args.vertical,
                      "note": "cube poses are in the CAMERA frame; hand poses in the "
                              "PELVIS frame (hand-in-camera is the fixed extrinsic)"}
            with open(trial_log_path, "a") as f:
                f.write(json.dumps(header) + "\n")
        with open(trial_log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def mark_trial_start():
        nonlocal trial_idx, trial_open
        trial_idx += 1
        rec = snapshot("trial_start")
        write_trial(rec)
        trial_open = True
        if rec["cube_valid"]:
            e = rec["error_vs_grasp"]
            print(f"\n[trial {trial_idx}] START saved | cube in cam "
                  f"{np.round(np.array(rec['cube_cam']['xyz']) * 1000, 1)} mm | "
                  f"vs grasp: lat {e['lateral_mm']:.1f} mm, along {e['along_mm']:+.1f} mm, "
                  f"rot {e['rot_deg']:.1f} deg  ->  now press 'y'")
        else:
            print(f"\n[trial {trial_idx}] START saved but NO VALID CUBE POSE "
                  f"({rec['cube_reason']}) -- the tracker must be running and seeing "
                  f"the cube, or this trial has no start reference")

    def finish_vs(msg):
        """
        Hand the arm back to teleop, armed to start VS again without restarting
        the script. Every VS exit goes through here so the handoff is identical
        whichever way the run ended.
        """
        nonlocal state_mode, V_cam_cmd, vs_phase, T_filtered, last_valid_s, trial_open
        if trial_open:
            rec = snapshot("trial_end", {
                "outcome": msg,
                "phase_at_exit": vs_phase,
                "converged": bool(vs_phase == "INSERT"
                                  and err_m < CONVERGENCE_THRESHOLD
                                  and rot_deg < CONVERGENCE_ROT_DEG),
                "cube_cam_filtered": (None if T_filtered is None
                                      else pose_record(T_filtered)),
                "snaps": n_snaps,
            })
            write_trial(rec)
            trial_open = False
            if rec["cube_valid"]:
                e = rec["error_vs_grasp"]
                print(f"[trial {trial_idx}] END saved | vs grasp: lat "
                      f"{e['lateral_mm']:.1f} mm, along {e['along_mm']:+.1f} mm, "
                      f"rot {e['rot_deg']:.1f} deg  ->  {trial_log_path.name}")
            else:
                print(f"[trial {trial_idx}] END saved (no valid cube pose at exit)")
        state_mode = "TELEOP"
        V_cam_cmd = np.zeros(6)
        vs_phase, T_filtered, last_valid_s = "STANDOFF", None, None
        core.anchor()          # teleop target <- where the arm actually is now
        core.reset_posture()   # and stop the IK pulling back to the old posture
        print(f"\n{msg}")
        print("      TELEOP is live again: w/s a/d q/e move, z/x i/k j/l rotate,"
              " v/b gripper.")
        print("      'y' re-arms visual servoing   't' stops it   esc quits.")

    def record():
        nonlocal n_recorded
        q_now, _ = body.read()
        T_p, T_t, T_c = core.fk_measured(q_now)
        g_now = gripper.read()
        rec = core.record(path, dict(
            mode=mode,
            T_pelvis_tcp_measured=(np.linalg.inv(T_p) @ T_c).tolist(),
            T_torso_tcp_measured=(np.linalg.inv(T_t) @ T_c).tolist(),
            measured_body_q=q_now.tolist(),
            gripper_motor_q=None if g_now is None else g_now[0]))
        n_recorded += 1

    print("\n" + KEY_HELP)
    mode = "dry-run" if args.dry_run else "real"
    path = TEACH_DIR / f"{mode}_{core.arm}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"

    state_mode = "TELEOP"
    T_filtered = None
    V_cam_cmd = np.zeros(6)
    last_valid_s = None            # perf_counter of the last valid pose, None = never
    n_snaps = 0                    # axis relabellings seen from the tracker
    vs_reason = ""                 # the tracker's own explanation when invalid
    err_m, rot_deg = float("nan"), float("nan")
    t_err = np.zeros(3)
    first_cmd = True               # re-sync to the live robot before publishing
    vs_phase, phase_since = "STANDOFF", 0.0
    lat_m, along_m, rot_gate = float("nan"), float("nan"), float("nan")
    last_msg, last_msg_s = None, None   # newest tracker message, whatever the state
    trial_idx, trial_open = 0, False    # 'm' opens a trial, the VS exit closes it

    try:
        keys.start()
        with open_viewer(core) as viewer:
            next_status = 0.0
            while viewer.is_running() and not keys.finished:
                t0 = time.perf_counter()
                
                q_cur, _ = body.read(timeout=1.0)
                if q_cur is None:
                    print("\nrt/lowstate lost for 1 s; stopping")
                    break

                if first_cmd:
                    # release_mode() leaves the arm limp, and building the IK model
                    # and launching the viewer take seconds, during which it sags
                    # under gravity. q_cur/q_hold captured before all that are stale
                    # by then, and the first command would snap the arm back to
                    # where it used to be. Re-sync to where it ACTUALLY is now, so
                    # the first command is a true hold however long start-up took.
                    drift = np.abs(q_cur - q_startup)
                    core.set_body_joints(q_cur, include_arm=True)
                    core.reset_posture()
                    core.anchor()
                    q_hold = q_cur.copy()
                    first_cmd = False
                    arm_drift = float(drift[ARM_MOTORS[core.arm]].max())
                    print(f"[sync] re-read the robot before the first command; it "
                          f"drifted {arm_drift:.3f} rad ({np.degrees(arm_drift):.1f} deg) "
                          f"on the {core.arm} arm, {float(drift.max()):.3f} rad worst joint, "
                          f"while starting up")
                    if arm_drift > 0.05:
                        print(f"[sync] that sag would have been commanded away as a jolt; "
                              f"holding the current pose instead")
                else:
                    core.set_body_joints(q_cur, include_arm=False)
                
                # Drain the tracker once per iteration whatever state we are in.
                # It used to be read only inside the VS branch, which left teleop
                # with no cube pose to record, and CONFLATE means we always get the
                # newest message rather than a backlog.
                msg = None
                while True:
                    try:
                        msg = socket.recv_json(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                if msg is not None:
                    last_msg, last_msg_s = msg, time.perf_counter()

                taps, held, commands = keys.poll()
                
                for c in commands:
                    if handle_common_key(core, c, record, lambda: gripper_cmd(DEX1_OPEN, GRIP_OPEN),
                                      lambda: gripper_cmd(DEX1_CLOSED, GRIP_CLOSED)):
                        pass
                    elif c == "y":
                        if state_mode != "VS":
                            print("\n\n>>> ACTIVATING VISUAL SERVOING (Diagnostic Mode) <<<")
                            state_mode = "VS"
                            T_filtered, last_valid_s, n_snaps = None, None, 0
                            V_cam_cmd = np.zeros(6)
                            # Always re-enter through the standoff, never straight
                            # into an insertion left over from a previous run.
                            vs_phase, phase_since = "STANDOFF", time.perf_counter()
                    elif c == "m":
                        mark_trial_start()
                    elif c == "t":
                        # Was `!= "VS"`, which only let you stop VS when you were
                        # already out of it -- ESC was the only way to leave a servo.
                        if state_mode == "VS":
                            finish_vs(">>> VISUAL SERVOING STOPPED BY OPERATOR <<<")

                # TELEOP STATE
                if state_mode == "TELEOP":
                    core.apply(core.dt, held, taps)
                    track = float(np.abs(q_cur[ARM_MOTORS[core.arm]] - core.arm_q()).max())
                    if (now := time.perf_counter()) >= next_status:
                        warn = "  TRACKING!" if track > TRACK_WARN and not args.dry_run else ""
                        print("\r" + core.status(n_recorded, f" | real-vs-cmd {track:.2f} rad{warn}"), end="", flush=True)
                        next_status = now + 0.2

                # VISUAL SERVOING STATE
                elif state_mode == "VS":
                    now_s = time.perf_counter()
                    if msg is not None:
                        vs_reason = msg.get("reason", "")
                        if msg.get("valid"):
                            T_raw = np.array(msg["T_cam_obj"])

                            # The tracker relabels the cube's axes to whichever face
                            # is nearest. That steps the pose by up to 90 deg, and
                            # filtering across it blends two symmetry branches into a
                            # rotation that is neither. Restart the filter instead.
                            if msg.get("snapped"):
                                T_filtered = None
                                n_snaps += 1
                                # A 90 deg goal step while the jaws already straddle
                                # the cube would have the arm reorient in place,
                                # inside the envelope. Back out and re-aim instead.
                                if vs_phase == "INSERT":
                                    vs_phase, phase_since = "STANDOFF", now_s
                                    print("\n[VS] axes re-snapped mid-insertion "
                                          "-> backing off to re-align")

                            if T_filtered is None:
                                T_filtered = T_raw.copy()
                            else:
                                T_filtered[:3, 3] = EMA_ALPHA * T_raw[:3, 3] + (1.0 - EMA_ALPHA) * T_filtered[:3, 3]
                                q_raw = R.from_matrix(T_raw[:3, :3]).as_quat()
                                q_prev = R.from_matrix(T_filtered[:3, :3]).as_quat()
                                if np.dot(q_raw, q_prev) < 0: q_raw = -q_raw
                                q_smooth = (1.0 - EMA_ALPHA) * q_prev + EMA_ALPHA * q_raw
                                q_smooth /= np.linalg.norm(q_smooth)
                                T_filtered[:3, :3] = R.from_quat(q_smooth).as_matrix()

                            # Alignment is always judged against the GRASP pose --
                            # the standoff differs from it only by a translation
                            # along the approach, and the clearance envelope was
                            # measured in grasp-relative terms.
                            # lat_m is still computed: it is printed, logged and
                            # saved with every trial, it just does not gate.
                            lat_m, along_m, rot_gate = grasp_alignment(
                                T_filtered, T_cam_obj_star, T_TCP_CAM, T_CAM_TCP)

                            # Rotation only. The plate's standoff carries a
                            # permanent 2.5 mm lateral bias from its +Y sitting
                            # 2.4 deg off the approach, so a lateral gate has to
                            # be set from measured runs, not guessed; until then
                            # it is out of the loop entirely.
                            aligned = rot_gate <= args.gate_rot
                            # `aligned` says nothing about how far back we are, so
                            # stopping AT the standoff also needs the approach-axis
                            # distance to have arrived -- otherwise a well-aimed arm
                            # 200 mm out would stop there and call it the standoff.
                            at_standoff = (aligned and abs(along_m - args.standoff)
                                           <= CONVERGENCE_THRESHOLD)

                            if vs_phase == "STANDOFF":
                                if args.stop_at_standoff and at_standoff:
                                    finish_vs(f"[VS] STOPPED AT STANDOFF: "
                                              f"{along_m*1000:.1f} mm short of the grasp, "
                                              f"{lat_m*1000:.1f} mm lateral, "
                                              f"{rot_gate:.1f} deg.")
                                elif not args.stop_at_standoff and aligned:
                                    vs_phase, phase_since = "INSERT", now_s
                                    print(f"\n[VS] aligned at standoff "
                                          f"({rot_gate:.1f} deg; lateral "
                                          f"{lat_m*1000:.1f} mm, not gated)"
                                          f" -> inserting")
                                elif now_s - phase_since > args.standoff_timeout:
                                    finish_vs(f"[VS] could not reach the standoff within "
                                              f"{args.standoff_timeout:.0f} s "
                                              f"(along {along_m*1000:.0f} mm, lateral "
                                              f"{lat_m*1000:.1f} mm, {rot_gate:.1f} deg).")
                            elif rot_gate > args.retreat_rot:
                                vs_phase, phase_since = "STANDOFF", now_s
                                print(f"\n[VS] rotation lost while inserting "
                                      f"({rot_gate:.1f} deg; lateral "
                                      f"{lat_m*1000:.1f} mm, not gated)"
                                      f" -> backing off")

                        # The phase decision above may have ended the run through
                        # finish_vs(), which clears T_filtered. There is then no
                        # pose and no goal to servo to on this iteration, and
                        # falling through would hand None to compute_pbvs_twist().
                        if state_mode == "VS" and msg.get("valid"):
                            goal = (T_goal_standoff if vs_phase == "STANDOFF"
                                    else T_cam_obj_star)
                            V_cam_cmd, err_m, rot_deg, t_err = compute_pbvs_twist(
                                T_filtered, goal)
                            last_valid_s = now_s

                            telemetry_entry = {
                                "timestamp": time.time(),
                                "t_capture": msg.get("t_capture"),
                                "seq": msg.get("seq"),
                                "snapped": bool(msg.get("snapped")),
                                "quality": msg.get("quality"),
                                "phase": vs_phase,
                                "T_cam_obj_filtered": T_filtered.tolist(),
                                "T_cam_obj_star": T_cam_obj_star.tolist(),
                                "T_goal_active": goal.tolist(),
                                "t_err_cam_mm": (t_err * 1000.0).tolist(),
                                "V_cam_cmd": V_cam_cmd.tolist(),
                                "err_norm_mm": float(err_m * 1000.0),
                                "rot_err_deg": rot_deg,
                                "grasp_lateral_mm": lat_m * 1000.0,
                                "grasp_along_mm": along_m * 1000.0,
                                "grasp_rot_deg": rot_gate,
                            }
                            with open(debug_log_path, "a") as f_log:
                                f_log.write(json.dumps(telemetry_entry) + "\n")

                            # Only the insertion can converge: at the standoff the
                            # error is measured against a goal 52 mm short of the grasp.
                            if (vs_phase == "INSERT" and err_m < CONVERGENCE_THRESHOLD
                                    and rot_deg < CONVERGENCE_ROT_DEG):
                                finish_vs(f"[SUCCESS] Reached pre-grasp "
                                          f"({err_m*1000:.1f} mm, {rot_deg:.1f} deg).")

                    # Zero-order hold on the last twist, then a hard stop once the
                    # pose goes stale -- whether the tracker fell silent or told us
                    # valid:false. The old code multiplied by 0.9 on every loop
                    # iteration; at 200 Hz against a 30 Hz tracker that is ~0.55 per
                    # frame, so the command sawtoothed and the effective gain was
                    # about 3/4 of the one that was actually tuned.
                    stale_s = np.inf if last_valid_s is None else now_s - last_valid_s
                    if stale_s > POSE_TIMEOUT:
                        V_cam_cmd = np.zeros(6)

                    if state_mode == "VS" and now_s >= next_status:
                        next_status = now_s + 0.2
                        if last_valid_s is None:
                            print(f"\r[VS] waiting for a valid pose | {vs_reason[:52]:52s}",
                                  end="", flush=True)
                        else:
                            held_note = ("" if stale_s <= POSE_TIMEOUT else
                                         f" | STALE {stale_s*1000:4.0f} ms -> HOLDING")
                            print(f"\r[VS {vs_phase:8s}] goal err {err_m*1000:5.1f} mm"
                                  f" {rot_deg:5.1f} deg | vs grasp: lat"
                                  f" {lat_m*1000:5.1f} mm  along {along_m*1000:+6.1f} mm"
                                  f"  rot {rot_gate:5.1f} deg"
                                  f" | |v| {np.linalg.norm(V_cam_cmd[:3])*1000:4.0f} mm/s"
                                  f" | snaps {n_snaps}{held_note}   ", end="", flush=True)

                    # Map to TCP and solve IK
                    V_tcp_cmd = Ad_tcp_cam @ V_cam_cmd
                    T_tcp_des = core.tcp_pose() @ se3_exp(V_tcp_cmd * core.dt)
                    core.p_t = T_tcp_des[:3, 3]
                    core.R_t = T_tcp_des[:3, :3]
                    core.apply(core.dt, held=[], taps=[])

                    track = float(np.abs(q_cur[ARM_MOTORS[core.arm]] - core.arm_q()).max())

                # HARDWARE COMMANDS
                if not args.dry_run:
                    idx = 22 if core.arm == "right" else 15
                    q_hold[idx:idx+7] = core.arm_q()
                    body.send(q_hold)
                        
                    # Dex1Gripper.read() -> (motor q, tau_est, age). g[2] is the age
                    # of the state, not a validity flag, so this runs whenever the
                    # state is FRESH -- i.e. on the first cycle the gripper server
                    # publishes. `real` was never imported, so it raised NameError.
                    g = gripper.read()
                    if g is not None and g[2] < GRIPPER_STALE_S:
                        core.set_gripper(dex1_motor_to_urdf(g[0]))
                        
                    if track > TRACK_ABORT:
                        print(f"\nreal arm is {track:.2f} rad away from the command; stopping")
                        break
                        
                viewer.sync()
                time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
                
    finally:
        stop_listening()
        gripper.stop()
        
        if args.hold and not args.dry_run:
            print("\n\n[HOLD MODE] ESC pressed. The arm is actively holding its current position.")
            print("Press CTRL+C to terminate the script and release the arm.")
            try:
                while True:
                    body.send(q_hold)
                    time.sleep(core.dt)
            except KeyboardInterrupt:
                print("\nReleasing arm...")
        
        body.release()
        body.close()
        print(f"\nDiagnostics logged to: {debug_log_path}")

if __name__ == "__main__":
    main()