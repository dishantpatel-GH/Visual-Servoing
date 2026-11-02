#!/usr/bin/env python3
"""
Keyboard teleoperation of one G1 arm with a Dex1-1 gripper, using mink differential IK.

Simulation:
    python teleop/keyboard_teleop.py [--arm left] [--head-view]
    python teleop/keyboard_teleop.py --selftest [--arm left]

Real robot:
    python teleop/keyboard_teleop.py --real --dry-run
    python teleop/keyboard_teleop.py --real [--arm left]             (Auto-detects Motion vs Debug mode)
    python teleop/keyboard_teleop.py --real [--arm left] --debug     (Forces Debug Mode via rt/lowcmd)
    python teleop/keyboard_teleop.py --real [--arm left] --hold      (Keeps the arm frozen after pressing ESC)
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

from make_g1_dex1_urdf import Q_CLOSED, Q_OPEN, jaw_gap_mm
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

ROOT = Path(__file__).resolve().parent.parent
XML = ROOT / "sim" / "g1_dex1_teleop.xml"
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
    esc      quit (If --hold is used, the arm freezes in place until CTRL+C is pressed)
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


# Exact arrays from real_pick.py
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
        print(f"[mode] CheckMode -> {status} {result}")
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


# ==============================================================================
# UnifiedBody: Direct port of `Body` from `real_pick.py` mapped for dual modes
# ==============================================================================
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
            self.cmd.motor_cmd[29].q = 1.0  # Assert authority for arm_sdk
            
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)

    def release(self):
        if self.mode != "motion": 
            return
        print("\nRamping down arm_sdk weight...")
        for weight in np.linspace(1.0, 0.0, num=101):
            self.cmd.motor_cmd[29].q = float(weight)
            self.cmd.crc = self.crc.Crc(self.cmd)
            self.pub.Write(self.cmd)
            time.sleep(0.02)
# ==============================================================================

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

        from g1_real import BODY_JOINTS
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
        if not self.virtual_scene:
            return None
        fromto = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.model, self.data, g, self.table_geom, 1.0, fromto)
                   for g in self.hand_geoms)

    def arm_limit_margin(self):
        return self.limiting_joint()[1]

    def limiting_joint(self):
        q = self.cfg.q[self.arm_qadr]
        margins = np.minimum(q - self.arm_range[:, 0], self.arm_range[:, 1] - q)
        i = int(np.argmin(margins))
        return self.arm_joints[i], float(margins[i])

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
            if axis < 3:
                self.p_t[axis] += sign * amount_lin
            elif axis == 3:
                self.R_t = rot_z(sign * amount_ang) @ self.R_t            
            elif axis == 4:
                self.R_t = tilted(self.R_t, sign * amount_ang)
            else:
                self.R_t = self.R_t @ rot_x(sign * amount_ang)            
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
            vel = mink.solve_ik(self.cfg, [self.tcp_task, self.posture], dt, "daqp", damping=1e-3,
                                limits=self.limits, constraints=self.constraints)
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
        if self.virtual_scene:
            mujoco.mj_camlight(m, d)
            c = m.camera("head_cam").id
            T_w_cam = pose(d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3) @ R_MJ2CV)
            T_w_obj = pose(d.body("cube").xpos, d.body("cube").xmat)
            rec.update(T_pelvis_cube=(np.linalg.inv(T_w_pelvis) @ T_w_obj).tolist(),
                       T_tcp_cube=(np.linalg.inv(T_w_tcp) @ T_w_obj).tolist(),
                       T_headcam_cube=(np.linalg.inv(T_w_cam) @ T_w_obj).tolist(),
                       hand_to_table_mm=self.min_hand_table_distance() * 1000)
        rec.update(extra or {})
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def status(self, n_recorded, extra=""):
        T = np.linalg.inv(self.pelvis_pose()) @ self.tcp_pose()
        tilt, heading, roll = gripper_angles(T[:3, :3])
        pos_err, rot_err = self.tracking_error()
        table = self.min_hand_table_distance()
        joint, margin = self.limiting_joint()
        short = joint.replace(f"{self.arm}_", "").replace("_joint", "")
        limit = f"| NEAR LIMIT {short} {margin:.2f} rad  " if margin < LIMIT_WARN else f"| margin {margin:.2f} rad  "
        return (f"{self.arm} TCP x{T[0, 3]:+.3f} y{T[1, 3]:+.3f} z{T[2, 3]:+.3f} m  "
                f"tilt{tilt:+4.0f}° head{heading:+5.0f}° roll{roll:+4.0f}°  "
                f"| err {pos_err*1000:4.1f} mm {rot_err:4.1f}°  "
                + (f"| table {table*1000:4.0f} mm  " if table is not None else "")
                + f"| body {self.min_body_distance()[0]*1000:4.0f} mm  "
                + limit + f"| speed x{self.speed_scale:g}  | grip {jaw_gap_mm(self.grip_q):3.0f} mm  "
                f"| recorded {n_recorded}{extra}")


class TerminalKeys:
    def __init__(self, hold_delay, release_delay):
        self.hold_delay, self.release_delay = hold_delay, release_delay
        self.lock = threading.Lock()
        self.pressed, self.taps, self.commands = [], [], []
        self.finished = False
        self.pressed = {} 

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


class HeadView:
    def __init__(self, model):
        import cv2
        self.cv2, self.renderer, self.next = cv2, mujoco.Renderer(model, 480, 848), 0.0

    def show(self, data):
        now = time.perf_counter()
        if self.renderer is None or now < self.next:
            return
        self.next = now + 0.1
        try:
            self.renderer.update_scene(data, camera="head_cam")
            self.cv2.imshow("head_cam", self.renderer.render()[..., ::-1])
            self.cv2.waitKey(1)
        except Exception as exc:
            print(f"\nhead view disabled: {exc}")
            self.renderer = None


def handle_common_key(core, c, record, grip_open, grip_close):
    if c == "[":
        core.change_speed(0.5)
    elif c == "]":
        core.change_speed(2.0)
    elif c == "v":
        grip_open()
    elif c == "b":
        grip_close()
    elif c == "h":
        core.anchor()
    elif c == "r":
        record()
    elif c == "p":
        print("\n" + np.array2string(np.linalg.inv(core.pelvis_pose()) @ core.tcp_pose(), precision=4, suppress_small=True))
    else:
        return False
    return True


def open_viewer(core):
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(core.model, core.data, show_left_ui=False, show_right_ui=False)
    viewer.cam.lookat[:] = core.tcp_pose()[:3, 3]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.3, 140, -22
    return viewer


def run_sim(core, args):
    if not sys.stdin.isatty():
        sys.exit("keyboard teleop needs an interactive terminal; use --selftest for a headless check")
    from sshkeyboard import stop_listening

    path = TEACH_DIR / f"sim_{core.arm}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    keys = TerminalKeys(core.hold_delay, args.release_delay)
    head_view = HeadView(core.model) if args.head_view else None
    n_recorded = 0

    def record():
        nonlocal n_recorded
        rec = core.record(path, dict(mode="sim"))
        n_recorded += 1
        p = np.array(rec["T_tcp_cube"])[:3, 3]
        print(f"\n[recorded #{n_recorded}] TCP {np.round(rec['tcp_xyz_in_pelvis_m'], 4)} m in pelvis | "
              f"cube in TCP frame {np.round(p * 1000, 1)} mm | gap {rec['gripper_gap_mm']:.0f} mm")

    print(KEY_HELP)
    print(f"simulation, {core.arm} arm; recording to {path}\n")
    keys.start()
    with open_viewer(core) as viewer:
        next_status = 0.0
        while viewer.is_running() and not keys.finished:
            t0 = time.perf_counter()
            taps, held, commands = keys.poll()
            for c in commands:
                handle_common_key(core, c, record, lambda: core.set_gripper(GRIP_OPEN), lambda: core.set_gripper(GRIP_CLOSED))
            core.apply(core.dt, held, taps)
            viewer.sync()
            now = time.perf_counter()
            if now >= next_status:
                print("\r" + core.status(n_recorded), end="", flush=True)
                next_status = now + 0.2
            if head_view is not None:
                head_view.show(core.data)
            time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
    stop_listening()
    print(f"\n{n_recorded} poses recorded -> {path}" if n_recorded else "\nnothing recorded")


def run_real(core, args):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    import g1_real as real

    ChannelFactoryInitialize(0, args.network)
    
    # Query Robot Mode via real module merely for logging
    service, fsm = real.query_robot_mode()
    fsm_text = "n/a" if fsm is None else f"{fsm} ({real.FSM_NAMES.get(fsm, 'unknown id')})"
    print(f"motion service: {service or '(none: debug mode)'} | locomotion FSM: {fsm_text}")

    # Determine execution mode
    motion_mode = bool(service) if not args.debug else False
    if not motion_mode:
        print(f"\n[!] Using DEBUG MODE (publishing to rt/lowcmd)")
        if not args.dry_run:
            release_mode() # Kicks 'ai' or other motion services
    else:
        print(f"\n[!] Using MOTION MODE (publishing to rt/arm_sdk)")
        if fsm in real.FSM_REFUSE:
            sys.exit(f"Robot is in {real.FSM_NAMES[fsm]}; stand it up first: L2+B -> L2+UP (held) -> R1+X")

    # Initialize the UnifiedBody publisher (this creates the correct DDS endpoint)
    body = UnifiedBody(mode="motion" if motion_mode else "debug")
    gripper = real.Dex1Gripper(core.arm)
    time.sleep(0.3)

    # Read EXACT post-release state from the hardware to lock `mode_machine` and q29
    q_cur, mode_machine = body.read()
    if q_cur is None:
        sys.exit("[net] ERROR no rt/lowstate — robot on? NIC right? Aborting.")
        
    body.cmd.mode_machine = mode_machine # Lock FSM State!
    q_hold = q_cur.copy() # Baseline array for 29 joints

    # Sync Mink IK Core to Hardware State
    core.set_body_joints(q_cur, include_arm=True)
    g = gripper.read()
    if g is not None and g[2] < 0.5:
        core.set_gripper(real.dex1_motor_to_urdf(g[0]))
    core.reset_posture()
    core.anchor()

    T_pelvis, T_torso, T_tcp = core.fk_measured(q_cur)
    T = np.linalg.inv(T_pelvis) @ T_tcp
    tilt, heading, roll = gripper_angles(T[:3, :3])
    print(f"rt/lowstate synced | waist q {np.round(q_cur[12:15], 3)}")
    for side in ("left", "right"):
        print(f"  {side} arm q {np.round(q_cur[real.ARM_MOTORS[side]], 3)}")
    print(f"  {core.arm} TCP in pelvis frame: xyz {np.round(T[:3, 3], 3)} m | gripper tilt {tilt:+.0f}° ")
    
    if args.check_real:
        return

    if not args.dry_run and motion_mode:
        print(f"\nAbout to take the {core.arm} arm over rt/arm_sdk. It holds its current pose first.")
        print("Hands clear, remote in hand (L2+B = damping). Start with taps, not holds.")
        if input("Type 'yes' to enable: ").strip().lower() != "yes":
            sys.exit("not enabled")

    if not sys.stdin.isatty():
        sys.exit("keyboard teleop needs an interactive terminal")
    
    from sshkeyboard import stop_listening

    mode = "dry-run" if args.dry_run else "real"
    path = TEACH_DIR / f"{mode}_{core.arm}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    keys = TerminalKeys(core.hold_delay, args.release_delay)
    n_recorded, listening = 0, False

    def gripper_cmd(q_motor, q_urdf):
        if args.dry_run:
            core.set_gripper(q_urdf)
        else:
            gripper.command(q_motor)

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
        meas = np.array(rec["T_pelvis_tcp_measured"])[:3, 3]
        print(f"\n[recorded #{n_recorded}] TCP commanded {np.round(rec['tcp_xyz_in_pelvis_m'], 4)} m, "
              f"measured {np.round(meas, 4)} m in pelvis | gap {rec['gripper_gap_mm']:.0f} mm")

    print("\n" + KEY_HELP)
    print(f"{mode}, {core.arm} arm; recording to {path}\n")
    over_since = None
    
    try:
        keys.start()
        listening = True
        with open_viewer(core) as viewer:
            next_status = 0.0
            while viewer.is_running() and not keys.finished:
                t0 = time.perf_counter()
                
                # Fetch fresh physical state
                q_cur, _ = body.read()
                core.set_body_joints(q_cur, include_arm=False)
                
                taps, held, commands = keys.poll()
                for c in commands:
                    handle_common_key(core, c, record, lambda: gripper_cmd(real.DEX1_OPEN, GRIP_OPEN),
                                      lambda: gripper_cmd(real.DEX1_CLOSED, GRIP_CLOSED))
                                      
                core.apply(core.dt, held, taps)
                
                # Compute divergence between commanded IK and physical arm
                q_arm_real = q_cur[real.ARM_MOTORS[core.arm]]
                track = float(np.abs(q_arm_real - core.arm_q()).max())
                
                if not args.dry_run:
                    # Inject active arm targets into the 29-joint array
                    idx = 22 if core.arm == "right" else 15
                    q_hold[idx:idx+7] = core.arm_q()
                    body.send(q_hold)
                        
                    g = gripper.read()
                    if g is not None and g[2] < 0.5:
                        core.set_gripper(real.dex1_motor_to_urdf(g[0]))
                        
                    if track > TRACK_ABORT:
                        over_since = over_since or time.perf_counter()
                        if time.perf_counter() - over_since > TRACK_ABORT_S:
                            print(f"\nreal arm is {track:.2f} rad away from the command for {TRACK_ABORT_S} s; stopping")
                            break
                    else:
                        over_since = None
                        
                viewer.sync()
                now = time.perf_counter()
                if now >= next_status:
                    warn = "  TRACKING!" if track > TRACK_WARN and not args.dry_run else ""
                    print("\r" + core.status(n_recorded, f" | real-vs-cmd {track:.2f} rad{warn}"), end="", flush=True)
                    next_status = now + 0.2
                time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
                
    finally:
        if listening:
            stop_listening()
        gripper.stop()
        
        # --- HOLD LOGIC ---
        if args.hold and not args.dry_run:
            print("\n\n[HOLD MODE] ESC pressed. The arm is actively holding its current position.")
            print("Press CTRL+C to terminate the script and release the arm.")
            try:
                while True:
                    body.send(q_hold)
                    time.sleep(core.dt)
            except KeyboardInterrupt:
                print("\nReleasing arm...")
        
        # Ramp down if in motion mode
        body.release()
            
        print(f"\n{n_recorded} poses recorded -> {path}" if n_recorded else "nothing recorded")


def run_selftest(core):
    script = [("w", 1.0), ("s", 0.5), ("a", 0.8), ("d", 0.4), ("q", 0.6),
              ("z", 1.0), ("x", 0.5), ("i", 1.0), ("k", 0.5), ("j", 1.0), ("l", 0.5),
              ("s", 0.05), ("k", 0.05), ("e", 6.0)]
    print(f"{core.arm} arm")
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
                ok = moved > 0.02                                     
                note = "long hold down"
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

    print("\nSELFTEST " + ("PASSED" if passed else "FAILED"))
    return passed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=KEY_HELP)
    ap.add_argument("--arm", choices=("right", "left"), default="right")
    ap.add_argument("--xml", default=str(XML))
    ap.add_argument("--rate", type=float, default=200.0, help="IK / control rate, Hz")
    ap.add_argument("--speed", type=float, default=None, help="held-key linear speed, m/s (default 0.03 sim, 0.02 real)")
    ap.add_argument("--release-delay", type=float, default=0.55)
    ap.add_argument("--head-view", action="store_true", help="simulation: show the head camera image")
    ap.add_argument("--selftest", action="store_true", help="simulation: headless scripted check")
    ap.add_argument("--real", action="store_true", help="drive the real robot")
    ap.add_argument("--network", default="eno1", help="real robot: DDS network interface")
    ap.add_argument("--dry-run", action="store_true", help="real robot: read the robot, send nothing")
    ap.add_argument("--check-real", action="store_true", help="real robot: print mode, joints and TCP, then exit")
    
    # NEW ARGUMENTS
    ap.add_argument("--debug", action="store_true", help="Force Debug Mode (publish to rt/lowcmd) instead of auto-detecting")
    ap.add_argument("--hold", action="store_true", help="Hold the robot's pose when ESC is pressed")
    
    args = ap.parse_args()
    if (args.dry_run or args.check_real) and not args.real:
        ap.error("--dry-run and --check-real need --real")
    speed = args.speed if args.speed is not None else (0.02 if args.real else 0.03)
    core = TeleopCore(xml=args.xml, arm=args.arm, rate_hz=args.rate, lin_speed=speed, virtual_scene=not args.real)
    if args.selftest:
        sys.exit(0 if run_selftest(core) else 1)
    if args.real:
        run_real(core, args)
    else:
        run_sim(core, args)


if __name__ == "__main__":
    main()