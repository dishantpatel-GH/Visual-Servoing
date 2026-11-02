#!/usr/bin/env python3
"""
Real-robot I/O for the keyboard teleop: G1 arm joints over rt/arm_sdk, Dex1-1 gripper over rt/dex1/<side>/cmd.

Robot mode: rt/arm_sdk only acts while the G1 motion service stands the robot. Enter it with
L2+B (damping) -> L2+UP (locked standing, robot held or hung) -> R1+X (main operation control).
Do not use debug mode (L2+R2); that stops the motion service. Emergency: L2+B (damping).

Message layout and gains follow xr_teleoperate G1_29_ArmController in motion mode:
    every joint filled with its current q; arms kp 80 / kd 3; wrists kp 40 / kd 1.5; others kp 300 / kd 3
    weight motor_cmd[29].q = 1 from the first message (the arms then follow rt/arm_sdk exactly)
    release: weight ramps 1 -> 0, blending the arms back to the motion service's own pose
Gripper: dex1_1_gripper_server motor units. Measured on the right gripper: 0 rad closed (fingers touching),
5.32 rad open against the mechanical stop (data/real/dex1_right_limits_*.json).
"""
import json
import threading
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_, unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

# G1 29-DoF motor order in rt/lowstate and rt/lowcmd / rt/arm_sdk
BODY_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
               for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
BODY_JOINTS += ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
BODY_JOINTS += [f"{s}_{j}_joint" for s in ("left", "right")
                for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
ARM_MOTORS = {"left": list(range(15, 22)), "right": list(range(22, 29))}
WEIGHT_INDEX = 29
KP_ARM, KD_ARM, KP_WRIST, KD_WRIST, KP_OTHER, KD_OTHER = 80.0, 3.0, 40.0, 1.5, 300.0, 3.0
WRIST_MOTORS = {19, 20, 21, 26, 27, 28}
ARM_RATE = 250.0
MAX_JOINT_SPEED = 2.0            # rad/s, second guard on the published command (the IK already limits 1.5 rad/s)
STATE_STALE_S = 0.1
FSM_NAMES = {0: "zero torque", 1: "damping", 3: "sit", 200: "main operation control",
             501: "motion control (reported after R1+X on this robot)", 702: "lie-to-stand", 706: "squat/stand-up"}
FSM_REFUSE = {0, 1, 3}

DEX1_OPEN, DEX1_CLOSED = 5.32, 0.0
DEX1_KP, DEX1_KD, DEX1_SPEED, DEX1_RATE = 5.0, 0.05, 3.0, 200.0
Q_URDF_CLOSED, Q_URDF_STROKE = 0.0245, 0.0445


def dex1_motor_to_urdf(q_motor):
    return Q_URDF_CLOSED - Q_URDF_STROKE * q_motor / DEX1_OPEN


def query_robot_mode():
    """Read-only: (motion service name, locomotion FSM id). An empty name means debug mode."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.g1.loco.g1_loco_api import ROBOT_API_ID_LOCO_GET_FSM_ID
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

    switcher = MotionSwitcherClient()
    switcher.SetTimeout(3.0)
    switcher.Init()
    code, result = switcher.CheckMode()
    service = (result or {}).get("name", "") if code == 0 else ""
    fsm = None
    if service:
        loco = LocoClient()
        loco.SetTimeout(3.0)
        loco.Init()
        code, data = loco._Call(ROBOT_API_ID_LOCO_GET_FSM_ID, json.dumps({}))
        if code == 0:
            fsm = json.loads(data)["data"]
    return service, fsm


class G1Arms:
    """rt/lowstate reader and rt/arm_sdk writer. Publishes nothing until enable()."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = None
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_state, 10)
        t_end = time.time() + 5.0
        while self._state is None and time.time() < t_end:
            time.sleep(0.05)
        if self._state is None:
            raise RuntimeError("no rt/lowstate; check the network interface and that the robot is on")
        self._pub = None
        self._thread = None
        self._running = False
        self.weight = 0.0

    def _on_state(self, msg):
        q = np.array([msg.motor_state[i].q for i in range(29)])
        with self._lock:
            self._state = (time.time(), q, msg.mode_machine)

    def read(self):
        """(29 joint positions, age of the sample in seconds)."""
        with self._lock:
            stamp, q, _ = self._state
        return q.copy(), time.time() - stamp

    def enable(self):
        q, age = self.read()
        if age > STATE_STALE_S:
            raise RuntimeError("rt/lowstate is stale")
        with self._lock:
            mode_machine = self._state[2]
        self._crc = CRC()
        self._msg = unitree_hg_msg_dds__LowCmd_()
        self._msg.mode_pr = 0
        self._msg.mode_machine = mode_machine
        for i in range(29):
            cmd = self._msg.motor_cmd[i]
            cmd.mode, cmd.q, cmd.dq, cmd.tau = 1, float(q[i]), 0.0, 0.0
            if 15 <= i <= 28:
                cmd.kp, cmd.kd = (KP_WRIST, KD_WRIST) if i in WRIST_MOTORS else (KP_ARM, KD_ARM)
            else:
                cmd.kp, cmd.kd = KP_OTHER, KD_OTHER
        self._q_cmd = q[15:29].copy()
        self._q_target = self._q_cmd.copy()
        self.weight = 1.0
        self._pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self._pub.Init()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def enabled(self):
        return self._running

    def set_arm(self, side, q7):
        with self._lock:
            self._q_target[np.array(ARM_MOTORS[side]) - 15] = q7

    def commanded(self):
        with self._lock:
            return self._q_cmd.copy()

    def _loop(self):
        dt = 1.0 / ARM_RATE
        while self._running:
            tick = time.time()
            with self._lock:
                self._q_cmd += np.clip(self._q_target - self._q_cmd, -MAX_JOINT_SPEED * dt, MAX_JOINT_SPEED * dt)
                q_cmd, weight = self._q_cmd.copy(), self.weight
            for k in range(14):
                self._msg.motor_cmd[15 + k].q = float(q_cmd[k])
            self._msg.motor_cmd[WEIGHT_INDEX].q = float(weight)
            self._msg.crc = self._crc.Crc(self._msg)
            self._pub.Write(self._msg)
            time.sleep(max(0.0, dt - (time.time() - tick)))

    def release(self, seconds=3.0):
        """Ramp the weight 1 -> 0 while holding the last command, then stop publishing."""
        if not self._running:
            return
        t0 = time.time()
        while True:
            w = max(0.0, 1.0 - (time.time() - t0) / seconds)
            with self._lock:
                self.weight = w
            if w == 0.0:
                break
            time.sleep(0.01)
        time.sleep(0.1)
        self._running = False
        self._thread.join()


class Dex1Gripper:
    """rt/dex1/<side> reader/writer in motor units. Publishes nothing until the first command."""

    def __init__(self, side):
        self.side = side
        self._lock = threading.Lock()
        self._state = None
        self._target = None
        self._q_cmd = None
        self._sub = ChannelSubscriber(f"rt/dex1/{side}/state", MotorStates_)
        self._sub.Init(self._on_state, 10)
        self._pub = None
        self._running = False

    def _on_state(self, msg):
        with self._lock:
            self._state = (time.time(), msg.states[0].q, msg.states[0].tau_est)

    def read(self):
        """(motor q, tau_est, age) or None if the server is not publishing."""
        with self._lock:
            if self._state is None:
                return None
            stamp, q, tau = self._state
        return q, tau, time.time() - stamp

    def command(self, q_motor):
        state = self.read()
        if state is None or state[2] > 0.5:
            print(f"\n[{self.side} gripper] no state from dex1_1_gripper_server; command ignored")
            return
        with self._lock:
            if self._q_cmd is None:
                self._q_cmd = state[0]
            self._target = float(np.clip(q_motor, DEX1_CLOSED, DEX1_OPEN))
        if self._pub is None:
            self._pub = ChannelPublisher(f"rt/dex1/{self.side}/cmd", MotorCmds_)
            self._pub.Init()
            self._msg = MotorCmds_()
            self._msg.cmds = [unitree_go_msg_dds__MotorCmd_()]
            self._msg.cmds[0].kp, self._msg.cmds[0].kd = DEX1_KP, DEX1_KD
            self._running = True
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        dt = 1.0 / DEX1_RATE
        while self._running:
            tick = time.time()
            with self._lock:
                self._q_cmd += float(np.clip(self._target - self._q_cmd, -DEX1_SPEED * dt, DEX1_SPEED * dt))
                q = self._q_cmd
            self._msg.cmds[0].q = q
            self._pub.Write(self._msg)
            time.sleep(max(0.0, dt - (time.time() - tick)))

    def stop(self):
        """Stop publishing; dex1_1_gripper_server brakes the motor where it is."""
        self._running = False
