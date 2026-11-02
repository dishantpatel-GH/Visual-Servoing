"""Pelvis pose on the real G1 from IMU + leg FK -- method 1's hardware source.

There is no ground-truth pelvis position on hardware. The substitute METHODS
section 13 specifies is: orientation from the IMU, position from leg FK off a
planted foot. If a foot is planted its world position is fixed, leg FK gives
that foot in the PELVIS frame, and the IMU gives pelvis orientation, so

    p_pelvis_world = p_foot_world_anchor - R_pelvis @ p_foot_pelvis

Both feet are used and averaged so the estimate does not jump when load shifts.

Assumptions, and how each fails:
  * no foot slip      -- slip integrates directly into position error
  * feet stay planted -- true for this standing task
  * IMU yaw drifts    -- slow; small over a ~30 s trial but not zero
So this is trustworthy for RELATIVE motion within a trial, which is what
method 1 and the drift log need, not for absolute position.

FK comes from the SAME URDF cuRobo plans with, so the executor and the planner
cannot disagree about the robot.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yourdfpy

URDF = Path("/home/dishant/g1_ws/cumotion/curobo/curobo/content/assets/robot/g1/"
            "g1_29dof_with_hand_rev_1_0.urdf")

# rt/lowstate indices 0..11 in order
LEG_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
PELVIS = "pelvis"


def rpy_to_R(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p),
                              np.sin(p), np.cos(y), np.sin(y))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])


class Kin:
    """URDF forward kinematics, pelvis-rooted."""

    def __init__(self, urdf=URDF):
        self.urdf = yourdfpy.URDF.load(str(urdf), load_meshes=False,
                                       build_scene_graph=True)
        self.cfg = {j: 0.0 for j in self.urdf.actuated_joint_names}

    def set(self, names, values):
        for n, v in zip(names, values):
            self.cfg[n] = float(v)

    def T(self, link, base=PELVIS):
        self.urdf.update_cfg(self.cfg)
        return self.urdf.get_transform(link, base)

    def pos(self, link, base=PELVIS):
        return self.T(link, base)[:3, 3]


class BaseEstimator:
    """
    freeze_yaw: roll and pitch come from the IMU and are trustworthy because
    they are gravity-referenced -- the accelerometer corrects them. Yaw has no
    absolute reference on this robot: it is integrated gyro and drifts without
    bound (measured: 16 deg over one session, while the operator confirmed the
    feet never left the ground). Feeding that drift into the tracker rotates
    the target about the vertical -- roughly reach x drift, so 0.1 rad at a
    0.45 m reach is 45 mm. For a robot standing planted, holding yaw at its
    anchor value is strictly better than believing the gyro.

    Turn it off for a task where the robot genuinely does turn.
    """

    def __init__(self, urdf=URDF, freeze_yaw=True):
        self.kin = Kin(urdf)
        self.anchors = None
        self.freeze_yaw = freeze_yaw
        self.yaw0 = None

    def feet_in_pelvis(self, q12):
        self.kin.set(LEG_JOINTS, q12)
        return [self.kin.pos(f) for f in FEET]

    def _R(self, rpy):
        if self.freeze_yaw and self.yaw0 is not None:
            rpy = (rpy[0], rpy[1], self.yaw0)
        return rpy_to_R(rpy)

    def set_anchor(self, q12, rpy):
        self.yaw0 = float(rpy[2])
        R = self._R(rpy)
        self.anchors = [R @ f for f in self.feet_in_pelvis(q12)]
        return self

    def estimate(self, q12, rpy, foot_w=(0.5, 0.5)):
        R = self._R(rpy)
        feet = self.feet_in_pelvis(q12)
        w = np.asarray(foot_w, float)
        w = w / max(w.sum(), 1e-9)
        pos = sum(wi * (a - R @ f) for wi, a, f in zip(w, self.anchors, feet))
        return pos, R


if __name__ == "__main__":
    import time
    from unitree_sdk2py.core.channel import (ChannelFactoryInitialize,
                                             ChannelSubscriber)
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as hg_LowState

    iface = sys.argv[1] if len(sys.argv) > 1 else "eno1"
    dur = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    st = {"m": None}
    ChannelFactoryInitialize(0, iface)
    ChannelSubscriber("rt/lowstate", hg_LowState).Init(
        lambda m: st.__setitem__("m", m), 10)
    t0 = time.time()
    while st["m"] is None and time.time() - t0 < 5.0:
        time.sleep(0.02)
    if st["m"] is None:
        raise SystemExit(f"no rt/lowstate on {iface}")

    est = BaseEstimator()
    q = lambda: np.array([st["m"].motor_state[i].q for i in range(12)])
    rpy = lambda: np.array(st["m"].imu_state.rpy)
    est.set_anchor(q(), rpy())
    print(f"anchored (URDF FK, no mujoco). watching {dur:.0f}s, robot standing still")
    tr = []
    t0 = time.time()
    while time.time() - t0 < dur:
        p, _ = est.estimate(q(), rpy())
        tr.append(p)
        time.sleep(0.02)
    tr = np.array(tr) * 1000
    print(f"  samples {len(tr)}   rate {len(tr)/dur:.0f} Hz")
    for k, ax in enumerate("xyz"):
        print(f"  {ax}  {tr[:,k].mean():+7.2f} +/- {tr[:,k].std():5.2f} mm  "
              f"range {tr[:,k].max()-tr[:,k].min():5.2f}")
    print(f"  |drift| from anchor at end: {np.linalg.norm(tr[-1]):.2f} mm")
