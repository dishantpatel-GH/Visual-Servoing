#!/usr/bin/env python3
"""
read_joint_state.py -- the robot's current joint angles, to a JSON file.

READ ONLY. It opens a DDS subscriber on rt/lowstate and nothing else: no
publisher is constructed, no command topic is touched, no authority is
asserted. Running it cannot move the robot.

    ~/miniforge3/envs/tv/bin/python robot/read_joint_state.py
    ~/miniforge3/envs/tv/bin/python robot/read_joint_state.py --iface eno1 --samples 50

Writes data/poses/joint_state.json:
    q            {joint_name: radians} for all 29 motors, averaged
    q29          the same, as a list in motor order
    spread_deg   max-min over the samples, per joint -- if the robot is being
                 held by a controller this is the tremor, and a large value
                 means the pose is not actually static
    mode_machine the robot's reported mode

The 29 motors do not include the Dex1 grippers, which are on their own
service; joints the planner knows about but this file does not are left to
the caller to fill in.
"""

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Not data/poses/: that directory is root-owned on this machine, because the
# FoundationPose head-cam run was launched under sudo. Nothing here needs root.
DEFAULT_OUT = os.path.join(ROOT, "data", "real_scene", "joint_state.json")

NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iface", default="eno1", help="DDS network interface")
    p.add_argument("--samples", type=int, default=30,
                   help="how many lowstate messages to average")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--timeout", type=float, default=5.0)
    args = p.parse_args()

    from unitree_sdk2py.core.channel import (ChannelFactoryInitialize,
                                             ChannelSubscriber)
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    ChannelFactoryInitialize(0, args.iface)

    box = {"st": None}
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(lambda m: box.__setitem__("st", m), 10)

    t0 = time.time()
    while box["st"] is None and time.time() - t0 < args.timeout:
        time.sleep(0.02)
    if box["st"] is None:
        sys.exit("no rt/lowstate in %.0f s on %s -- is the robot up and is "
                 "this the right interface?" % (args.timeout, args.iface))

    rows = []
    while len(rows) < args.samples:
        st = box["st"]
        rows.append([st.motor_state[i].q for i in range(29)])
        time.sleep(0.02)
    Q = np.asarray(rows, float)
    q = Q.mean(axis=0)
    spread = np.degrees(Q.max(axis=0) - Q.min(axis=0))

    out = dict(
        q={n: float(v) for n, v in zip(NAMES, q)},
        q29=[float(v) for v in q],
        names=NAMES,
        spread_deg={n: round(float(v), 4) for n, v in zip(NAMES, spread)},
        max_spread_deg=round(float(spread.max()), 4),
        mode_machine=int(box["st"].mode_machine),
        samples=int(len(rows)),
        iface=args.iface,
        created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        source="robot/read_joint_state.py (read-only)",
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print("mode_machine %d, %d samples, worst joint tremor %.3f deg"
          % (out["mode_machine"], out["samples"], out["max_spread_deg"]))
    print("right arm (deg): " + "  ".join(
        "%s %+.1f" % (n.replace("right_", "").replace("_joint", ""),
                      np.degrees(out["q"][n]))
        for n in NAMES if n.startswith("right_") and "hip" not in n
        and "knee" not in n and "ankle" not in n))
    print("written: %s" % args.out)


if __name__ == "__main__":
    main()
