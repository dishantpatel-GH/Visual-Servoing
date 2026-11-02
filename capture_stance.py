"""READ-ONLY: capture the robot's settled stance for planning.

Method 1a says plan in the frame you are actually in, not a nominal one. This
records the measured joint angles and IMU attitude so cuRobo can lock the legs,
waist and left arm at the pose the robot is really holding, and so the executor
can anchor its pelvis estimate to the same stance.

Publishes nothing.

  python capture_stance.py [iface] [seconds]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as hg_LowState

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
OUT = Path(__file__).parent / "stance.json"


def main() -> None:
    iface = sys.argv[1] if len(sys.argv) > 1 else "eno1"
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    st = {"m": None}
    ChannelFactoryInitialize(0, iface)
    ChannelSubscriber("rt/lowstate", hg_LowState).Init(
        lambda m: st.__setitem__("m", m), 10)
    t0 = time.time()
    while st["m"] is None and time.time() - t0 < 5.0:
        time.sleep(0.02)
    if st["m"] is None:
        raise SystemExit(f"no rt/lowstate on {iface}")

    qs, rpys = [], []
    t0 = time.time()
    while time.time() - t0 < secs:
        m = st["m"]
        qs.append([m.motor_state[i].q for i in range(29)])
        rpys.append(list(m.imu_state.rpy))
        time.sleep(0.02)
    q = np.mean(qs, axis=0)          # average out sensor noise
    sd = np.std(qs, axis=0)
    rpy = np.mean(rpys, axis=0)

    print(f"averaged {len(qs)} samples over {secs:.0f}s")
    print(f"{'joint':30}{'q (rad)':>10}{'sd (mrad)':>11}")
    for n, v, s in zip(NAMES, q, sd):
        print(f"{n:30}{v:10.4f}{s*1000:11.3f}")
    print(f"\nIMU rpy (deg): {np.degrees(rpy).round(3).tolist()}")
    if sd.max() * 1000 > 5.0:
        print(f"WARNING: joint {NAMES[int(sd.argmax())]} moved "
              f"{sd.max()*1000:.1f} mrad during capture -- not settled")

    json.dump({"joint_names": NAMES,
               "q": q.tolist(),
               "q_sd": sd.tolist(),
               "imu_rpy": rpy.tolist(),
               "n_samples": len(qs)},
              open(OUT, "w"), indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
