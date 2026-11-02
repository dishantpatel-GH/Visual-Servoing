#!/usr/bin/env python3
"""
Live TCP Tracker for G1 + Dex1-1 (Standing Policy).
Fuses IMU + Leg FK for pelvis drift, and Arm FK for the hand TCP.
"""

import sys
import time
import json
import numpy as np
from pathlib import Path

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as hg_LowState

# Import the existing modules you provided
from base_estimator import BaseEstimator
from chain import ChainFK

# Update this path to where you saved the Dex1-1 URDF
URDF_PATH = "assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf"
STANCE_FILE = "stance.json"

# The standard 29-DoF body joints matching rt/lowstate indices 0..28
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
    iface = sys.argv[1] if len(sys.argv) > 1 else "eno1"
    
    # 1. Load the settled stance anchor
    if not Path(STANCE_FILE).exists():
        raise SystemExit(f"Missing {STANCE_FILE}. Run capture_stance.py first.")
    
    with open(STANCE_FILE, "r") as f:
        stance = json.load(f)
    anchor_q12 = stance["q"][:12]
    anchor_rpy = stance["imu_rpy"]
    
    # 2. Initialize estimators
    # BaseEstimator handles the world -> pelvis drift
    est = BaseEstimator(urdf=URDF_PATH, freeze_yaw=True)
    est.set_anchor(anchor_q12, anchor_rpy)
    
    # ChainFK handles pelvis -> TCP kinematics
    # Targeting the new Dex1-1 base link, with an offset to the fingertips
    ch = ChainFK(tool_link="right_dex1_base_link", base_link="pelvis", urdf=URDF_PATH)
    ch.set_tool_offset([0.1035, 0.0, 0.0]) 
    
    # 3. Setup Unitree DDS Subscription
    st = {"m": None}
    ChannelFactoryInitialize(0, iface)
    ChannelSubscriber("rt/lowstate", hg_LowState).Init(lambda m: st.__setitem__("m", m), 10)
    
    print("Waiting for rt/lowstate...")
    t0 = time.time()
    while st["m"] is None and time.time() - t0 < 5.0:
        time.sleep(0.02)
    if st["m"] is None:
        raise SystemExit(f"No rt/lowstate on {iface}")

    print("\n--- Live TCP Tracking Started ---")
    print("Tracking: world -> pelvis -> right_dex1_base_link -> fingertips")
    
    try:
        while True:
            m = st["m"]
            
            # Extract current state
            q_all = [m.motor_state[i].q for i in range(29)]
            q12 = q_all[:12]
            rpy = m.imu_state.rpy
            
            # Map full joint array to a dictionary for ChainFK
            q_dict = dict(zip(NAMES, q_all))
            
            # Step A: Compute World -> Pelvis drift
            p_pelvis_world, R_pelvis_world = est.estimate(q12, rpy)
            
            # Step B: Compute Pelvis -> TCP local kinematics
            p_tcp_pelvis, R_tcp_pelvis = ch.forward(q_dict)
            
            # Step C: Compose into final World -> TCP pose
            p_tcp_world = p_pelvis_world + (R_pelvis_world @ p_tcp_pelvis)
            R_tcp_world = R_pelvis_world @ R_tcp_pelvis
            
            # Convert rotation matrix to Euler for readable printing
            # (assuming ZYX / roll-pitch-yaw order)
            sy = np.sqrt(R_tcp_world[0,0]*R_tcp_world[0,0] + R_tcp_world[1,0]*R_tcp_world[1,0])
            singular = sy < 1e-6
            if not singular:
                roll = np.arctan2(R_tcp_world[2,1], R_tcp_world[2,2])
                pitch = np.arctan2(-R_tcp_world[2,0], sy)
                yaw = np.arctan2(R_tcp_world[1,0], R_tcp_world[0,0])
            else:
                roll = np.arctan2(-R_tcp_world[1,2], R_tcp_world[1,1])
                pitch = np.arctan2(-R_tcp_world[2,0], sy)
                yaw = 0
                
            euler_deg = np.degrees([roll, pitch, yaw])
            
            print(f"\rTCP World XYZ (m): [{p_tcp_world[0]:+5.3f}, {p_tcp_world[1]:+5.3f}, {p_tcp_world[2]:+5.3f}] | "
                  f"RPY (deg): [{euler_deg[0]:+6.1f}, {euler_deg[1]:+6.1f}, {euler_deg[2]:+6.1f}]", end="")
            
            time.sleep(0.02) # ~50 Hz loop

    except KeyboardInterrupt:
        print("\nStopped.")

if __name__ == "__main__":
    main()