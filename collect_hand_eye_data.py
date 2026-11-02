#!/usr/bin/env python3
"""
Standalone Hand-Eye Calibration Data Collector.
Runs in a separate terminal. Subscribes to rt/lowstate to get the live TCP pose
and polls the RealSense D405 to get the ChArUco pose.
Press 'r' in the camera window to record a synchronized pose pair to CSV.
"""

import sys
import time
import json
import csv
import datetime
from pathlib import Path

import numpy as np
import cv2
import pyrealsense2 as rs

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as hg_LowState

from base_estimator import BaseEstimator
from chain import ChainFK

# ==============================================================================
# Configuration
# ==============================================================================
URDF_PATH = "assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf"
STANCE_FILE = "stance.json"
OUT_DIR = Path("data/calibration")

# ChArUco Board physical printed sizes
SQUARE_LENGTH_M = 0.013     # 13 mm
MARKER_LENGTH_M = 0.00953   # 9.53 mm
GRID_X, GRID_Y = 7, 5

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
    
    # 1. Initialize Robot Kinematics (TCP Tracking)
    if not Path(STANCE_FILE).exists():
        raise SystemExit(f"Missing {STANCE_FILE}. Run capture_stance.py first.")
    
    with open(STANCE_FILE, "r") as f:
        stance = json.load(f)
    anchor_q12 = stance["q"][:12]
    anchor_rpy = stance["imu_rpy"]
    
    # World -> Pelvis (absorbs robot sway)
    est = BaseEstimator(urdf=URDF_PATH, freeze_yaw=True)
    est.set_anchor(anchor_q12, anchor_rpy)
    
    # Pelvis -> TCP (using your validated Dex1-1 offset)
    ch = ChainFK(tool_link="right_dex1_base_link", base_link="pelvis", urdf=URDF_PATH)
    ch.set_tool_offset([0.1035, 0.0, 0.0]) 
    
    # Subscribe to robot state
    st = {"m": None}
    ChannelFactoryInitialize(0, iface)
    ChannelSubscriber("rt/lowstate", hg_LowState).Init(lambda m: st.__setitem__("m", m), 10)
    
    print("[Robot] Waiting for rt/lowstate...")
    t0 = time.time()
    while st["m"] is None and time.time() - t0 < 5.0:
        time.sleep(0.02)
    if st["m"] is None:
        raise SystemExit(f"No rt/lowstate on {iface}")

    # 2. Initialize Camera and ChArUco
    print("[Camera] Starting RealSense pipeline...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    pipeline.start(config)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((GRID_X, GRID_Y), SQUARE_LENGTH_M, MARKER_LENGTH_M, dictionary)
    charuco_detector = cv2.aruco.CharucoDetector(board)

    # 3. Prepare CSV
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_filename = OUT_DIR / f"hand_eye_calib_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "pose_id", 
            "r_g2b_11", "r_g2b_12", "r_g2b_13", "r_g2b_21", "r_g2b_22", "r_g2b_23", "r_g2b_31", "r_g2b_32", "r_g2b_33",
            "t_g2b_x", "t_g2b_y", "t_g2b_z",
            "r_b2c_11", "r_b2c_12", "r_b2c_13", "r_b2c_21", "r_b2c_22", "r_b2c_23", "r_b2c_31", "r_b2c_32", "r_b2c_33",
            "t_b2c_x", "t_b2c_y", "t_b2c_z"
        ])
    
    print("\n--- Hand-Eye Collector Ready ---")
    print(f"Saving to: {csv_filename}")
    print("Click on the video window and press 'r' to record a pose.")
    print("Press 'q' or ESC to quit.\n")
    
    n_recorded = 0
    
    try:
        while True:
            # Poll camera
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            bgr = np.asanyarray(color_frame.get_data())
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            intr = color_frame.profile.as_video_stream_profile().get_intrinsics()
            cam_K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
            dist_coeffs = np.array(intr.coeffs, dtype=np.float64)

            # Detect Board
            charuco_corners, charuco_ids, _, _ = charuco_detector.detectBoard(gray)
            
            # Draw UI
            disp = bgr.copy()
            board_visible = False
            rvec, tvec = None, None
            
            if charuco_ids is not None and len(charuco_ids) >= 4:
                obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
                success, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, cam_K, dist_coeffs)
                if success:
                    board_visible = True
                    cv2.aruco.drawDetectedCornersCharuco(disp, charuco_corners, charuco_ids, (0, 255, 0))
                    cv2.drawFrameAxes(disp, cam_K, dist_coeffs, rvec, tvec, length=0.05, thickness=2)
                    cv2.putText(disp, "Board Locked - Ready to Record", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if not board_visible:
                cv2.putText(disp, "Searching for Board...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

            cv2.imshow("Hand-Eye Collector", disp)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord('q')):
                break
            
            # Record Data
            elif key == ord('r'):
                if not board_visible:
                    print("[!] Cannot record: ChArUco board not fully visible.")
                    continue
                
                # 1. Get current robot state
                m = st["m"]
                q_all = [m.motor_state[i].q for i in range(29)]
                q12 = q_all[:12]
                rpy = m.imu_state.rpy
                q_dict = dict(zip(NAMES, q_all))
                
                # 2. Compute true World -> TCP pose
                p_pelvis_world, R_pelvis_world = est.estimate(q12, rpy)
                p_tcp_pelvis, R_tcp_pelvis = ch.forward(q_dict)
                p_tcp_world = p_pelvis_world + (R_pelvis_world @ p_tcp_pelvis)
                R_tcp_world = R_pelvis_world @ R_tcp_pelvis
                
                # 3. Format matrices for CSV
                R_cam_board, _ = cv2.Rodrigues(rvec)
                
                # Save
                n_recorded += 1
                with open(csv_filename, 'a', newline='') as f:
                    writer = csv.writer(f)
                    row = [n_recorded] + \
                          R_tcp_world.flatten().tolist() + p_tcp_world.flatten().tolist() + \
                          R_cam_board.flatten().tolist() + tvec.flatten().tolist()
                    writer.writerow(row)
                
                dist_mm = np.linalg.norm(tvec) * 1000
                print(f"[Recorded #{n_recorded}] TCP Z: {p_tcp_world[2]:.3f} m | Board Dist: {dist_mm:.1f} mm")

    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print(f"\nFinished. {n_recorded} poses saved to {csv_filename}")

if __name__ == "__main__":
    main()