#!/usr/bin/env python3
import csv
import glob
import numpy as np
import cv2
from pathlib import Path

def main():
    csv_files = glob.glob("data/calibration/*.csv")
    if not csv_files:
        raise SystemExit("No CSV files found in data/calibration/")

    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []

    for file in csv_files:
        with open(file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Extract World -> TCP (Gripper to Base)
                R_g2b = np.array([
                    [float(row["r_g2b_11"]), float(row["r_g2b_12"]), float(row["r_g2b_13"])],
                    [float(row["r_g2b_21"]), float(row["r_g2b_22"]), float(row["r_g2b_23"])],
                    [float(row["r_g2b_31"]), float(row["r_g2b_32"]), float(row["r_g2b_33"])]
                ])
                t_g2b = np.array([[float(row["t_g2b_x"])], [float(row["t_g2b_y"])], [float(row["t_g2b_z"])]])
                
                # Extract Board -> Camera (Target to Cam)
                R_b2c = np.array([
                    [float(row["r_b2c_11"]), float(row["r_b2c_12"]), float(row["r_b2c_13"])],
                    [float(row["r_b2c_21"]), float(row["r_b2c_22"]), float(row["r_b2c_23"])],
                    [float(row["r_b2c_31"]), float(row["r_b2c_32"]), float(row["r_b2c_33"])]
                ])
                t_b2c = np.array([[float(row["t_b2c_x"])], [float(row["t_b2c_y"])], [float(row["t_b2c_z"])]])
                
                R_gripper2base.append(R_g2b)
                t_gripper2base.append(t_g2b)
                R_target2cam.append(R_b2c)
                t_target2cam.append(t_b2c)

    print(f"Loaded {len(R_gripper2base)} poses from {len(csv_files)} file(s).")

    # Solve Hand-Eye Calibration (Tsai-Lenz method)
    R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
        R_gripper2base, t_gripper2base, 
        R_target2cam, t_target2cam, 
        method=cv2.CALIB_HAND_EYE_TSAI
    )

    T_tcp_cam = np.eye(4)
    T_tcp_cam[:3, :3] = R_cam2gripper
    T_tcp_cam[:3, 3] = t_cam2gripper.flatten()

    print("\n--- Final Matrix (T_tcp_cam) ---")
    print(np.array2string(T_tcp_cam, separator=', ', precision=5, suppress_small=True))

    # Error evaluation: Since the board never moves, the calculated board-to-base transform should be identical across all poses.
    print("\n--- Error Evaluation (Base to Board variance) ---")
    board_positions = []
    for Rg2b, tg2b, Rt2c, tt2c in zip(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam):
        T_g2b = np.vstack((np.hstack((Rg2b, tg2b)), [0, 0, 0, 1]))
        T_t2c = np.vstack((np.hstack((Rt2c, tt2c)), [0, 0, 0, 1]))
        # T_base_board = T_base_gripper * T_gripper_cam * T_cam_board
        T_base_board = T_g2b @ T_tcp_cam @ T_t2c
        board_positions.append(T_base_board[:3, 3])
    
    board_positions = np.array(board_positions)
    mean_pos = np.mean(board_positions, axis=0)
    errors = np.linalg.norm(board_positions - mean_pos, axis=1) * 1000 # convert to mm
    
    print(f"Mean Error: {np.mean(errors):.2f} mm")
    print(f"Max Error:  {np.max(errors):.2f} mm")
    
    if np.mean(errors) > 5.0:
        print("[!] Warning: High variance detected. Your calibration poses lack rotational diversity or the board moved/flexed.")

if __name__ == "__main__":
    main()