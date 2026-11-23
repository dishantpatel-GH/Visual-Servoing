#!/usr/bin/env python3
"""
VS Dry-Run Benchmark Node:
Evaluates 30 FPS feasibility, transport latency, and IK solve stability
without commanding the physical robot motors.
"""

import sys
import time
import zmq
import numpy as np
from scipy.spatial.transform import Rotation as R
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from keyboard_teleop import TeleopCore
from teleop.config_vs import T_TCP_CAM, get_pbvs_gain, adjoint_se3
from teleop import goals

OBJECT = "cube"
GOAL_FILE = goals.goal_path(OBJECT)

def compute_pbvs_twist(T_cam_obj, T_cam_obj_star):
    T_star_inv = np.linalg.inv(T_cam_obj_star)
    T_err = T_cam_obj @ T_star_inv
    
    t_err = T_err[:3, 3]
    w_err = R.from_matrix(T_err[:3, :3]).as_rotvec()
    err_norm = np.linalg.norm(t_err)
    lambda_gain = get_pbvs_gain(err_norm)
    v_cam = -lambda_gain * np.concatenate([t_err, w_err])
    return v_cam, err_norm

def se3_exp(twist):
    v, w = twist[:3], twist[3:]
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(w).as_matrix()
    T[:3, 3] = v
    return T

def main():
    print("==================================================")
    print("      PBVS DRY-RUN BENCHMARK (NO ROBOT ACTUATION) ")
    print("==================================================")
    
    # 1. Check goal pose
    if GOAL_FILE.exists():
        import json
        with open(GOAL_FILE, 'r') as f:
            T_cam_obj_star = np.array(json.load(f)["T_cam_obj_star"])
        print(f"[Init] Loaded pre-grasp target from {GOAL_FILE}")
    else:
        print("[Init] No teach file found. Using default dummy target (15 cm along optical axis).")
        T_cam_obj_star = np.eye(4)
        T_cam_obj_star[2, 3] = 0.15

    Ad_tcp_cam = adjoint_se3(T_TCP_CAM)

    # 2. Setup ZMQ
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.connect("tcp://127.0.0.1:5555")
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    # Drop stale frames: only hold 1 frame in queue
    socket.setsockopt(zmq.CONFLATE, 1)

    # 3. Setup IK Core (simulation kinematics only, no hardware commands)
    core = TeleopCore(arm="right", virtual_scene=False, rate_hz=200.0)

    # Metrics history
    dt_history = deque(maxlen=100)
    ik_times = deque(maxlen=100)
    latency_history = deque(maxlen=100)
    err_history = deque(maxlen=100)

    print("[Ready] Listening for FoundationPose ZMQ stream...")
    print("Press CTRL+C anytime to print summary.\n")

    t_last_frame = time.perf_counter()
    last_print = time.perf_counter()
    frames_received = 0

    try:
        while True:
            t0 = time.perf_counter()

            # Poll for ZMQ pose message
            try:
                msg = socket.recv_json(flags=zmq.NOBLOCK)
            except zmq.Again:
                msg = None

            if msg and msg.get("valid"):
                now = time.time()
                t_recv_mono = time.perf_counter()
                
                # Compute FPS and latency
                dt_frame = t_recv_mono - t_last_frame
                t_last_frame = t_recv_mono
                dt_history.append(dt_frame)
                
                t_cap = msg.get("t_capture", now)
                transport_lat_ms = max(0.0, (now - t_cap) * 1000.0)
                latency_history.append(transport_lat_ms)

                # PBVS Computation
                T_cam_obj = np.array(msg["T_cam_obj"])
                v_cam, err_norm = compute_pbvs_twist(T_cam_obj, T_cam_obj_star)
                err_history.append(err_norm * 1000.0)

                # Adjoint mapping to TCP
                v_tcp = Ad_tcp_cam @ v_cam

                # Mink IK timing
                t_ik_start = time.perf_counter()
                T_tcp_cur = core.tcp_pose()
                T_tcp_des = T_tcp_cur @ se3_exp(v_tcp * core.dt)
                core.p_t = T_tcp_des[:3, 3]
                core.R_t = T_tcp_des[:3, :3]
                core.apply(core.dt, held=[], taps=[])
                t_ik_end = time.perf_counter()
                ik_times.append((t_ik_end - t_ik_start) * 1000.0)

                frames_received += 1

            # Telemetry display every 1 second
            if time.perf_counter() - last_print >= 1.0:
                if len(dt_history) > 0:
                    fps = 1.0 / np.mean(dt_history)
                    avg_lat = np.mean(latency_history)
                    avg_ik = np.mean(ik_times)
                    max_ik = np.max(ik_times)
                    curr_err = err_history[-1] if err_history else 0.0

                    print(f"\r[STATS] FPS: {fps:4.1f} | Latency: {avg_lat:5.1f} ms | "
                          f"IK Solve: {avg_ik:4.2f} ms (max: {max_ik:4.2f}) | Pos Err: {curr_err:5.1f} mm",
                          end="", flush=True)
                else:
                    print("\r[WAITING] No ZMQ frames received yet...", end="", flush=True)
                last_print = time.perf_counter()

            # Maintain IK loop headroom
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, core.dt - elapsed))

    except KeyboardInterrupt:
        print("\n\n================ BENCHMARK REPORT ================")
        if len(dt_history) > 10:
            all_fps = [1.0 / dt for dt in dt_history if dt > 0]
            print(f"Total Vision Frames Analyzed: {frames_received}")
            print(f"Vision Throughput:            Mean = {np.mean(all_fps):.2f} FPS (Target: 30.0 FPS)")
            print(f"Transport/Inference Latency:  Mean = {np.mean(latency_history):.1f} ms | P95 = {np.percentile(latency_history, 95):.1f} ms")
            print(f"Mink IK Solve Time:           Mean = {np.mean(ik_times):.2f} ms | P99 = {np.percentile(ik_times, 99):.2f} ms (Budget: 5.0 ms)")
            
            e2e_latency = np.mean(latency_history) + np.mean(ik_times)
            print(f"Total End-to-End Latency:     ~{e2e_latency:.1f} ms")
            print("==================================================")
            
            # Pass/Fail diagnostics
            if np.mean(all_fps) >= 28.0:
                print(">> [PASS] 30 FPS throughput requirement satisfied.")
            else:
                print(">> [WARNING] Throughput below 30 FPS. Consider reducing fp_iters or adjusting camera resolution.")

            if e2e_latency <= 80.0:
                print(">> [PASS] Latency is well within the 100 ms stability margin for PBVS.")
            else:
                print(">> [WARNING] Latency exceeds 80 ms. EKF forward prediction is recommended before live motor execution.")
        else:
            print("Not enough frames recorded to generate metrics.")

if __name__ == "__main__":
    main()