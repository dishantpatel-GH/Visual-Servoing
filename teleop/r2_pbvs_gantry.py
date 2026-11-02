#!/usr/bin/env python3
"""
R2: PBVS to Pre-Grasp (Debug Mode, Gantry)
Executes Visual Servoing to drive the arm to a taught pre-grasp pose.
Uses an EMA filter, strict velocity capping, and a frozen kinematic base.
"""

import sys
import time
import json
import zmq
import numpy as np
from scipy.spatial.transform import Rotation as R
from pathlib import Path
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

# Import the robust wrappers perfected in keyboard_teleop
from keyboard_teleop import TeleopCore, UnifiedBody, release_mode
from config_vs import T_TCP_CAM, get_pbvs_gain, adjoint_se3

GOAL_FILE = Path("/home/dishant/Documents/Mujoco_VS/data/teach/pregrasp_goal.json")
EMA_ALPHA = 0.35  
CONVERGENCE_THRESHOLD = 0.005  # 5 mm

# SAFETY LIMITS (From REAL_ROBOT_PLAN.md Phase P7)
V_MAX = 0.05  # m/s (5 cm/s)
W_MAX = 0.3   # rad/s

def load_goal():
    if not GOAL_FILE.exists():
        sys.exit(f"Goal file {GOAL_FILE} not found. Run teach_pregrasp.py first.")
    with open(GOAL_FILE, 'r') as f:
        data = json.load(f)
    return np.array(data["T_cam_obj_star"])

def compute_pbvs_twist(T_cam_obj, T_cam_obj_star):
    T_star_inv = np.linalg.inv(T_cam_obj_star)
    T_err = T_cam_obj @ T_star_inv
    
    t_err = T_err[:3, 3]
    w_err = R.from_matrix(T_err[:3, :3]).as_rotvec()
    
    err_norm = np.linalg.norm(t_err)
    lambda_gain = get_pbvs_gain(err_norm)
    
    # Raw twist
    v_cam_raw = -lambda_gain * np.concatenate([t_err, w_err])
    
    # SAFETY CLAMPING: Separate linear and angular velocity clamping
    v_lin = v_cam_raw[:3]
    v_ang = v_cam_raw[3:]
    
    if np.linalg.norm(v_lin) > V_MAX:
        v_lin = v_lin * (V_MAX / np.linalg.norm(v_lin))
    if np.linalg.norm(v_ang) > W_MAX:
        v_ang = v_ang * (W_MAX / np.linalg.norm(v_ang))
        
    v_cam_clamped = np.concatenate([v_lin, v_ang])
    return v_cam_clamped, err_norm

def se3_exp(twist):
    v, w = twist[:3], twist[3:]
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(w).as_matrix()
    T[:3, 3] = v
    return T

def main():
    print("--- R2: PBVS to Pre-Grasp (Debug Mode, Gantry) ---")
    
    T_cam_obj_star = load_goal()
    Ad_tcp_cam = adjoint_se3(T_TCP_CAM)
    
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.connect("tcp://127.0.0.1:5555")
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.setsockopt(zmq.CONFLATE, 1)  
    
    network_iface = sys.argv[1] if len(sys.argv) > 1 else "eno1"
    ChannelFactoryInitialize(0, network_iface)
    
    # 1. Kick active motion services
    release_mode()
    
    # 2. Initialize Hardware Wrapper
    body = UnifiedBody(mode="debug")
    time.sleep(0.3)
    
    q_cur, mode_machine = body.read()
    if q_cur is None:
        sys.exit("[net] ERROR no rt/lowstate. Aborting.")
        
    body.cmd.mode_machine = mode_machine
    q_hold = q_cur.copy()
    
    # 3. Initialize IK Core
    core = TeleopCore(arm="right", virtual_scene=False, rate_hz=200.0)
    # NOTE: We set the body joints ONCE here. We will NOT update them in the loop.
    # This prevents torso encoder noise from causing the IK solver to vibrate the arm.
    core.set_body_joints(q_cur, include_arm=True)
    core.reset_posture()
    core.anchor()

    V_cam_cmd = np.zeros(6)
    T_filtered = None
    
    print("\nVisual Servo Active. Press CTRL+C to stop.")
    
    try:
        while True:
            t0 = time.perf_counter()
            
            # Read state just as a watchdog to ensure DDS is alive
            q_watchdog, age = body.read(timeout=1.0)
            if q_watchdog is None:
                print("\nrt/lowstate lost; stopping.")
                break

            # 4. Vision & Filtering
            try:
                msg = socket.recv_json(flags=zmq.NOBLOCK)
                if msg.get("valid"):
                    T_raw = np.array(msg["T_cam_obj"])
                    
                    if T_filtered is None:
                        T_filtered = T_raw
                    else:
                        T_filtered[:3, 3] = EMA_ALPHA * T_raw[:3, 3] + (1.0 - EMA_ALPHA) * T_filtered[:3, 3]
                        
                        q_raw = R.from_matrix(T_raw[:3, :3]).as_quat()
                        q_prev = R.from_matrix(T_filtered[:3, :3]).as_quat()
                        if np.dot(q_raw, q_prev) < 0:
                            q_raw = -q_raw
                        q_smooth = (1.0 - EMA_ALPHA) * q_prev + EMA_ALPHA * q_raw
                        q_smooth /= np.linalg.norm(q_smooth)
                        T_filtered[:3, :3] = R.from_quat(q_smooth).as_matrix()

                    # Compute clamped twist
                    V_cam_cmd, err_m = compute_pbvs_twist(T_filtered, T_cam_obj_star)
                    
                    print(f"\rPos Error: {err_m*1000.0:5.1f} mm | Twist v: {np.linalg.norm(V_cam_cmd[:3]):.3f} m/s", end="")
                    
                    if err_m < CONVERGENCE_THRESHOLD:
                        print(f"\n[SUCCESS] Converged to pre-grasp (< {CONVERGENCE_THRESHOLD*1000} mm)!")
                        # Zero out command to stop firmly
                        V_cam_cmd = np.zeros(6)
                        break
            except zmq.Again:
                # If vision frame drops, slowly decay the twist so it doesn't coast blindly at speed
                V_cam_cmd *= 0.90 

            # 5. Mapping & IK
            V_tcp_cmd = Ad_tcp_cam @ V_cam_cmd
            T_tcp_current = core.tcp_pose()
            T_tcp_des = T_tcp_current @ se3_exp(V_tcp_cmd * core.dt)
            
            core.p_t = T_tcp_des[:3, 3]
            core.R_t = T_tcp_des[:3, :3]
            core.apply(core.dt, held=[], taps=[])
            
            # 6. Send to Robot
            idx = 22 if core.arm == "right" else 15
            q_hold[idx:idx+7] = core.arm_q()
            body.send(q_hold)
            
            time.sleep(max(0.0, core.dt - (time.perf_counter() - t0)))
            
    except KeyboardInterrupt:
        print("\nStopping via operator interrupt...")
    finally:
        print("\nReleasing arm...")

if __name__ == "__main__":
    main()