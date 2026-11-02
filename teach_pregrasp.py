#!/usr/bin/env python3
import zmq
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from pathlib import Path

GOAL_FILE = Path("data/teach/pregrasp_goal.json")
NUM_SAMPLES = 30

def average_poses(T_list):
    # Mean translation
    t_mean = np.mean([T[:3, 3] for T in T_list], axis=0)
    
    # Average rotation via quaternions
    quats = [R.from_matrix(T[:3, :3]).as_quat() for T in T_list]
    # Handle quaternion sign ambiguity
    for i in range(1, len(quats)):
        if np.dot(quats[0], quats[i]) < 0:
            quats[i] = -quats[i]
    q_mean = np.mean(quats, axis=0)
    q_mean /= np.linalg.norm(q_mean)
    
    T_avg = np.eye(4)
    T_avg[:3, :3] = R.from_quat(q_mean).as_matrix()
    T_avg[:3, 3] = t_mean
    return T_avg

def main():
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.connect("tcp://127.0.0.1:5555")
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    socket.setsockopt(zmq.CONFLATE, 1)

    print("[Teach] Listening for FoundationPose ZMQ stream...")
    print("Press 'r' to average 30 frames and record stable pre-grasp pose.\n")
    
    latest_T_co = None

    while True:
        try:
            msg = socket.recv_json(flags=zmq.NOBLOCK)
            if msg.get("valid"):
                latest_T_co = np.array(msg["T_cam_obj"])
        except zmq.Again:
            pass

        disp = np.zeros((200, 420, 3), dtype=np.uint8)
        if latest_T_co is not None:
            cv2.putText(disp, "Target Visible. Press 'r'", (20, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(disp, "Waiting for pose...", (20, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        cv2.imshow("Teach Pre-Grasp", disp)
        key = cv2.waitKey(10) & 0xFF

        if key in (27, ord('q')):
            break
        elif key == ord('r') and latest_T_co is not None:
            print(f"Collecting {NUM_SAMPLES} frames for averaging...")
            samples = []
            while len(samples) < NUM_SAMPLES:
                try:
                    msg = socket.recv_json()
                    if msg.get("valid"):
                        samples.append(np.array(msg["T_cam_obj"]))
                except Exception:
                    pass

            T_avg = average_poses(samples)
            GOAL_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(GOAL_FILE, 'w') as f:
                json.dump({"T_cam_obj_star": T_avg.tolist()}, f, indent=4)
                
            t_mm = T_avg[:3, 3] * 1000.0
            print(f"\n[SUCCESS] Averaged goal saved to {GOAL_FILE}")
            print(f"Stable object position in camera frame: [{t_mm[0]:.1f}, {t_mm[1]:.1f}, {t_mm[2]:.1f}] mm")
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()