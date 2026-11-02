#!/usr/bin/env python3
"""
Live FoundationPose ZMQ Client for RealSense (D405 / D435).
Includes automatic depth-scale calibration and manual/auto registration.
"""

import os
import sys
import argparse
import pickle
import time
import numpy as np
import cv2
import zmq

# Locate FoundationPose modules
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "third_party", "FoundationPose"))

import trimesh
from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
import nvdiffrast.torch as dr

# ==============================================================================
# Geometric Utilities
# ==============================================================================

def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T

def cube_symmetries():
    from itertools import permutations, product
    syms = []
    for perm in permutations(range(3)):
        for sign in product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for i, j in enumerate(perm):
                M[i, j] = sign[i]
            if abs(np.linalg.det(M) - 1.0) < 1e-6:
                syms.append(M)
    return syms

CUBE_SYMS = cube_symmetries()

def canonicalise_pose(T, T_ref, syms=CUBE_SYMS):
    if T_ref is None: return T
    best_R, best_tr = None, -np.inf
    for S in syms:
        R = T[:3, :3] @ S
        tr = np.trace(R @ T_ref[:3, :3].T)
        if tr > best_tr:
            best_tr = tr
            best_R = R
    return make_T(best_R, T[:3, 3])

def draw_projected_axes(img, K, T_co, scale=0.04, thickness=2):
    origin = T_co[:3, 3]
    R = T_co[:3, :3]
    pts_3d = np.vstack([origin,
                        origin + R[:, 0] * scale,
                        origin + R[:, 1] * scale,
                        origin + R[:, 2] * scale])
    pts_2d = K @ (pts_3d.T / pts_3d[:, 2])
    pts_2d = pts_2d[:2].T.astype(int)
    o, x, y, z = pts_2d[0], pts_2d[1], pts_2d[2], pts_2d[3]
    cv2.line(img, tuple(o), tuple(x), (0, 0, 255), thickness, cv2.LINE_AA)
    cv2.line(img, tuple(o), tuple(y), (0, 255, 0), thickness, cv2.LINE_AA)
    cv2.line(img, tuple(o), tuple(z), (255, 0, 0), thickness, cv2.LINE_AA)

def draw_3d_bounding_box(img, K, T_co, half=0.025, color=(0, 255, 255), thickness=2):
    corners = np.array([
        [-half, -half, -half], [+half, -half, -half],
        [+half, +half, -half], [-half, +half, -half],
        [-half, -half, +half], [+half, -half, +half],
        [+half, +half, +half], [-half, +half, +half],
    ])
    pts_cam = (T_co[:3, :3] @ corners.T + T_co[:3, 3:4]).T
    if np.any(pts_cam[:, 2] <= 0.01): return
    pts_2d = (K @ (pts_cam.T / pts_cam[:, 2]))[:2].T.astype(int)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for i, j in edges:
        cv2.line(img, tuple(pts_2d[i]), tuple(pts_2d[j]), color, thickness, cv2.LINE_AA)

def get_green_cube_mask(rgb):
    """Broadened HSV threshold covering green through cyan."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower_cyan_green = np.array([35, 40, 40])
    upper_cyan_green = np.array([98, 255, 255])
    mask = cv2.inRange(hsv, lower_cyan_green, upper_cyan_green)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

# ==============================================================================
# Main Loop
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh', type=str, default=f'{ROOT}/perception/assets/cube_50mm_green.ply')
    parser.add_argument('--server', type=str, default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5556)
    args = parser.parse_args()

    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.connect(f"tcp://{args.server}:{args.port}")
    socket.setsockopt_string(zmq.SUBSCRIBE, "")
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)

    print("[FoundationPose] Loading models...")
    mesh = trimesh.load(args.mesh)
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    estimator = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug=0,
        glctx=glctx
    )
    print("[FoundationPose] Ready.")

    T_co_prev = None
    is_registered = False
    cam_K = None
    registered_once = False

    print("\nControls:")
    print("  [SPACE] : Trigger registration on current mask")
    print("  [r]     : Reset tracking")
    print("  [q]     : Quit\n")

    try:
        while True:
            socks = dict(poller.poll(100))
            if socket not in socks:
                continue

            message = socket.recv()
            try:
                data = pickle.loads(message)
            except Exception:
                continue

            jpg_bytes = data.get('image')
            depth_raw = data.get('depth_raw')
            intrinsics = data.get('intrinsics')

            if jpg_bytes is None or depth_raw is None or intrinsics is None:
                continue

            # 1. Unpack RGB & crop out concatenated depth colormap
            np_img = np.frombuffer(jpg_bytes, dtype=np.uint8)
            bgr_full = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
            cam_w = depth_raw.shape[1]
            bgr = bgr_full[:, :cam_w]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            # 2. Fix Depth Scaling (Handle D405 vs D435 dynamically)
            depth_scale = float(intrinsics.get('depth_scale', 0.001))
            depth_m = depth_raw.astype(np.float32) * depth_scale

            # 3. Intrinsics matrix
            if cam_K is None:
                cam_K = np.array([
                    [intrinsics['fx'], 0.0, intrinsics['ppx']],
                    [0.0, intrinsics['fy'], intrinsics['ppy']],
                    [0.0, 0.0, 1.0]
                ])

            # 4. Generate mask
            mask = get_green_cube_mask(rgb)
            mask_px = int(np.sum(mask > 0))

            display_img = bgr.copy()

            # Handle Key Events
            key = cv2.waitKey(1) & 0xFF
            trigger_register = (key == ord(' '))

            if key in (27, ord('q')):
                break
            elif key == ord('r'):
                print("[Client] Resetting pose tracking.")
                is_registered = False
                registered_once = False

            # Auto-register trigger conditions:
            # - More than 1200 pixels
            # - Average depth within arm reach (< 0.8m)
            # - Has not registered yet, or user pressed SPACE
            if not is_registered:
                valid_depth = depth_m[(mask > 0) & (depth_m > 0.05)]
                median_d = np.median(valid_depth) if len(valid_depth) > 0 else 999.0

                can_auto_register = (not registered_once and mask_px > 1200 and median_d < 0.80)

                if trigger_register or can_auto_register:
                    print(f"[FoundationPose] Registering target (Pixels: {mask_px}, Median Depth: {median_d:.2f}m)...")
                    try:
                        T_co = estimator.register(
                            K=cam_K, rgb=rgb, depth=depth_m,
                            ob_mask=(mask > 0), iteration=5
                        )
                        T_co_prev = T_co
                        is_registered = True
                        registered_once = True
                    except Exception as e:
                        print(f"[FoundationPose] Registration failed: {e}")
                else:
                    status = f"Mask Pixels: {mask_px} (Depth: {median_d:.2f}m) | Press SPACE"
                    cv2.putText(display_img, status, (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            else:
                # Active Tracking
                T_co = estimator.track_one(rgb=rgb, depth=depth_m, K=cam_K, iteration=2)
                T_co = canonicalise_pose(T_co, T_co_prev)
                T_co_prev = T_co

                draw_3d_bounding_box(display_img, cam_K, T_co, half=0.025, color=(0, 255, 255), thickness=2)
                draw_projected_axes(display_img, cam_K, T_co, scale=0.04, thickness=2)

                dist_cm = np.linalg.norm(T_co[:3, 3]) * 100
                cv2.putText(display_img, f"Tracking | Dist: {dist_cm:.1f} cm", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Mask Thumbnail Picture-in-Picture (Top Right)
            mask_thumb = cv2.cvtColor(cv2.resize(mask, (160, 90)), cv2.COLOR_GRAY2BGR)
            display_img[10:100, -170:-10] = mask_thumb
            cv2.rectangle(display_img, (cam_w - 170, 10), (cam_w - 10, 100), (255, 255, 255), 1)

            cv2.imshow("FoundationPose Live Tracking", display_img)

    except KeyboardInterrupt:
        pass
    finally:
        socket.close()
        context.term()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()