#!/usr/bin/env python3
"""
Ultra-Low Latency ChArUco Tracker for RealSense D405.
Directly captures from RealSense via USB, extracts active intrinsics and distortion,
and estimates 6-DoF board pose (T_cam_board) for Hand-Eye Calibration.
"""

import time
import numpy as np
import cv2
import pyrealsense2 as rs

# ==============================================================================
# Board Configuration (Printed 13mm squares, 9.53mm markers)
# ==============================================================================
SQUARE_LENGTH_M = 0.013     # 13 mm
MARKER_LENGTH_M = 0.00953   # 9.53 mm
GRID_X = 7
GRID_Y = 5

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)

# Backward/Forward compatibility for OpenCV CharucoBoard API
board = cv2.aruco.CharucoBoard((GRID_X, GRID_Y), SQUARE_LENGTH_M, MARKER_LENGTH_M, dictionary)

# NEW for OpenCV 4.7+: Create a dedicated detector object
charuco_detector = cv2.aruco.CharucoDetector(board)

# ==============================================================================
# Pose Estimation Helper
# ==============================================================================
def detect_charuco_board(gray, cam_K, dist_coeffs):
    """
    Detects the ChArUco board using the OpenCV 4.7+ API.
    Returns (T_cam_board, charuco_corners, charuco_ids) or (None, None, None) on failure.
    """
    # 1. Detect the board directly using the new detector object
    charuco_corners, charuco_ids, marker_corners, marker_ids = charuco_detector.detectBoard(gray)

    # 2. Need at least 4 interpolated saddle points to solve PnP
    if charuco_ids is None or len(charuco_ids) < 4:
        return None, charuco_corners, charuco_ids

    # 3. Match the 2D image points to 3D object points defined by the board
    obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
    
    # 4. Solve pose using standard solvePnP
    success, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, cam_K, dist_coeffs)

    if not success:
        return None, charuco_corners, charuco_ids

    # 5. Convert to 4x4 matrix
    R, _ = cv2.Rodrigues(rvec)
    T_cam_board = np.eye(4, dtype=np.float64)
    T_cam_board[:3, :3] = R
    T_cam_board[:3, 3] = tvec.flatten()

    return T_cam_board, charuco_corners, charuco_ids

# ==============================================================================
# Main Pipeline
# ==============================================================================
def main():
    print("[Camera] Connecting to RealSense D405...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    print("[Camera] Connected successfully.")
    print("\nControls:")
    print("  'c' -> Capture and print current T_cam_board (for calibration)")
    print("  'q' or ESC -> Quit\n")

    capture_idx = 0

    try:
        while True:
            t_start = time.perf_counter()

            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)

            color_frame = aligned.get_color_frame()
            if not color_frame:
                continue

            # Dynamically pull camera matrix and distortion coefficients
            intr = color_frame.profile.as_video_stream_profile().get_intrinsics()
            cam_K = np.array([
                [intr.fx, 0.0, intr.ppx],
                [0.0, intr.fy, intr.ppy],
                [0.0, 0.0, 1.0]
            ], dtype=np.float64)
            dist_coeffs = np.array(intr.coeffs, dtype=np.float64)

            bgr = np.asanyarray(color_frame.get_data())
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            # Estimate Pose
            T_cam_board, charuco_corners, charuco_ids = detect_charuco_board(gray, cam_K, dist_coeffs)

            display_img = bgr.copy()
            fps = 1.0 / (time.perf_counter() - t_start)

            if T_cam_board is not None:
                # Draw interpolated corners
                cv2.aruco.drawDetectedCornersCharuco(display_img, charuco_corners, charuco_ids, (0, 255, 0))

                # Draw coordinate axes (length = 40 mm)
                rvec, _ = cv2.Rodrigues(T_cam_board[:3, :3])
                tvec = T_cam_board[:3, 3]
                cv2.drawFrameAxes(display_img, cam_K, dist_coeffs, rvec, tvec, length=0.04, thickness=2)

                dist_cm = np.linalg.norm(tvec) * 100.0
                cv2.putText(display_img, f"FPS: {fps:.1f} | Dist: {dist_cm:.1f} cm | Corners: {len(charuco_ids)}",
                            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            else:
                cv2.putText(display_img, f"FPS: {fps:.1f} | Searching for ChArUco board...",
                            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)

            cv2.imshow("RealSense D405 ChArUco Tracker", display_img)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord('q')):
                break
            elif key == ord('c'):
                if T_cam_board is not None:
                    capture_idx += 1
                    print(f"\n--- [CAPTURE #{capture_idx}] ---")
                    print("T_cam_board (4x4):")
                    print(np.array2string(T_cam_board, precision=6, suppress_small=True))
                    print("R_board2cam (3x3):")
                    print(np.array2string(T_cam_board[:3, :3], precision=6, suppress_small=True))
                    print("t_board2cam (3x1):")
                    print(np.array2string(T_cam_board[:3, 3:], precision=6, suppress_small=True))
                else:
                    print("\n[!] Cannot capture: Board not visible or insufficient corners.")

    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()