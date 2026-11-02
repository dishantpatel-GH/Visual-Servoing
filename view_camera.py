#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import yourdfpy
import trimesh

URDF_PATH = "assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf"
GOAL_FILE = Path("data/teach/pregrasp_goal.json")
OFFSET_X = 0.1035  # TCP offset from URDF base link

# Result from solve_hand_eye.py
T_tcp_cam = np.array([
    [-0.00807, -0.50079,  0.86553, -0.04725],
    [-0.99818,  0.05570,  0.02292,  0.00778],
    [-0.05969, -0.86378, -0.50033,  0.05644],
    [ 0.00000,  0.00000,  0.00000,  1.00000]
])

def main():
    print(f"Loading {URDF_PATH}...")
    urdf = yourdfpy.URDF.load(URDF_PATH, build_scene_graph=True)

    # 1. Base transform in URDF scene
    T_base = urdf.get_transform("right_dex1_base_link")

    # 2. Compute TCP pose
    T_offset = np.eye(4)
    T_offset[0, 3] = OFFSET_X
    T_tcp = T_base @ T_offset

    # 3. Compute Camera Pose
    T_cam = T_tcp @ T_tcp_cam

    # 4. Load the real measured object pose from the teach file
    if not GOAL_FILE.exists():
        raise SystemExit(f"Missing {GOAL_FILE}. Run teach_pregrasp.py first.")

    with open(GOAL_FILE, "r") as f:
        data = json.load(f)
    T_cam_obj_star = np.array(data["T_cam_obj_star"])

    # 5. Transform object from camera frame into the URDF world frame
    T_obj_world = T_cam @ T_cam_obj_star

    # Print relative displacement between measured object center and TCP
    T_tcp_obj = np.linalg.inv(T_tcp) @ T_obj_world
    pos_diff_mm = T_tcp_obj[:3, 3] * 1000.0
    print(f"\n[Measurement Check]")
    print(f"Object center relative to TCP frame: [{pos_diff_mm[0]:.1f}, {pos_diff_mm[1]:.1f}, {pos_diff_mm[2]:.1f}] mm")

    # 6. Create coordinate frames
    # TCP marker: Small triad at idealized pinch point
    tcp_marker = trimesh.creation.axis(
        origin_size=0.006, axis_length=0.06, axis_radius=0.002, transform=T_tcp
    )

    # Camera marker: Larger triad (Blue = optical forward, Red = right, Green = down)
    cam_marker = trimesh.creation.axis(
        origin_size=0.008, axis_length=0.08, axis_radius=0.003, transform=T_cam
    )

    # Object marker: Triad at the detected object center
    obj_marker = trimesh.creation.axis(
        origin_size=0.005, axis_length=0.04, axis_radius=0.002, transform=T_obj_world
    )

    # 7. Create the 49x49x49 mm object (Cube) at the detected pose
    cube = trimesh.creation.box(extents=[0.049, 0.049, 0.049])
    cube.visual.face_colors = [0, 255, 0, 150]
    cube.apply_transform(T_obj_world)

    # Add geometries to scene
    urdf.scene.add_geometry(tcp_marker, node_name="tcp_frame")
    urdf.scene.add_geometry(cam_marker, node_name="camera_frame")
    urdf.scene.add_geometry(obj_marker, node_name="obj_frame")
    urdf.scene.add_geometry(cube, node_name="target_cube")

    print("\nViewer:")
    print(" - Green Box: Placed at the EXACT measured FoundationPose location.")
    print(" - TCP Frame: Axis at nominal pinch center.")
    print(" - Camera Frame: Wrist camera location.")
    urdf.scene.show()

if __name__ == "__main__":
    main()