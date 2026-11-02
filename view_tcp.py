#!/usr/bin/env python3
import numpy as np
import yourdfpy
import trimesh

URDF_PATH = "assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf"
OFFSET_X = 0.1035  # 73.5 mm along the base link's X-axis

def main():
    print(f"Loading {URDF_PATH}...")
    # Load the URDF (all joints will default to 0.0)
    urdf = yourdfpy.URDF.load(URDF_PATH, build_scene_graph=True)

    # 1. Get the 4x4 transform of the right_dex1_base_link in the world frame
    T_base = urdf.get_transform("right_dex1_base_link")

    # 2. Apply the tool offset along the local X-axis
    T_offset = np.eye(4)
    T_offset[0, 3] = OFFSET_X
    T_tcp = T_base @ T_offset

    # 3. Create a visual XYZ axis marker at the TCP
    # Red = X, Green = Y, Blue = Z
    tcp_marker = trimesh.creation.axis(
        origin_size=0.008, 
        axis_length=0.08, 
        axis_radius=0.003,
        transform=T_tcp
    )

    # 4. Add the marker to the URDF scene and open the viewer
    scene = urdf.scene
    scene.add_geometry(tcp_marker, node_name="tcp_frame")
    
    print("\nViewer Controls:")
    print(" - Left Click & Drag: Rotate")
    print(" - Middle Click & Drag (or Shift + Left Click): Pan")
    print(" - Scroll: Zoom")
    print(" - Press 'w': Toggle wireframe (useful to see inside the fingers)")
    
    scene.show()

if __name__ == "__main__":
    main()