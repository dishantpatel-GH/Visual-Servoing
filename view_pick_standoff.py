#!/usr/bin/env python3
"""
Size the PICK standoff from the gripper's own dimensions, and show it.

    python view_pick_standoff.py                 # the numbers, then a window
    python view_pick_standoff.py --no-show
    python view_pick_standoff.py --back 65 --up 20

WHY A STANDOFF AT ALL
tibial_base_plate_pick_place_VS.py ships with STANDOFF_M = 0.00, so its
"standoff goal" IS the grasp goal. The rotation gate opens within a couple of
seconds and INSERT then flies the whole 120-220 mm in with full six-axis
authority. Measured over four pick runs on 2026-11-20, every one hit the
V_MAX cap of 40 mm/s, starting from ~27 deg of rotation error. Nothing holds
the hand off the plate while that settles.

THE CRITERION, AND WHY THE OBVIOUS TESTS DO NOT WORK
At the grasp the jaws are wrapped AROUND the plate: they reach 39.8 mm past
the TCP, the plate spans -5.4 to +45.4 mm along the approach, so the two
overlap by 45.2 mm. That makes both of the tempting tests useless --

  nearest-surface distance   tiny at the grasp by design, and it cannot tell
                             "wrapped around" from "driven through" (tried
                             it: 0.18 mm at the grasp, and ~0.1 mm for every
                             offset in a 40-point sweep)
  convex-hull penetration    the fingers are curved jaws, not convex. Their
                             hulls fill in the gripping face, so a correctly
                             seated plate reads as 12.6 mm of penetration --
                             again identical for every offset

What is exact, and is all the problem needs: ALONG THE APPROACH AXIS the
gripper and the plate are two intervals. Back the hand off until they no
longer overlap and the jaw tips are behind the plate's near face; then move
straight in along that same axis. During such a move nothing changes except
the overlap, so no new contact can appear.

WHICH WAY THE OFFSET GOES
offset_goal() in the runner shifts the GOAL along an object axis, which moves
the gripper the opposite way:

    offset_goal(grasp, +back, 1)   ->  gripper sits `back` along the plate's -Y
    offset_goal(grasp, -up,   2)   ->  gripper sits `up`   along the plate's +Z

The plate's +Y is 6.6 deg off the gripper's approach axis, so backing off
along its -Y is backing off along the approach. That 6.6 deg is not free: at
65 mm of standoff it puts the hand 7.5 mm off to one side, which the straight
line then takes out.

ON THE "UP" OFFSET
Read the Z numbers this prints before using it. A pure back-off moves the
jaws along their own axis and nothing else, which is the one motion that
cannot introduce a new contact. Adding `up` tilts the approach, so the jaws
also rise relative to the plate as they slide on, and the tray has to pass
through the jaw opening's lower edge on the way. It is available, and it is
off by default.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh
import yourdfpy

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from teleop import goals
from teleop import hand_cam_mount as mount
from teleop.make_g1_dex1_urdf import Q_OPEN, jaw_gap_mm

URDF_PATH = ROOT / "assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf"
PLATE_PLY = ROOT / "perception/assets/tibial_plate_6.ply"
FINGER_JOINTS = ("right_dex1_finger_joint_1", "right_dex1_finger_joint_2")

MARGIN_MM = 20.0      # the cube's standoff was given the same, and it worked
BACK_MM, UP_MM = 50.0, 25.0   # matches STANDOFF_M / STANDOFF_UP_M in the runner


def offset_goal(T, d, axis):
    e = np.zeros(3)
    e[axis] = 1.0
    o = np.asarray(T, float).copy()
    o[:3, 3] = T[:3, 3] + d * (T[:3, :3] @ e)
    return o


def standoff_pose(T_tcp_obj, back_m, up_m):
    """The plate as the hand sees it at the standoff."""
    return offset_goal(offset_goal(T_tcp_obj, back_m, 1), -up_m, 2)


def hand_in_tcp(urdf):
    """The right Dex1's geometry at Q_OPEN, in the TCP frame, plus the mount."""
    urdf.update_cfg({j: Q_OPEN for j in FINGER_JOINTS
                     if j in urdf.actuated_joint_names})
    T_dex1 = urdf.get_transform("right_dex1_base_link")
    T_off = np.eye(4)
    T_off[0, 3] = mount.TCP_OFFSET_X
    inv_tcp = np.linalg.inv(T_dex1 @ T_off)
    t_r = T_dex1[:3, 3]
    t_l = urdf.get_transform("left_dex1_base_link")[:3, 3]
    parts = []
    for node in urdf.scene.graph.nodes_geometry:
        if not node.startswith("Dex1_"):
            continue
        T_node, gname = urdf.scene.graph.get(frame_to=node)
        T_node = np.asarray(T_node)
        if np.linalg.norm(T_node[:3, 3] - t_r) > np.linalg.norm(T_node[:3, 3] - t_l):
            continue
        m = urdf.scene.geometry[gname].copy()
        m.apply_transform(inv_tcp @ T_node)
        parts.append(m)
    mnt = mount.mount_mesh_dex1()
    mnt.apply_transform(np.linalg.inv(T_off))
    return trimesh.util.concatenate(parts), mnt, T_dex1, T_off


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--back", type=float, default=BACK_MM, metavar="MM")
    ap.add_argument("--up", type=float, default=UP_MM, metavar="MM")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    print(f"Loading {URDF_PATH.name} ...")
    urdf = yourdfpy.URDF.load(str(URDF_PATH), build_scene_graph=True)
    hand, mnt, T_dex1, T_off = hand_in_tcp(urdf)
    plate = trimesh.load(str(PLATE_PLY), force="mesh")
    T_tcp_obj = mount.T_tcp_cam() @ goals.load_goal("tibial_plate")

    hlo, hhi = hand.bounds * 1000.0
    mlo, mhi = mnt.bounds * 1000.0
    pv = trimesh.transformations.transform_points(
        np.asarray(plate.vertices), T_tcp_obj) * 1000.0
    plo, phi = pv.min(axis=0), pv.max(axis=0)
    axes = ("X approach ", "Y jaw close", "Z          ")

    print(f"\n=== gripper at Q_OPEN ({jaw_gap_mm(Q_OPEN):.0f} mm gap), TCP frame (mm) ===")
    for k in range(3):
        print(f"  {axes[k]} {hlo[k]:+8.1f} .. {hhi[k]:+8.1f}")
    print(f"  camera mount X {mlo[0]:+.1f} .. {mhi[0]:+.1f}, Z {mlo[2]:+.1f} .. {mhi[2]:+.1f}")
    print(f"\n=== plate at the taught grasp, TCP frame (mm) ===")
    for k in range(3):
        print(f"  {axes[k]} {plo[k]:+8.1f} .. {phi[k]:+8.1f}   ({phi[k]-plo[k]:5.1f} wide)")

    overlap = hhi[0] - plo[0]
    need = overlap + MARGIN_MM
    print(f"\n=== how far back the jaws have to be pulled ===")
    print(f"  jaw tips reach      {hhi[0]:+7.1f} mm along the approach")
    print(f"  plate's near face   {plo[0]:+7.1f} mm")
    print(f"  so the jaws enclose the plate by {overlap:.1f} mm")
    print(f"  back off that much and the tips sit level with the near face;")
    print(f"  {args.back:.0f} mm leaves {args.back-overlap:+.1f} mm beyond that along the "
          f"approach alone.")
    print(f"  The vertical offset adds clearance of its own, so the number that "
          f"settles it is")
    print(f"  the measured gap at the standoff, printed below -- not this margin.")
    if args.back < overlap:
        print(f"  *** {args.back:.0f} mm is LESS than the {overlap:.1f} mm overlap: the "
              f"jaws still straddle the plate at the standoff ***")

    ang = float(np.degrees(np.arccos(abs(T_tcp_obj[:3, 1] @ np.array([1.0, 0, 0])))))
    print(f"\n=== what the offset costs ===")
    print(f"  the plate's +Y is {ang:.1f} deg off the approach axis, so a "
          f"{args.back:.0f} mm standoff")
    print(f"  also puts the hand {args.back*np.sin(np.radians(ang)):.1f} mm to one "
          f"side; the straight line takes that out again")

    print(f"\n=== the Z picture, which is what --up changes ===")
    print(f"  jaws span Z {hlo[2]:+.1f} .. {hhi[2]:+.1f};  plate spans {plo[2]:+.1f} "
          f".. {phi[2]:+.1f} (the stem hangs below)")
    print(f"  the gripped tray sits near Z {phi[2]:+.1f}, "
          f"{phi[2]-hlo[2]:.0f} mm above the jaws' lower edge")
    if args.up > 0:
        # The moment that decides it is not the standoff, it is when the jaw
        # tips first reach the plate's near face -- by then the straight line
        # has already given back part of the lift.
        frac = max(0.0, (args.back - overlap)) / max(args.back, 1e-9)
        tray_in = (phi[2] - args.up) + args.up * frac
        print(f"  with --up {args.up:.0f} the tray is {phi[2]-args.up:+.1f} mm at the "
              f"standoff, and {tray_in:+.1f} mm at the")
        print(f"  moment the jaw tips first reach it -- {tray_in-hlo[2]:.0f} mm clear "
              f"of the jaws' lower edge")
        if tray_in - hlo[2] < 8.0:
            print(f"  *** that is too close: the tray has to be lifted through the "
                  f"jaw opening.\n      Increase --back or reduce --up ***")
    else:
        print(f"  --up 0: the approach is pure translation along the jaw axis, the "
              f"one motion\n  that cannot bring anything new into contact")

    if args.no_show:
        return
    show(urdf, plate, T_tcp_obj, T_dex1, T_off, args)


def show(urdf, plate, T_tcp_obj, T_dex1, T_off, args):
    """
    The plate drawn where it sits relative to the hand at the standoff, and
    again at the grasp. Drawing the plate twice rather than the hand twice is
    the same relative geometry and needs no IK.
    """
    T_tcp = T_dex1 @ T_off
    T_so = standoff_pose(T_tcp_obj, args.back / 1000.0, args.up / 1000.0)

    a = plate.copy()
    a.visual.face_colors = [120, 190, 255, 255]
    a.apply_transform(T_tcp @ T_so)
    b = plate.copy()
    b.visual.face_colors = [255, 170, 60, 95]
    b.apply_transform(T_tcp @ T_tcp_obj)

    p0, p1 = (T_tcp @ T_so)[:3, 3], (T_tcp @ T_tcp_obj)[:3, 3]
    rod = trimesh.creation.cylinder(radius=0.0015, segment=np.array([p0, p1]))
    rod.visual.face_colors = [255, 90, 0, 255]

    mh = mount.mount_mesh_dex1()
    mh.apply_transform(T_dex1)
    mh.visual.face_colors = [225, 225, 230, 255]

    for mesh, name in ((a, "plate_at_standoff"), (b, "plate_at_grasp"),
                       (rod, "approach"), (mh, "camera_mount")):
        urdf.scene.add_geometry(mesh, node_name=name)
    urdf.scene.add_geometry(trimesh.creation.axis(
        origin_size=0.005, axis_length=0.05, axis_radius=0.0018, transform=T_tcp),
        node_name="tcp")
    urdf.scene.add_geometry(trimesh.creation.axis(
        origin_size=0.004, axis_length=0.04, axis_radius=0.0015,
        transform=T_tcp @ T_tcp_obj), node_name="plate_frame")

    d = np.linalg.norm(p1 - p0) * 1000
    print(f"\nViewer:")
    print(f" - SOLID blue plate: where it sits relative to the hand AT THE "
          f"STANDOFF -- the")
    print(f"   jaws are behind it, not around it.")
    print(f" - GHOST orange plate: the taught grasp, jaws wrapped around it.")
    print(f" - Orange rod: the {d:.0f} mm straight line between them.")
    print(f" - Triad on the ghost is the plate's own frame: the offset runs "
          f"{args.back:.0f} mm along")
    print(f"   its -Y (opposite green)"
          + (f" and {args.up:.0f} mm along its +Z (blue)." if args.up else "."))
    urdf.scene.show()


if __name__ == "__main__":
    main()
