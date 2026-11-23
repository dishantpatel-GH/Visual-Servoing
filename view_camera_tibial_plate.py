#!/usr/bin/env python3
"""
Look at the taught tibial-plate pre-grasp in sim before driving to it for real.

The plate counterpart of view_camera.py (which draws a cube). It takes the goal
written by `python teach_pregrasp.py tibial_plate`, puts the real plate mesh
where that goal says the plate was, and shows it against the arm's own geometry.

    python view_camera_tibial_plate.py
    python view_camera_tibial_plate.py --no-show      # numbers only, no window

WHERE THE CAMERA POSE COMES FROM
Not from a calibration. teleop/hand_cam_mount.py measures the printed mount's own
STL -- the clamp bore gives the gripper axis, the 10.000 mm base band gives the
mount centre, and a 23.0 x 42.1 x 42.1 mm pocket gives the D405 -- so the pose
here is the CAD intent of the part as fitted. It carries no hand-eye residual,
and in exchange it carries whatever the print, the clamp's seat on the neck and
the camera's fit in its pocket are worth, none of which has been measured. So
treat the picture as "is the plate roughly where I meant it, the right way up,
the right way round", and do not read millimetres of jaw clearance off it.

THE MOUNT MOVED, SO THE GOAL DIED WITH IT
A goal is T_cam_obj: the plate's pose in the CAMERA frame. Move the camera and
the same physical grasp becomes a different number, so a goal taught through the
old wrist bracket is not an approximation on this mount, it is simply wrong.
This compares the goal's date against the mount's and says so.

THE 8.75 mm SENSOR OFFSET
The camera is moved 8.75 mm along its own -X (red), to the imager that actually
measures rather than the housing centreline the STL gives. Confirmed on the rig
and now shared with teleop/tibial_base_plate_VS.py through
hand_cam_mount.SENSOR_DX. --raw drops it, --sensor-dx sweeps it.

There is deliberately NO second offset on the plate. Moving the camera -8.75 mm
along its red axis and moving the plate +8.75 mm along ITS red axis are the SAME
correction, not two: in the TCP frame the camera's red axis is +Y and the plate's
is -Y, 178.3 deg apart, so each displaces the plate -8.75 mm along the jaws'
closing axis. Applying both did it twice -- which is why 4.375 mm on each looked
right, and why the whole 8.75 mm in one place is what is actually right. The two
are numerically identical: both give +7.8 / +10.1 mm at the pads.

WHY THE AXIS REPORT MATTERS MORE THAN THE PICTURE
tibial_base_plate_VS.py backs off to its standoff along the object's +Y axis,
inherited from the cube, where +Y happened to sit 2 deg off the gripper
approach. The plate's CAD frame is different: origin at the tray's top-face
centre, +Z out of the tray away from the stem, +Y away from the notch. Backing
off along the wrong axis slides the gripper sideways across the plate instead of
away from it, so this prints which of the plate's own axes actually points along
the approach, and the offset_goal() call that follows from it.
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import yourdfpy
import trimesh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from teleop import goals
from teleop import hand_cam_mount as mount
from teleop.make_g1_dex1_urdf import Q_OPEN, jaw_gap_mm

URDF_PATH = ROOT / "assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf"
MESH_PATH = ROOT / "perception/assets/tibial_plate_6.ply"
OBJECT = "tibial_plate"
OFFSET_X = mount.TCP_OFFSET_X    # TCP offset from the dex1 base link

# The sensor offset now lives in teleop/hand_cam_mount.py, so this viewer and the
# VS runner cannot drift apart. --raw and --sensor-dx still override it here.
CAM_SENSOR_DX = mount.SENSOR_DX

AXIS_NAMES = ("X (red)", "Y (green)", "Z (blue)")

# How far the OPEN jaws reach past the TCP along the approach axis. 27.2 mm
# came from sim/g1_dex1_teleop.xml, whose Dex1 is the wrong part -- the
# "no_camera" variant, 238 g light and a different shape. Re-measured 2026-11-20
# on the gripper this robot actually has, from
# assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf at Q_OPEN: 39.8 mm.
# view_pick_standoff.py derives the standoff properly, including the vertical
# part, and is the file to trust if these two ever disagree.
JAW_REACH_X_MM = 39.8
CLEAR_MM = 20.0          # margin the cube's standoff was given beyond the overlap


def nearest_object_axis(R_tcp_obj, target):
    """
    Which of the plate's own signed axes points most nearly along `target`
    (a unit vector in the TCP frame), as (axis index, sign, angle in degrees).

    R_tcp_obj's columns ARE the plate's axes expressed in the TCP frame, so this
    is just the largest projection, with the sign saying which end.
    """
    proj = R_tcp_obj.T @ np.asarray(target, float)      # one entry per plate axis
    i = int(np.argmax(np.abs(proj)))
    sign = 1.0 if proj[i] >= 0 else -1.0
    angle = float(np.degrees(np.arccos(np.clip(abs(proj[i]), -1.0, 1.0))))
    return i, sign, angle


def grasp_report(R_tcp_obj, lo, span, gap_mm, T_obj_world):
    """
    What the taught grasp implies for the runner's constants.

    Only called once the goal has been shown to belong to this mount: every
    number in here is the plate's pose read through the camera, so against a
    goal taught on a different mount it would be confident and wrong.
    """
    print(f"\n=== standoff axis ===")
    i, sign, ang = nearest_object_axis(R_tcp_obj, [1.0, 0.0, 0.0])
    print(f"  the plate's own axis nearest the gripper approach (+X_tcp) is "
          f"{'+' if sign > 0 else '-'}{AXIS_NAMES[i]}, {ang:.1f} deg off it")
    print(f"  so the standoff in tibial_base_plate_VS.py should back off along "
          f"axis {i}, d {'> 0' if sign > 0 else '< 0'}:")
    print(f"      offset_goal(T_cam_obj_star, {'+' if sign > 0 else '-'}STANDOFF_M, {i})")
    if (i, sign) != (1, 1.0):
        print(f"  NOTE this is NOT the cube's (+Y, axis 1), which the file still "
              f"uses -- standoff_goal() needs changing before an insertion.")
    if ang > 20.0:
        print(f"  WARNING {ang:.1f} deg is a poor alignment; backing off along it "
              f"also drags the gripper {np.sin(np.radians(ang))*100:.0f} mm "
              f"sideways per 100 mm of standoff.")

    j, jsign, jang = nearest_object_axis(R_tcp_obj, [0.0, 1.0, 0.0])
    print(f"  the axis nearest the jaw closing direction (+Y_tcp) is "
          f"{'+' if jsign > 0 else '-'}{AXIS_NAMES[j]}, {jang:.1f} deg off it")

    # The same two derivations the cube's constants came from, redone for the
    # plate's actual geometry, so the numbers in tibial_base_plate_VS.py can be
    # set from a measurement rather than inherited.
    overlap = JAW_REACH_X_MM + max(0.0, -lo[0])     # jaw tip to the plate's near face
    per_side = (gap_mm - span) / 2.0
    print(f"\n=== what to set in tibial_base_plate_VS.py ===")
    print(f"  STANDOFF_M   open jaws reach +{JAW_REACH_X_MM:.1f} mm past the TCP and the "
          f"plate's near face sits at {lo[0]:+.1f} mm,")
    print(f"               so they overlap by {overlap:.1f} mm; clearing that plus "
          f"{CLEAR_MM:.0f} mm  ->  {(overlap + CLEAR_MM)/1000.0:.3f} along the "
          f"approach alone.")
    print(f"               The runner uses STANDOFF_M 0.050 with STANDOFF_UP_M "
          f"0.025 on top, which\n               clears it in two axes rather "
          f"than one -- see view_pick_standoff.py.")
    print(f"  lateral      the jaws leave {per_side:.1f} mm per side on a "
          f"{span:.1f} mm grip (the cube had 20 mm).")
    print(f"               The runner has NO lateral gate -- it was removed on "
          f"purpose, so nothing\n               bounds this at the moment the "
          f"insertion commits. If one goes back in,\n               "
          f"{per_side/1000.0:.3f} is the ceiling and the standoff's own bias is the floor.")

    # Is the plate the right way up? +Z_obj points out of the tray, away from
    # the stem, and the stem is in the fixture, so +Z_obj must point broadly up
    # and away from the table -- a goal taught on a 180-flipped registration
    # would show here as the tray facing down.
    z_obj_world = T_obj_world[:3, 2]
    print(f"\n=== sanity ===")
    print(f"  +Z of the plate (out of the tray, away from the stem) tilts "
          f"{np.degrees(np.arccos(np.clip(z_obj_world[2], -1, 1))):.1f} deg "
          f"from world up")
    up = ("tray faces up -- consistent with the stem in the fixture"
          if z_obj_world[2] > 0 else
          "TRAY FACES DOWN -- the goal looks 180 deg flipped, re-teach it")
    print(f"  {up}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-show", action="store_true",
                    help="print the measurements and skip the 3D window")
    ap.add_argument("--raw", action="store_true",
                    help="drop the 8.75 mm sensor offset, to compare against")
    ap.add_argument("--sensor-dx", type=float, default=None, metavar="MM",
                    help="override the sensor offset, mm along the camera's red "
                         "axis (negative moves it back towards the housing centre)")
    args = ap.parse_args()

    cam_dx = 0.0 if args.raw else (CAM_SENSOR_DX if args.sensor_dx is None
                                   else args.sensor_dx / 1000.0)
    T_tcp_cam = mount.T_tcp_cam(sensor_dx=cam_dx)

    T_cam_obj_star_raw = goals.load_goal(OBJECT)    # refuses a mislabelled goal
    T_cam_obj_star = T_cam_obj_star_raw             # the plate's origin is NOT shifted
    meta = json.loads(goals.goal_path(OBJECT).read_text())

    print(f"Loading {URDF_PATH.name} ...")
    urdf = yourdfpy.URDF.load(str(URDF_PATH), build_scene_graph=True)

    # TCP, camera and plate, all in the URDF's world frame. The arm is at the
    # URDF's default configuration: this view is about the goal's geometry
    # relative to the HAND, which travels with the hand, not about the arm pose.
    T_offset = np.eye(4)
    T_offset[0, 3] = OFFSET_X
    T_dex1 = urdf.get_transform("right_dex1_base_link")
    T_tcp = T_dex1 @ T_offset
    T_cam = T_tcp @ T_tcp_cam
    T_obj_world = T_cam @ T_cam_obj_star

    # Everything worth measuring is in the TCP frame: +X approach, +Y closing.
    T_tcp_obj = np.linalg.inv(T_tcp) @ T_obj_world
    R_tcp_obj, t = T_tcp_obj[:3, :3], T_tcp_obj[:3, 3] * 1000.0

    plate = trimesh.load(str(MESH_PATH))
    verts_tcp = (trimesh.transformations.transform_points(
        np.asarray(plate.vertices), T_tcp_obj)) * 1000.0
    lo, hi = verts_tcp.min(axis=0), verts_tcp.max(axis=0)
    gap_mm = jaw_gap_mm(Q_OPEN)

    # Does this goal belong to this mount? A goal is T_cam_obj, so it means
    # nothing except through the camera that took it. Decided before anything is
    # derived from it, because a dead goal makes every number below arithmetic
    # rather than geometry.
    taught = meta.get("saved")
    stl_t = datetime.datetime.fromtimestamp(os.path.getmtime(mount.MOUNT_STL))
    reach = float(np.linalg.norm(t)) / 1000.0
    predates = taught is not None and taught < stl_t.isoformat()
    stale = predates or reach > 0.05

    print(f"\n=== camera, from the mount STL ===")
    print(f"  {mount.describe()}")
    print(f"  looks back at the jaws, {mount.PITCH_DEG:.0f} deg down")
    print(f"\n=== provisional sensor offset ({'OFF (--raw)' if args.raw else 'ON'}) ===")
    print(f"  {cam_dx*1000:+.3f} mm along the camera's own red axis -> optical origin"
          f" in the TCP frame\n  [{T_tcp_cam[0,3]*1000:+.1f} "
          f"{T_tcp_cam[1,3]*1000:+.1f} {T_tcp_cam[2,3]*1000:+.1f}] mm"
          f"   (housing [{mount.T_tcp_cam(sensor_dx=0.0)[0,3]*1000:+.1f} "
          f"{mount.T_tcp_cam(sensor_dx=0.0)[1,3]*1000:+.1f} "
          f"{mount.T_tcp_cam(sensor_dx=0.0)[2,3]*1000:+.1f}])")
    print(f"  the plate's own origin is NOT shifted: along the jaws that would be "
          f"the same\n  correction twice -- the two red axes are 178 deg apart")
    print(f"  teleop/tibial_base_plate_VS.py now shares this, via "
          f"hand_cam_mount.SENSOR_DX.\n  The taught goal is NOT adjusted: it is "
          f"measured in the sensor's frame and\n  compared against live frames "
          f"from it, so this correction never enters.")
    print(f"  CAD intent, not a calibration -- no hand-eye residual, but nothing "
          f"has measured\n  the print or how the clamp seats on the neck either")

    print(f"\n=== taught goal ===")
    print(f"  file            {goals.goal_path(OBJECT).name}")
    print(f"  plate in camera [{T_cam_obj_star[0,3]*1000:+7.1f}"
          f" {T_cam_obj_star[1,3]*1000:+7.1f}"
          f" {T_cam_obj_star[2,3]*1000:+7.1f}] mm   "
          f"(range {np.linalg.norm(T_cam_obj_star[:3,3])*1000:.1f} mm)")

    print(f"\n=== plate relative to the pinch point (TCP frame) ===")
    print(f"  CAD origin, the tray's top-face centre:")
    print(f"    along approach  +X {t[0]:+7.1f} mm")
    print(f"    along jaw close +Y {t[1]:+7.1f} mm")
    print(f"                    +Z {t[2]:+7.1f} mm")
    print(f"  whole mesh spans, pinch point at 0:")
    for k in range(3):
        label = ("approach +X", "jaw close +Y", "        +Z")[k]
        print(f"    {label}  {lo[k]:+7.1f} .. {hi[k]:+7.1f} mm"
              f"   ({hi[k]-lo[k]:5.1f} mm wide)")
    span = hi[1] - lo[1]
    print(f"  the jaws close on +Y: plate needs {span:.1f} mm, "
          f"open jaws give {gap_mm:.1f} mm  ->  "
          f"{'FITS, ' + f'{gap_mm - span:.1f}' + ' mm spare' if span < gap_mm else 'DOES NOT FIT'}")
    # The total spare says nothing about where it is. The jaws sit at +/- gap/2
    # about the TCP, so a plate that fits overall can still be hard against one
    # pad -- which is what decides whether the insertion touches.
    c_plus, c_minus = gap_mm / 2 - hi[1], gap_mm / 2 + lo[1]
    worst = min(c_plus, c_minus)
    print(f"  per jaw:  +Y pad {c_plus:+6.1f} mm   -Y pad {c_minus:+6.1f} mm   ->  "
          f"{'CLASH, the plate is inside a pad' if worst < 0 else f'{worst:.1f} mm at the tighter pad'}")
    if 0 <= worst < 5.0:
        print(f"            that is tight: the plate is {abs(c_plus-c_minus)/2:.1f} mm "
              f"off the jaws' centreline")

    print(f"\n=== does this goal belong to this mount? ===")
    print(f"  goal taught  {taught}        mount STL  {stl_t.isoformat(timespec='seconds')}")
    if stale:
        print(f"  *** NO -- RE-TEACH IT. ***")
        if predates:
            print(f"      Taught before this mount existed, through the old wrist "
                  f"bracket.")
        print(f"      Through this camera it puts the plate {reach*1000:.0f} mm from "
              f"the pinch point; a pre-grasp\n      is a few cm at most. The spans "
              f"above are the arithmetic working, not a grasp.")
        print(f"      Fix: fit the camera, run fp_realsense_tibial_plate.py, teleop "
              f"to the grasp,\n           then  python teach_pregrasp.py tibial_plate")
        print(f"\n  Skipping the standoff axis and the offset recommendations: they "
              f"would be\n  derived from a goal that does not describe a grasp.")
        print(f"  The viewer still opens -- the mount's own placement is worth "
              f"checking regardless.")
    else:
        print(f"  yes: the plate sits {reach*1000:.0f} mm from the pinch point")

        grasp_report(R_tcp_obj, lo, span, gap_mm, T_obj_world)
    if args.no_show:
        return

    plate_vis = plate.copy()
    plate_vis.visual.face_colors = [120, 190, 255, 170]
    plate_vis.apply_transform(T_obj_world)

    urdf.scene.add_geometry(trimesh.creation.axis(
        origin_size=0.006, axis_length=0.06, axis_radius=0.002, transform=T_tcp),
        node_name="tcp_frame")
    urdf.scene.add_geometry(trimesh.creation.axis(
        origin_size=0.008, axis_length=0.08, axis_radius=0.003, transform=T_cam),
        node_name="camera_frame")
    urdf.scene.add_geometry(trimesh.creation.axis(
        origin_size=0.005, axis_length=0.04, axis_radius=0.002, transform=T_obj_world),
        node_name="plate_frame")
    urdf.scene.add_geometry(plate_vis, node_name="tibial_plate")

    # The mount itself, so its placement on the neck can be eyeballed against the
    # Dex1 rather than taken on trust -- the whole camera pose hangs off it.
    mnt = mount.mount_mesh_dex1()
    mnt.apply_transform(T_dex1)
    mnt.visual.face_colors = [225, 225, 230, 255]
    urdf.scene.add_geometry(mnt, node_name="camera_mount")

    print("\nViewer:")
    print(" - Blue plate: the real mesh, at the taught FoundationPose location.")
    print(" - Small triad: TCP, at the nominal pinch centre (+X approach).")
    print(" - Large triad: the D405 in its pocket (+Z optical forward, back at the jaws).")
    print(" - Triad on the plate: its CAD frame (+Z out of the tray).")
    print(" - White arm: the camera mount, clamped on the Dex1 neck. Check that its")
    print("   base sits on the round neck just before the notches, and that the")
    print("   camera pocket at the far end holds the large triad.")
    urdf.scene.show()


if __name__ == "__main__":
    main()
