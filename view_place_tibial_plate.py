#!/usr/bin/env python3
"""
Look at the PLACE in sim before running it for real: the arm, the camera on its
mount, the plate as it is held, and the fixture where the plate has to go.

The place counterpart of view_camera_tibial_plate.py, which looks at the taught
pre-grasp. That one answers "will the jaws be on the plate"; this one answers
"once they are, can this hand put the stem in the hole, and can the camera see
the hole while it does".

    python view_place_tibial_plate.py                 # the plate 8 mm into the hole
    python view_place_tibial_plate.py --depth 17      # fully seated
    python view_place_tibial_plate.py --depth -40     # at the hover, nothing in yet
    python view_place_tibial_plate.py --no-show       # numbers only

WHAT IS FIXED AND WHAT IS DERIVED
The arm is at the URDF's default configuration and stays there. Nothing about
the place depends on the arm's pose: the plate is rigid in the jaws, the camera
is rigid on the mount, and the fixture is wherever the hand has to put it. So
the hand is drawn once and the fixture is placed around it, which shows the same
relative geometry the servo actually controls -- and avoids inventing an arm
pose that an IK solver has not been asked for.

WHERE EACH NUMBER COMES FROM
    the plate held     the taught pre-grasp, data/teach/pregrasp_goal_tibial_plate
                       .json, read through teleop/hand_cam_mount.py. If that goal
                       is stale the whole picture is wrong, so it is checked
                       first, exactly as view_camera_tibial_plate.py checks it.
    the stem tip       stem_tip_frame() in the plate's own tracker, off the mesh
    the hole           T_hole in perception/assets/tibial_fixture_pocket.npz,
                       written by perception/make_tibial_fixture_assets.py
    seated depth       NOT a constant here: it is re-derived from those two
                       assets and compared against the 17.0 mm the runner uses

THE CAMERA HAS TO SEE THE HOLE
This is the check that is easy to forget and fatal to miss. The servo closes on
the hole, so if the hole leaves the D405's field of view -- or comes inside its
7 cm minimum range -- partway down, the loop goes blind at the worst moment.
The table below walks the whole descent and says where it stands.
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
import yourdfpy

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "FoundationPose"))
from teleop import goals
from teleop import hand_cam_mount as mount
from teleop.make_g1_dex1_urdf import Q_OPEN, jaw_gap_mm

URDF_PATH = ROOT / "assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf"
PLATE_MESH = ROOT / "perception/assets/tibial_plate_6.ply"
FIXTURE_MESH = ROOT / "perception/assets/tibial_fixture.ply"
POCKET_NPZ = ROOT / "perception/assets/tibial_fixture_pocket.npz"
OBJECT = "tibial_plate"
OFFSET_X = mount.TCP_OFFSET_X
CAM_SENSOR_DX = mount.SENSOR_DX

# The D405, from its datasheet. Both matter here: the FOV decides whether the
# hole is still in frame at the bottom of the descent, and the minimum range
# decides whether there is any depth to track it with.
D405_FOV_H_DEG, D405_FOV_V_DEG = 87.0, 58.0
D405_MIN_RANGE_M, D405_MAX_RANGE_M = 0.07, 0.50

# The right arm at the "home" keyframe of sim/g1_dex1_teleop.xml -- the pose the
# teleop runners actually start from. The URDF's own default tucks the hand in
# against the torso, which puts the fixture (placed around the hand) inside the
# body mesh and makes the picture unreadable. Nothing is measured from the arm
# pose; it only decides where in the room the hand is drawn.
HOME_ARM_Q = {"right_shoulder_pitch_joint": -1.53349,
              "right_shoulder_roll_joint": -1.05797,
              "right_shoulder_yaw_joint": +1.58970,
              "right_elbow_joint": +0.10127,
              "right_wrist_roll_joint": -0.51358,
              "right_wrist_pitch_joint": -0.70381,
              "right_wrist_yaw_joint": +0.90468}


def trans_z(d):
    T = np.eye(4)
    T[2, 3] = d
    return T


def stem_frame_from_mesh():
    """The plate's stem tip in its CAD frame, from the tracker's own function."""
    import fp_realsense_tibial_plate as PL
    mesh = trimesh.load(str(PLATE_MESH), force="mesh")
    T, stem = PL.stem_tip_frame(mesh)
    return T, stem, mesh


def right_gripper_mesh(urdf, t_right, t_left):
    """
    The right Dex1's own geometry, in world. The URDF names both grippers'
    meshes the same ("Dex1_base_link.STL" and "...STL_1"), so they are told
    apart by which wrist they are actually sitting on rather than by name.
    """
    parts = []
    for node in urdf.scene.graph.nodes_geometry:
        if not node.startswith("Dex1_"):
            continue
        T_node, geom_name = urdf.scene.graph.get(frame_to=node)
        t = np.asarray(T_node)[:3, 3]
        if np.linalg.norm(t - t_right) <= np.linalg.norm(t - t_left):
            m = urdf.scene.geometry[geom_name].copy()
            m.apply_transform(np.asarray(T_node))
            parts.append(m)
    return trimesh.util.concatenate(parts) if parts else None


def camera_view(T_cam_pt):
    """
    Where a point sits for the D405: range, and how far off the optical axis.
    OpenCV optical convention -- +Z forward, +X right, +Y down.
    """
    p = np.asarray(T_cam_pt, float)[:3, 3]
    z = float(p[2])
    rng = float(np.linalg.norm(p))
    if z <= 1e-6:
        return rng, 180.0, 180.0, False, "BEHIND THE CAMERA"
    h = float(np.degrees(np.arctan2(p[0], z)))
    v = float(np.degrees(np.arctan2(p[1], z)))
    in_fov = abs(h) <= D405_FOV_H_DEG / 2 and abs(v) <= D405_FOV_V_DEG / 2
    if not in_fov:
        note = "OUT OF FRAME"
    elif rng < D405_MIN_RANGE_M:
        note = f"TOO CLOSE (min {D405_MIN_RANGE_M*1000:.0f} mm)"
    elif rng > D405_MAX_RANGE_M:
        note = f"beyond {D405_MAX_RANGE_M*1000:.0f} mm"
    else:
        note = "ok"
    return rng, h, v, in_fov and D405_MIN_RANGE_M <= rng <= D405_MAX_RANGE_M, note


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=float, default=8.0, metavar="MM",
                    help="mm of the stem down the hole in the solid view. "
                         "Negative is above the mouth. The runner's default "
                         "release depth is 8; fully seated is 17")
    ap.add_argument("--hover", type=float, default=40.0, metavar="MM",
                    help="mm above the mouth the ghost plate is drawn, i.e. the "
                         "runner's --hover")
    ap.add_argument("--no-show", action="store_true",
                    help="print the measurements and skip the 3D window")
    ap.add_argument("--raw", action="store_true",
                    help="drop the 8.75 mm sensor offset, to compare against")
    ap.add_argument("--urdf-default", action="store_true",
                    help="draw the arm at the URDF's default pose instead of the "
                         "sim's home keyframe. Changes nothing that is measured "
                         "-- it only tucks the hand against the torso, which "
                         "buries the fixture inside the body mesh")
    args = ap.parse_args()

    depth_m, hover_m = args.depth / 1000.0, args.hover / 1000.0
    cam_dx = 0.0 if args.raw else CAM_SENSOR_DX
    T_tcp_cam = mount.T_tcp_cam(sensor_dx=cam_dx)

    T_cam_obj_star = goals.load_goal(OBJECT)
    meta = json.loads(goals.goal_path(OBJECT).read_text())

    T_plate_stem, stem, plate = stem_frame_from_mesh()
    pocket = np.load(POCKET_NPZ)
    T_fix_hole = pocket["T_hole"]
    hole_r = float(pocket["hole_radius"])
    fixture = trimesh.load(str(FIXTURE_MESH), force="mesh")

    # Seated depth, re-derived rather than taken from the runner: the hole's
    # origin and the stem tip's origin are both given in the PLATE's CAD frame
    # (the fixture was drawn in it), so the distance between them along the
    # hole's axis IS the seated depth, and the two assets have to agree about it.
    d_vec = T_plate_stem[:3, 3] - T_fix_hole[:3, 3]
    seated_m = -float(np.dot(d_vec, T_fix_hole[:3, 2]))
    off_axis_mm = float(np.linalg.norm(d_vec + seated_m * T_fix_hole[:3, 2])) * 1000
    axes_deg = float(np.degrees(np.arccos(np.clip(
        np.dot(T_plate_stem[:3, 2], T_fix_hole[:3, 2]), -1, 1))))

    print(f"Loading {URDF_PATH.name} ...")
    urdf = yourdfpy.URDF.load(str(URDF_PATH), build_scene_graph=True)
    if not args.urdf_default:
        cfg = {j: float(v) for j, v in HOME_ARM_Q.items()
               if j in urdf.actuated_joint_names}
        if cfg:
            urdf.update_cfg(cfg)

    T_offset = np.eye(4)
    T_offset[0, 3] = OFFSET_X
    T_dex1 = urdf.get_transform("right_dex1_base_link")
    T_dex1_l = urdf.get_transform("left_dex1_base_link")
    T_tcp = T_dex1 @ T_offset
    T_cam = T_tcp @ T_tcp_cam

    # The plate, rigid in the jaws, from the taught grasp.
    T_tcp_obj = T_tcp_cam @ T_cam_obj_star
    T_tcp_stem = T_tcp_obj @ T_plate_stem

    # Where the hole has to be for the stem to sit `depth` down it. Same
    # construction the runner servos to (hole_goal_for_depth), one frame over.
    T_tcp_hole = T_tcp_stem @ trans_z(depth_m)
    T_tcp_fix = T_tcp_hole @ np.linalg.inv(T_fix_hole)

    T_obj_w = T_tcp @ T_tcp_obj
    T_stem_w = T_tcp @ T_tcp_stem
    T_hole_w = T_tcp @ T_tcp_hole
    T_fix_w = T_tcp @ T_tcp_fix

    # --- is the grasp this is all built on still alive? ----------------------
    taught = meta.get("saved")
    stl_t = datetime.datetime.fromtimestamp(os.path.getmtime(mount.MOUNT_STL))
    reach = float(np.linalg.norm(T_tcp_obj[:3, 3]))
    predates = taught is not None and taught < stl_t.isoformat()
    stale = predates or reach > 0.05

    print(f"\n=== the two assets, and whether they agree ===")
    print(f"  plate    {PLATE_MESH.name}")
    print(f"           stem tip at ({T_plate_stem[0,3]*1000:+.2f}, "
          f"{T_plate_stem[1,3]*1000:+.2f}, {T_plate_stem[2,3]*1000:+.2f}) mm in the "
          f"CAD frame,")
    print(f"           radius {stem['radius']*1000:.3f} mm, leaning "
          f"{stem['lean_deg']:.3f} deg, {stem['length']*1000:.1f} mm long")
    print(f"  fixture  {FIXTURE_MESH.name}, hole from {POCKET_NPZ.name}")
    print(f"           mouth at ({T_fix_hole[0,3]*1000:+.2f}, "
          f"{T_fix_hole[1,3]*1000:+.2f}, {T_fix_hole[2,3]*1000:+.2f}) mm, radius "
          f"{hole_r*1000:.3f} mm")
    print(f"  seated depth re-derived from the two: {seated_m*1000:.2f} mm "
          f"(the runner uses {17.0:.1f})")
    print(f"  the two axes differ by {axes_deg:.3f} deg and the tip sits "
          f"{off_axis_mm:.3f} mm off the hole's axis when seated")
    clear_mm = (hole_r - stem["radius"]) * 1000
    print(f"  RADIAL CLEARANCE {clear_mm:.3f} mm -- this is the whole budget the "
          f"place has to work inside")
    if abs(seated_m - 0.017) > 0.0005 or axes_deg > 0.05:
        print(f"  *** the assets do not match what the runner assumes; check "
              f"make_tibial_fixture_assets.py ***")

    print(f"\n=== is the grasp this is built on still valid? ===")
    print(f"  goal taught  {taught}        mount STL  "
          f"{stl_t.isoformat(timespec='seconds')}")
    if stale:
        print(f"  *** NO -- RE-TEACH IT (python teach_pregrasp.py tibial_plate). ***")
        if predates:
            print(f"      Taught before this mount existed, through the old wrist "
                  f"bracket.")
        print(f"      It puts the plate {reach*1000:.0f} mm from the pinch point; a "
              f"grasp is a few cm at most.")
        print(f"      EVERYTHING BELOW IS THEN ARITHMETIC, NOT GEOMETRY: the plate "
              f"is not really held\n      there, so the stem is not really there "
              f"either, and the fixture has been placed\n      around a fiction. "
              f"The window still opens -- the mount and the two assets are\n"
              f"      worth looking at regardless.")
    else:
        print(f"  yes: the plate sits {reach*1000:.0f} mm from the pinch point")

    print(f"\n=== the stem, as it is held (TCP frame: +X approach, +Y jaws close) ===")
    t = T_tcp_stem[:3, 3] * 1000
    print(f"  stem tip   ({t[0]:+7.1f}, {t[1]:+7.1f}, {t[2]:+7.1f}) mm from the "
          f"pinch point")
    ax = T_tcp_stem[:3, 2]
    print(f"  stem axis  ({ax[0]:+.3f}, {ax[1]:+.3f}, {ax[2]:+.3f}) in the TCP "
          f"frame -- the direction the hand has to travel to insert is the "
          f"NEGATIVE of this")

    print(f"\n=== can the camera see the hole all the way down? ===")
    print(f"  D405 {D405_FOV_H_DEG:.0f} x {D405_FOV_V_DEG:.0f} deg, "
          f"{D405_MIN_RANGE_M*1000:.0f}-{D405_MAX_RANGE_M*1000:.0f} mm. The hole "
          f"moves in the camera frame as the hand descends; the plate does not.")
    print(f"  {'depth':>8s}  {'range':>7s}  {'off-axis H':>10s}  {'V':>7s}  what")
    worst = []
    for d_mm in sorted({-args.hover, -20.0, -10.0, 0.0, args.depth,
                        17.0}):
        T_h = T_tcp_stem @ trans_z(d_mm / 1000.0)
        rng, h, v, good, note = camera_view(np.linalg.inv(T_tcp_cam) @ T_h)
        worst.append(good)
        mark = "  <- --depth" if abs(d_mm - args.depth) < 1e-9 else (
            "  <- hover" if abs(d_mm + args.hover) < 1e-9 else "")
        print(f"  {d_mm:+6.0f} mm  {rng*1000:6.0f} mm  {h:+9.1f} deg  {v:+6.1f}  "
              f"{note}{mark}")
    if not all(worst):
        print(f"  *** the hole is not usable for the whole descent. The servo "
              f"closes on the hole, so\n      where that fails the loop is blind. "
              f"Raise --hover, or move the fixture further\n      from the camera, "
              f"before trusting a run. ***")
    else:
        print(f"  the hole stays in frame and in range for the whole descent")

    # Also the plate: it is rigid with the camera, so this is one number, but if
    # it is wrong the plate tracker has nothing to work with and the stem tip --
    # which the goal is built from -- is never published.
    rng, h, v, good, note = camera_view(np.linalg.inv(T_tcp_cam) @ T_tcp_obj)
    print(f"  the PLATE itself (fixed in the camera while held): {rng*1000:.0f} mm, "
          f"{h:+.1f} / {v:+.1f} deg  -> {note}")

    # --- does the hand clear the block? --------------------------------------
    hand = right_gripper_mesh(urdf, T_dex1[:3, 3], T_dex1_l[:3, 3])
    print(f"\n=== does the hand clear the fixture at {args.depth:+.0f} mm? ===")
    if hand is None:
        print(f"  (no Dex1 geometry found in the URDF -- skipped)")
    else:
        fix_w = fixture.copy()
        fix_w.apply_transform(T_fix_w)
        q = trimesh.proximity.ProximityQuery(hand)
        d_fix = np.abs(q.signed_distance(fix_w.vertices))
        q2 = trimesh.proximity.ProximityQuery(fix_w)
        d_hand = np.abs(q2.signed_distance(hand.vertices))
        gap = float(min(d_fix.min(), d_hand.min())) * 1000
        print(f"  jaws (URDF default opening, {jaw_gap_mm(Q_OPEN):.0f} mm at "
              f"Q_OPEN) to the block: {gap:.1f} mm")
        if gap < 5.0:
            print(f"  *** that is a clash or near it. The release happens at this "
                  f"depth, so the jaws\n      open here -- check --depth and the "
                  f"gripper's opening. ***")
        else:
            print(f"  clear. The tray sits {abs(T_plate_stem[2,3])*1000:.0f} mm "
                  f"above the stem tip, so at {args.depth:+.0f} mm in there is "
                  f"still\n  {abs(T_plate_stem[2,3])*1000 - args.depth:.0f} mm of "
                  f"stem between the tray and the mouth.")

    if args.no_show:
        return

    # --- the picture ---------------------------------------------------------
    plate_in = plate.copy()
    plate_in.visual.face_colors = [120, 190, 255, 230]
    plate_in.apply_transform(T_obj_w)

    # The same plate at the hover: this pair is the two photographs -- the plate
    # waiting above the hole, and the plate down in it.
    z_w = T_hole_w[:3, 2]
    T_lift = np.eye(4)
    T_lift[:3, 3] = (hover_m + depth_m) * z_w
    plate_hi = plate.copy()
    plate_hi.visual.face_colors = [120, 190, 255, 70]
    plate_hi.apply_transform(T_lift @ T_obj_w)

    fix_vis = fixture.copy()
    fix_vis.visual.face_colors = [45, 45, 50, 255]
    fix_vis.apply_transform(T_fix_w)

    # The stem tip's path: from the hover down to --depth, along the hole's axis.
    p_hi = T_hole_w[:3, 3] + hover_m * z_w
    p_lo = T_hole_w[:3, 3] - depth_m * z_w
    path = trimesh.creation.cylinder(radius=0.0012, segment=np.array([p_hi, p_lo]))
    path.visual.face_colors = [255, 140, 0, 255]

    mnt = mount.mount_mesh_dex1()
    mnt.apply_transform(T_dex1)
    mnt.visual.face_colors = [225, 225, 230, 255]

    for mesh, name in ((plate_in, "plate_inserted"), (plate_hi, "plate_at_hover"),
                       (fix_vis, "fixture"), (path, "descent_path"),
                       (mnt, "camera_mount")):
        urdf.scene.add_geometry(mesh, node_name=name)
    for T, size, name in ((T_tcp, 0.06, "tcp_frame"), (T_cam, 0.08, "camera_frame"),
                          (T_stem_w, 0.03, "stem_tip_frame"),
                          (T_hole_w, 0.04, "hole_frame")):
        urdf.scene.add_geometry(trimesh.creation.axis(
            origin_size=size / 10, axis_length=size, axis_radius=size / 30,
            transform=T), node_name=name)

    print(f"\nViewer:")
    print(f" - Solid blue plate: {args.depth:+.0f} mm into the hole -- your second "
          f"photo.")
    print(f" - Ghost blue plate: {args.hover:.0f} mm above the mouth, where HOVER "
          f"ends -- your first photo.")
    print(f" - Orange rod: the stem tip's path between the two. DESCEND walks down "
          f"it at")
    print(f"   --descend-vel. It leans {np.degrees(np.arccos(np.clip(z_w[2], -1, 1))):.1f} "
          f"deg from world up, because the hole does.")
    print(f" - Dark block: the fixture, placed so the stem is at --depth. In life "
          f"the fixture")
    print(f"   is fixed and the hand moves; this is the same relative geometry "
          f"with the hand held still.")
    print(f" - Triads: TCP (small), D405 (large, +Z back at the jaws), stem tip, "
          f"hole.")
    print(f" - White arm: the camera mount on the Dex1 neck.")
    urdf.scene.show()


if __name__ == "__main__":
    main()
