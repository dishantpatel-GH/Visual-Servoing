#!/usr/bin/env python3
"""
Look at the APPROACH scene in MuJoCo: the robot, the table, the plate seated in
its fixture, and both cameras' feeds.

This is the scene the automatic approach is planned in -- the step that replaces
teleoping the arm into camera view before a pick. Three windows: the 3D scene,
what the WRIST D405 sees, and what the HEAD camera sees in colour and in depth.
The head camera's depth is the one that matters most, because it is what becomes
collision geometry for the blind move.

    python view_approach_sim.py                   # all three windows
    python view_approach_sim.py --start home      # or 'zero'; default is 'rest'
    python view_approach_sim.py --stills OUT.png  # headless: one image instead
    python view_approach_sim.py --no-collision    # hide the collision geometry

The arm starts at REST -- hanging at the robot's side, mirrored off the left
arm's home pose, 163 mm below the table top. That is where a real run begins,
and it is the pose that makes the problem real: getting from there to a pose the
plate is visible from means bringing a 270 mm camera mount up over the table
edge without putting it through the table.

Keys (focus any OpenCV window): q quit, c toggle the collision geometry.

WHAT IS AND IS NOT BEING SHOWN
The geometry is real: the gripper's shape and the camera mount come from
assets/g1_dex1_online/g1_29dof_mode_15_with_dex1_1.urdf and the mount's own STL,
carried into the model by teleop/approach_scene.py, which checks every number it
uses. The orange boxes ARE the mount's collision model -- 12 slabs at 3.22x its
true volume -- and the cyan shapes are the real Dex1 jaws replacing the wrong
ones sim/g1_dex1_teleop.xml ships with.

The arm pose is NOT a result. This file draws the scene; it does not choose where
to stand. Picking the pose the wrist camera can see the plate from is the region
search, and it reports its own answer.
"""

import argparse
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# WHY THIS IS THE FIRST THING IN THE FILE
# mujoco.viewer opens its window through GLFW, and the glfw wheel ships TWO
# builds of the library:
#     glfw/x11/libglfw.so       "3.4.0 X11 GLX Null EGL OSMesa monotonic"
#     glfw/wayland/libglfw.so   "3.4.0 Wayland Null EGL OSMesa"
# and picks the Wayland one whenever XDG_SESSION_TYPE=wayland. On this machine's
# COSMIC session that build SEGFAULTS with mujoco.viewer -- on its own, with no
# OpenCV in the process at all, which is worth knowing because the crash prints
# a Qt plugin warning first and looks like an OpenCV problem.
#
# There is no way to talk the Wayland build round: it has no X11 backend
# compiled in, so glfw.init_hint(PLATFORM, PLATFORM_X11) returns "The requested
# platform is not supported" and init fails. The only fix is to load the OTHER
# build, which this environment variable selects (glfw/library.py reads it).
# XWayland is already running, so the X11 build has a display to use.
#
# Qt goes to xcb alongside it, so both toolkits are on the same display server;
# OpenCV's wheel ships only libqxcb.so anyway, and this silences the warning
# about the missing Wayland plugin.
#
# Both must be set BEFORE glfw or cv2 is imported, hence the position.
# --no-x11 opts out, for a machine where the Wayland path works.
if sys.platform.startswith("linux") and "--no-x11" not in sys.argv:
    if os.environ.get("XDG_SESSION_TYPE") == "wayland":
        os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
        if "wayland" in os.environ.get("QT_QPA_PLATFORM", ""):
            os.environ["QT_QPA_PLATFORM"] = "xcb"
# ---------------------------------------------------------------------------

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "FoundationPose"))

import mujoco

from teleop import approach_scene as AS
from teleop import approach_ik as IK
from teleop import hand_cam_mount as mount
from teleop.goals import load_goal

ARM_JOINTS = AS.ARM_JOINTS
COLLISION_GROUP = AS.GROUP_COLLISION


framing = AS.framing          # shared, so the search and this view agree exactly

START_POSES = ("rest", "home", "zero")


def set_arm(model, data, start="rest"):
    """
    Park the right arm. 'rest' is the arm hanging at the robot's side, mirrored
    off the left arm's home pose -- where a real run starts, and 163 mm below
    the table, so the approach actually has to come up over the table edge.
    """
    mujoco.mj_resetDataKeyframe(model, data, 0)
    if start == "rest":
        AS.set_arm_q(model, data, AS.rest_arm_q(model))
    elif start == "zero":
        AS.set_arm_q(model, data, np.zeros(len(ARM_JOINTS)))
    elif start != "home":
        raise SystemExit(f"unknown start pose {start!r}; one of {START_POSES}")
    mujoco.mj_forward(model, data)


def report(model, data, frames):
    """Everything needed to check that the geometry is what it should be."""
    T_dex1 = AS.pose(data.body("right_dex1_base_link").xpos,
                     data.body("right_dex1_base_link").xmat)
    T_site = AS.pose(data.site("right_tcp").xpos, data.site("right_tcp").xmat)
    cid = model.camera("hand_cam").id
    hid = model.camera(AS.HEAD_CAM).id
    T_cam = AS.pose(data.cam_xpos[cid], data.cam_xmat[cid].reshape(3, 3))
    # MuJoCo cameras look down -Z with +Y up; the optical frame is the body's.
    T_opt = AS.pose(data.body("right_hand_cam_optical").xpos,
                    data.body("right_hand_cam_optical").xmat)
    T_head = AS.pose(data.cam_xpos[hid], data.cam_xmat[hid].reshape(3, 3))
    T_plate = frames["T_world_plate"]
    verts = AS.hull_vertices()

    print("\n=== placement, in the world frame (mm) ===")
    for name, T in (("dex1 base link", T_dex1), ("TCP site right_tcp", T_site),
                    ("hand cam (optical)", T_opt), ("head cam", T_head),
                    ("plate / fixture", T_plate), ("hole mouth", frames["T_world_hole"])):
        print(f"  {name:22s} {np.array2string(T[:3,3]*1000, precision=1, sign='+', floatmode='fixed')}")
    print(f"  table top                z = {frames['table_top']*1000:.1f} mm")

    print("\n=== the mount, in the dex1 frame (mm) ===")
    print(f"  {mount.describe()}")
    pieces = AS.mount_hulls()
    lo = np.min([h.bounds[0] for h in pieces], axis=0)
    hi = np.max([h.bounds[1] for h in pieces], axis=0)
    print(f"  collision model: {len(pieces)} convex hulls spanning "
          f"{np.array2string(lo*1000, precision=1, sign='+', floatmode='fixed')} .. "
          f"{np.array2string(hi*1000, precision=1, sign='+', floatmode='fixed')}")
    print(f"  (lowest point of the arm's reach is what clears the table; the "
          f"mount is the furthest-out part of the robot by far)")

    print("\n=== can the wrist camera see the plate from here? ===")
    T_cam_obj = np.linalg.inv(T_opt) @ T_plate
    f = framing(T_cam_obj, verts)
    r = float(np.linalg.norm(T_cam_obj[:3, 3]))
    lo_r, hi_r = AS.D405_RANGE_M
    print(f"  plate centre {r*1000:.0f} mm from the camera; nearest surface "
          f"{f['z_min']*1000:.0f} mm, furthest {f['z_max']*1000:.0f} mm")
    if f["visible"]:
        print(f"  IN FRAME: u {f['u'][0]:.0f}..{f['u'][1]:.0f}, "
              f"v {f['v'][0]:.0f}..{f['v'][1]:.0f} of {AS.CAM_W}x{AS.CAM_H}, "
              f"{f['margin_px']:.0f} px to the nearest edge")
    else:
        print(f"  NOT IN FRAME: {f['reason']}")
    if not (lo_r <= f.get("z_min", 0.0) and f.get("z_max", 9.9) <= hi_r):
        print(f"  ...and out of the D405's usable range "
              f"({lo_r*1000:.0f}-{hi_r*1000:.0f} mm), so the pose would be "
              f"unusable even if the plate were in shot")
    print("  (that is expected at a parked pose -- choosing a pose this answers "
          "YES from is the region search's job, not this file's)")

    print("\n=== for reference: the taught pre-grasp ===")
    g = framing(load_goal("tibial_plate"), verts)
    print(f"  plate {np.linalg.norm(load_goal('tibial_plate')[:3,3])*1000:.0f} mm away, "
          f"u {g['u'][0]:.0f}..{g['u'][1]:.0f}, v {g['v'][0]:.0f}..{g['v'][1]:.0f}, "
          f"{g['margin_px']:.0f} px of margin")


def draw_label(img, text, row=0, colour=(0, 255, 0)):
    import cv2
    for col, th in (((0, 0, 0), 4), (colour, 1)):
        cv2.putText(img, text, (12, 28 + 26 * row), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, col, th, cv2.LINE_AA)


def depth_colour(depth, near, far):
    import cv2
    d = np.clip((np.asarray(depth) - near) / max(far - near, 1e-6), 0.0, 1.0)
    d = (255 * (1.0 - d)).astype(np.uint8)
    out = cv2.applyColorMap(d, cv2.COLORMAP_TURBO)
    out[np.asarray(depth) >= far] = (40, 40, 40)      # nothing there
    return out


def run_plan(args, model, data, frames):
    """
    The whole approach, end to end, exactly as the real runner will do it.

    Read the head camera's depth -> obstacles -> search for a pose the wrist
    camera can see the plate from -> fly the arm there. The only thing sim does
    differently is where the depth image and the plate's pose come from; the
    planning is the same code.

    Rebuilds the scene with the obstacle boxes in it, so what the planner was
    given can be seen next to what is really there.
    """
    q_start = AS.rest_arm_q(model) if args.start == "rest" else (
        np.zeros(7) if args.start == "zero"
        else data.qpos[[model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS]].copy())

    print("\n=== reading the head camera ===")
    P, st = IK.scene_points(model, data)
    print(f"  {st['points']} points from {st['px']} px; {st['robot_px']} px were "
          f"the robot and were masked out")

    T_site0 = AS.pose(data.site("right_tcp").xpos, data.site("right_tcp").xmat)
    T_plate = frames["T_world_plate"]
    boxes, bst = IK.obstacle_boxes(
        P, exclude=[(T_plate[:3, 3], IK.PLATE_CARVE_M)],
        keep_near=(T_site0[:3, 3], T_plate[:3, 3]),
        floor_z=frames["table_top"] - 0.05)
    print(f"  {bst['voxels']} voxels -> {bst['after_floor']} above the table line "
          f"-> {bst['after_carve']} with the plate carved out "
          f"-> {bst['after_prune']} near the move -> {bst['boxes']} kept")

    print("\n=== choosing where to stand ===")
    ik = IK.ApproachIK(boxes=boxes)
    print(f"  planning model: {len(ik.hand_geoms)} geoms on the hand (gripper and "
          f"mount included), {len(ik.obstacle_geoms)} obstacles, {ik.n_pairs} pairs")
    best, tried = IK.search_viewing_pose(ik, T_plate, q_start)
    if best is None:
        print("[plan] no pose found; showing the scene as it was")
        return None, frames, model, data, None, None

    res = ik.solve_via(best["target"], q_start, record=True)
    for s in res["route"]:
        print(f"[plan]   segment {s['segment']:6s}  {s['n']:3d} steps, clears "
              f"{s['path_clearance_m']*1000:5.0f} mm")

    # Rebuild with the boxes visible, and re-render from the arm's new pose.
    path, frames = AS.build(fixture_xy=tuple(args.fixture_xy),
                            fixture_yaw=args.fixture_yaw,
                            with_plate=not args.no_plate, boxes=boxes)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    AS.set_arm_q(model, data, res["q"])

    T_opt = AS.pose(data.body("right_hand_cam_optical").xpos,
                    data.body("right_hand_cam_optical").xmat)
    f = AS.framing(np.linalg.inv(T_opt) @ frames["T_world_plate"])
    print(f"\n[plan] AT THE CHOSEN POSE the wrist camera has the plate at "
          f"u {f['u'][0]:.0f}..{f['u'][1]:.0f}, v {f['v'][0]:.0f}..{f['v'][1]:.0f} "
          f"of {AS.CAM_W}x{AS.CAM_H}, {f['z_min']*1000:.0f}-{f['z_max']*1000:.0f} mm away")
    print(f"[plan] the pick servo can now take over, unchanged.")
    return path, frames, model, data, res["traj"], {"best": best, "res": res}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", choices=START_POSES, default="rest",
                    help="where the arm parks: 'rest' (default) is hanging at the "
                         "robot's side, mirrored off the left arm, which is where "
                         "a real run starts; 'home' is the model's keyframe; "
                         "'zero' is the all-zero command")
    ap.add_argument("--fixture-xy", type=float, nargs=2, default=(0.42, -0.16),
                    metavar=("X", "Y"), help="where the fixture stands on the table")
    ap.add_argument("--fixture-yaw", type=float, default=-90.0, metavar="DEG")
    ap.add_argument("--no-plate", action="store_true",
                    help="fixture only, no plate seated in it")
    ap.add_argument("--no-collision", action="store_true",
                    help="hide the collision geometry (group 4)")
    ap.add_argument("--no-x11", action="store_true",
                    help="do not force GLFW and Qt onto X11 under a Wayland "
                         "session (see the note at the top of this file -- the "
                         "Wayland GLFW build segfaults with mujoco.viewer here)")
    ap.add_argument("--depth-range", type=float, nargs=2, default=(0.3, 1.6),
                    metavar=("NEAR", "FAR"), help="m, for the depth colour map")
    ap.add_argument("--stills", default=None, metavar="PNG",
                    help="no windows: write one combined image here and stop")
    ap.add_argument("--plan", action="store_true",
                    help="run the whole thing: read the head camera's depth, turn "
                         "it into obstacles, search for a pose the wrist camera "
                         "can see the plate from, fly the arm there, and animate it")
    ap.add_argument("--replay-s", type=float, default=4.0, metavar="S",
                    help="--plan: how long the animated move takes")
    args = ap.parse_args()

    path, frames = AS.build(fixture_xy=tuple(args.fixture_xy),
                            fixture_yaw=args.fixture_yaw,
                            with_plate=not args.no_plate)
    print(f"[scene] {path}")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    set_arm(model, data, args.start)
    where = {"rest": "the rest pose, hanging at the robot's side",
             "home": "the model's home keyframe",
             "zero": "the all-zero command pose"}[args.start]
    print(f"[scene] arm at {where}")
    report(model, data, frames)

    traj, plan = None, None
    if args.plan:
        path, frames, model, data, traj, plan = run_plan(
            args, model, data, frames)

    import cv2
    show_col = not args.no_collision
    hand = mujoco.Renderer(model, height=AS.CAM_H, width=AS.CAM_W)
    head = mujoco.Renderer(model, height=AS.CAM_H, width=AS.CAM_W)
    head_d = mujoco.Renderer(model, height=AS.CAM_H, width=AS.CAM_W)
    head_d.enable_depth_rendering()

    def shoot():
        for r in (hand, head, head_d):
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = 0
        # The collision geometry is group 4, which is off in a default render.
        for r, cam in ((hand, "hand_cam"), (head, AS.HEAD_CAM)):
            r._scene_option.geomgroup[COLLISION_GROUP] = 1 if show_col else 0
            r.update_scene(data, camera=cam)
        head_d._scene_option.geomgroup[COLLISION_GROUP] = 0
        head_d.update_scene(data, camera=AS.HEAD_CAM)
        a = cv2.cvtColor(hand.render().copy(), cv2.COLOR_RGB2BGR)
        b = cv2.cvtColor(head.render().copy(), cv2.COLOR_RGB2BGR)
        z = head_d.render().copy()
        c = depth_colour(z, *args.depth_range)
        draw_label(a, f"WRIST D405   {AS.CAM_W}x{AS.CAM_H}  fovy {AS.D405_FOVY_DEG:.0f}")
        draw_label(b, f"HEAD CAM     {AS.CAM_W}x{AS.CAM_H}")
        near, far = args.depth_range
        seen = z[(z > near) & (z < far)]
        draw_label(c, f"HEAD DEPTH   {near:.2f}-{far:.2f} m", 0, (0, 255, 255))
        draw_label(c, f"{100*seen.size/z.size:.0f}% of pixels carry range"
                      + (f", {seen.min():.2f}-{seen.max():.2f} m" if seen.size else ""),
                   1, (0, 255, 255))
        return a, b, c, z

    if args.stills:
        a, b, c, _ = shoot()
        cv2.imwrite(args.stills, np.hstack([a, b, c]))
        print(f"\n[stills] {args.stills}")
        return

    from mujoco import viewer as mj_viewer    # NOT `import mujoco.viewer`: that
    # rebinds `mujoco` locally for this whole function.
    keys = ("q quit   c toggle collision geometry"
            + ("   space play/pause the move   r restart it" if traj else ""))
    print(f"\n[keys] focus an image window:  {keys}")
    step = max(1, int(round(len(traj) / max(args.replay_s, 0.1) / 30.0))) if traj else 1
    i, playing = 0, bool(traj)
    with mj_viewer.launch_passive(model, data, show_left_ui=False,
                                  show_right_ui=False) as viewer:
        viewer.opt.geomgroup[COLLISION_GROUP] = 1 if show_col else 0
        viewer.cam.lookat[:] = frames["T_world_plate"][:3, 3]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.4, 150, -20
        while viewer.is_running():
            if traj:
                AS.set_arm_q(model, data, traj[min(i, len(traj) - 1)])
            mujoco.mj_forward(model, data)
            viewer.sync()
            a, b, c, _ = shoot()
            if traj:
                frac = min(i, len(traj) - 1) / max(len(traj) - 1, 1)
                draw_label(a, f"blind move {100*frac:3.0f}%"
                              + ("" if playing else "   PAUSED"), 1, (0, 220, 255))
            cv2.imshow("wrist D405", a)
            cv2.imshow("head camera", b)
            cv2.imshow("head depth", c)
            k = cv2.waitKey(30) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("c"):
                show_col = not show_col
                viewer.opt.geomgroup[COLLISION_GROUP] = 1 if show_col else 0
            elif k == ord(" ") and traj:
                playing = not playing
            elif k == ord("r") and traj:
                i, playing = 0, True
            if traj and playing:
                i += step
                if i >= len(traj) + 30:     # hold at the end, then loop
                    i = 0
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
