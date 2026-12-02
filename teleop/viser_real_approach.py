#!/usr/bin/env python3
"""
viser_real_approach.py -- plan the approach on the REAL robot's world and show
it in a browser. Plans only; nothing is sent to the robot.

Builds the same scene as viser_real_scene.py -- measured joints, the head
camera's own depth as obstacles, the plate where FoundationPose put it -- then
asks cuRobo for a pose the right wrist camera can see the plate from and a
route to it, and animates the route with a slider.

    ~/miniforge3/envs/curobo/bin/python teleop/viser_real_approach.py
    ... --obstacles boxes    # the fitted-cuboid model instead of the ESDF
    ... --no-retract         # do not pre-move the arm away from the body

NOTHING IS COMMANDED. There is no publisher in this process. The trajectory is
written to data/real_scene/approach_plan.json for a separate, deliberate step
to execute.

The retract step
----------------
The arm's measured start pose can be folded against the torso, close enough
that cuRobo's spheres already overlap. A planner cannot start from a state it
considers in collision, so if the start is in collision this first moves the
arm a little away from the body -- shoulder roll outward, elbow unchanged --
and plans from there. The retract is itself checked for collision, and the
whole thing is reported, because an arm that has to move before it can plan is
something the operator should know about rather than discover.
"""

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from teleop.viser_real_scene import (            # noqa: E402
    DEF_CAPTURE, DEF_JOINTS, DEF_PLATE, PLATE_MESH, backproject,
    head_cam_in_pelvis, load_capture, load_joints, load_plate, transform, _wxyz)

OUT_PLAN = os.path.join(ROOT, "data", "real_scene", "approach_plan.json")


def arm_q(q_dict, names):
    return np.array([float(q_dict.get(n, 0.0)) for n in names])


def sphere_report(app, q_arm, label):
    """Self/world collision state of one arm configuration, as cuRobo sees it."""
    import torch
    from curobo.types import JointState

    k = app.ik.kinematics if hasattr(app.ik, "kinematics") else None
    if k is None:
        return None
    js = JointState.from_position(
        torch.tensor(q_arm, dtype=torch.float32, device="cuda:0").view(1, -1),
        joint_names=app.joint_names)
    out = k.compute_kinematics(js)
    sph = out.robot_spheres.squeeze().view(-1, 4).detach().cpu().numpy()
    return sph


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--joints", default=DEF_JOINTS)
    p.add_argument("--capture", default=DEF_CAPTURE)
    p.add_argument("--plate", default=DEF_PLATE)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--obstacles", choices=("esdf", "boxes"), default="esdf")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--tries", type=int, default=40,
                   help="how many reachable goal poses to attempt a route to. "
                        "plan_approach ranks by joint-limit margin, NOT by "
                        "clearance, so with the table modelled the first "
                        "dozen can all sit in the same tight corner")
    p.add_argument("--retract-if-stuck", action="store_true",
                   help="if planning from the measured pose fails outright, "
                        "roll the shoulder out by --retract-deg and retry")
    p.add_argument("--retract-deg", type=float, default=12.0,
                   help="how far to roll the shoulder outward if the start "
                        "pose is in collision")
    p.add_argument("--plan-only", action="store_true",
                   help="plan, write the json, exit. cuRobo's planner needs "
                        "~6.7 GB and an 8 GB card cannot also hold a viewer, "
                        "so plan first and replay second")
    p.add_argument("--replay", action="store_true",
                   help="do not plan: load the json a --plan-only run wrote "
                        "and just animate it. Builds no planner, so it is "
                        "cheap enough to run beside the other views")
    p.add_argument("--no-table", action="store_true",
                   help="do NOT extend the table past the camera's field of "
                        "view (the arm may then plan through the real table)")
    p.add_argument("--half-y", type=float, default=1.2,
                   help="half width of the extended table slab, metres")
    p.add_argument("--x-far", type=float, default=1.5)
    p.add_argument("--obstacle-margin", type=float, default=0.015,
                   help="grow every mapped surface by this many metres, and "
                        "raise the table's top face and pull its near edge in "
                        "by the same. The real gripper grazed the table at 0, "
                        "so the modelled world has to sit proud of the "
                        "measured one")
    p.add_argument("--table-thickness", type=float, default=0.10,
                   help="real table thickness, metres (measured: 10 cm)")
    p.add_argument("--cam-offset", type=float, nargs=3, default=(0, 0, 0))
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--out", default=OUT_PLAN)
    args = p.parse_args()

    import torch
    import trimesh
    import viser
    from viser.extras import ViserUrdf

    from teleop import approach_scene as AS
    from teleop import curobo_approach as CA
    from teleop import curobo_robot as CR

    # ---- the measured world ------------------------------------------------
    q = load_joints(args.joints)
    depth, K, colour, meta = load_capture(args.capture, args.frame)
    T_cam_plate, _ = load_plate(args.plate)
    T_pelvis_cam, _, _ = head_cam_in_pelvis(q, args.cam_offset)
    T_pelvis_plate = T_pelvis_cam @ T_cam_plate
    offset = CA.pelvis_offset(AS.BASE_XML)
    # curobo_approach works in "MuJoCo world" = pelvis + offset
    T_world_plate = T_pelvis_plate.copy()
    T_world_plate[:3, 3] += offset
    print("[plate]  pelvis frame %s m" % np.round(T_pelvis_plate[:3, 3], 4))

    # ---- obstacles, from the robot's own camera ----------------------------
    from teleop import curobo_esdf as CE
    masker = CE.RobotMasker()
    qfull = dict(q)
    for j in masker.joint_names:
        qfull.setdefault(j, 0.0)
    depth_masked, robot_px = masker.mask(depth, K, T_pelvis_cam, qfull)
    print("[mask]   %d pixels were the robot" % int(robot_px.sum()))

    # The table continues past the camera's field of view. Without saying so,
    # the map shows free space either side of it and the planner is entitled
    # to swing the arm out through that gap and into the real table. The slab
    # is fitted in the PELVIS frame and then shifted into cuRobo's frame.
    P_pel = transform(T_pelvis_cam, backproject(depth_masked, K, stride=4)[0])
    wings = []
    tinfo = None
    if not args.no_table:
        wings, tinfo = CE.table_extension(P_pel, half_y=args.half_y,
                                          x_far=args.x_far,
                                          thickness=args.table_thickness,
                                          margin=args.obstacle_margin)
        # NO offset shift here. cuRobo's frame IS the pelvis frame --
        # to_curobo() is world minus offset -- and these wings were fitted to
        # a cloud already in the pelvis frame. Adding the offset lifted them
        # 0.793 m, into the robot's own shoulders, where they quietly blocked
        # every plan while still looking right in the viewer (which draws the
        # pre-shift copy).
        print("[table]  observed x %.2f..%.2f y %.2f..%.2f (tilt %.2f deg); "
              "%d wings cover the unseen table out to y +/-%.2f, x %.2f"
              % (*tinfo["observed_x"], *tinfo["observed_y"],
                 tinfo["tilt_deg"], len(wings), args.half_y, args.x_far))

    scene = None
    boxes = ()
    if args.replay:
        pass                      # no obstacle model is needed just to draw
    elif args.obstacles == "esdf":
        centre = np.nanmean(P_pel, axis=0)
        emap = CE.HeadCamEsdf(depth_masked.shape, offset=offset,
                              centre=tuple(centre),
                              inflate=args.obstacle_margin)
        T_world_cam = T_pelvis_cam.copy()
        T_world_cam[:3, 3] += offset
        emap.integrate(depth_masked, K, T_world_cam)
        scene = emap.scene(extra_cuboids=wings or None)
        print("[esdf]   %d occupied voxels (every surface grown %.0f mm) "
              "+ %d table boxes"
              % (emap.occupied_voxel_count(), 1000 * args.obstacle_margin,
                 len(wings)))
    else:
        P_world = transform(T_pelvis_cam,
                            backproject(depth_masked, K, stride=2)[0]) + offset
        boxes = AS.obstacle_boxes(P_world)
        print("[boxes]  %d cuboids" % len(boxes))
        if wings:
            from curobo.scene import Scene
            cub = dict(CA.scene_from_boxes(boxes, offset)["cuboid"])
            for c in wings:
                cub[c.name] = {"dims": list(c.dims), "pose": list(c.pose)}
            scene = Scene.create({"cuboid": cub})
            boxes = ()

    # ---- replay: everything below is already decided and on disk ----------
    if args.replay:
        with open(args.out) as f:
            rec = json.load(f)
        names = rec["joint_names"]
        q_start = np.asarray(rec["q_start"], float)
        retract = (None if rec.get("q_retract") is None
                   else np.asarray(rec["q_retract"], float))
        traj = np.asarray(rec["trajectory"], float)
        res = {"key": (rec["key"]["range_mm"] / 1000.0,
                       rec["key"]["azimuth_deg"], rec["key"]["elevation_deg"]),
               "roll_deg": rec["key"]["roll_deg"],
               "margin_rad": rec["margin_rad"]}
        print("[replay] %s: %d steps, goal %.0f mm / az %+.0f / el %+.0f, "
              "obstacles %s, planned %s"
              % (os.path.relpath(args.out, ROOT), len(traj),
                 rec["key"]["range_mm"], rec["key"]["azimuth_deg"],
                 rec["key"]["elevation_deg"], rec.get("obstacles"),
                 rec.get("created")))
        return _serve(args, q, names, q_start, retract, traj, res,
                      T_pelvis_cam, T_pelvis_plate, depth_masked, K, colour,
                      tinfo)

    # ---- the planner, with the body locked where it REALLY is --------------
    lock = {}
    import yaml
    from pathlib import Path
    kin = yaml.safe_load(Path(CR.CONFIG_OUT).read_text())["kinematics"]
    for j in kin["cspace"]["joint_names"]:
        if j in CA.ARM_JOINTS:
            continue
        lock[j] = float(q.get(j, 0.0))
    print("[curobo] locking %d non-arm joints at their measured values" % len(lock))

    app = CA.CuroboApproach(boxes=boxes, scene=scene, lock=lock)
    names = app.joint_names
    q_start = arm_q(q, names)
    print("[start]  measured right arm (deg): %s"
          % np.round(np.degrees(q_start), 1))

    # ---- is the start usable? ----------------------------------------------
    # NOT with plan_to(q_start, q_start). That asks the planner for a route
    # from a state to itself, which it refuses as degenerate -- and reading
    # that refusal as "the start is in collision" sent this code off inventing
    # a retract for a problem that did not exist. Measured at the real start
    # pose: closest self-collision pair +40.3 mm (hand to hip, which is tight
    # but clear) and every one of the 189 spheres at least +218 mm outside the
    # depth obstacle field. See scripts/check_self_collision.py.
    #
    # So the start is simply used. --retract-deg still exists for a pose that
    # genuinely is stuck, but nothing is moved unless the planner actually
    # fails from where the robot is.
    q_plan_start = q_start
    retract = None

    # ---- plan ---------------------------------------------------------------
    res = CA.plan_approach(app, T_world_plate, q_plan_start,
                           tries=args.tries)
    if res is None and args.retract_if_stuck:
        roll = names.index("right_shoulder_roll_joint")
        lo, hi = app.joint_limits()
        cand = q_start.copy()
        cand[roll] = float(np.clip(q_start[roll] - np.radians(args.retract_deg),
                                   lo[roll], hi[roll]))
        print("[start]  nothing planned from the measured pose; retrying "
              "after rolling the shoulder out %.0f deg" % args.retract_deg)
        res = CA.plan_approach(app, T_world_plate, cand, tries=args.tries)
        if res is not None:
            retract, q_plan_start = cand, cand
    if res is None:
        print("[plan]   NO PLAN. The scene is still shown so you can see why.")
    traj = None if res is None else np.asarray(res["traj"], float)

    if res is not None:
        rec = dict(
            joint_names=list(names),
            q_start=[float(v) for v in q_start],
            q_retract=None if retract is None else [float(v) for v in retract],
            q_goal=[float(v) for v in np.asarray(res["q"], float).ravel()],
            trajectory=[[float(v) for v in row] for row in traj],
            key=dict(range_mm=float(res["key"][0]) * 1000,
                     azimuth_deg=float(res["key"][1]),
                     elevation_deg=float(res["key"][2]),
                     roll_deg=float(res["roll_deg"])),
            margin_rad=float(res["margin_rad"]),
            obstacles=args.obstacles,
            T_pelvis_plate=T_pelvis_plate.tolist(),
            T_pelvis_headcam=T_pelvis_cam.tolist(),
            locked_joints=lock,
            created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            note="PLANNED ONLY, never executed. teleop/viser_real_approach.py",
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rec, f, indent=2)
        print("[plan]   written %s" % os.path.relpath(args.out, ROOT))

    if args.plan_only:
        print("[plan]   --plan-only: exiting so the GPU is free. Replay with")
        print("           teleop/viser_real_approach.py --replay")
        return

    return _serve(args, q, names, q_start, retract, traj, res, T_pelvis_cam,
                  T_pelvis_plate, depth_masked, K, colour, tinfo)


def _serve(args, q, names, q_start, retract, traj, res, T_pelvis_cam,
           T_pelvis_plate, depth_masked, K, colour, tinfo):
    """Draw the scene and animate the trajectory. No cuRobo, no GPU."""
    import trimesh
    import viser
    from viser.extras import ViserUrdf
    from teleop import curobo_robot as CR

    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")

    urdf = ViserUrdf(server, CR.URDF_OUT, root_node_name="/robot")
    uj = urdf.get_actuated_joint_names()

    def pose_robot(q_arm):
        cfg = np.array([float(q.get(n, 0.0)) for n in uj])
        for i, n in enumerate(uj):
            if n in names:
                cfg[i] = float(q_arm[names.index(n)])
        urdf.update_cfg(cfg)

    pose_robot(q_start)

    P_cam, C = backproject(depth_masked, K, colour, args.stride)
    server.scene.add_point_cloud("/depth",
                                 points=transform(T_pelvis_cam, P_cam).astype(np.float32),
                                 colors=C if C is not None else (150, 150, 150),
                                 point_size=0.004, point_shape="rounded")

    if os.path.exists(PLATE_MESH):
        mesh = trimesh.load(PLATE_MESH, force="mesh")
        mesh.visual.vertex_colors = np.tile(
            np.array([60, 220, 90, 255], np.uint8), (len(mesh.vertices), 1))
        server.scene.add_mesh_trimesh("/plate", mesh,
                                      position=T_pelvis_plate[:3, 3],
                                      wxyz=_wxyz(T_pelvis_plate[:3, :3]))
    server.scene.add_frame("/head_cam", axes_length=0.08, axes_radius=0.003,
                           position=T_pelvis_cam[:3, 3],
                           wxyz=_wxyz(T_pelvis_cam[:3, :3]))

    if tinfo is not None:
        for part in tinfo["parts"]:
            tbox = trimesh.creation.box(extents=part["dims"])
            tbox.visual.vertex_colors = np.tile(
                np.array([235, 180, 60, 80], np.uint8), (len(tbox.vertices), 1))
            server.scene.add_mesh_trimesh("/table/" + part["name"], tbox,
                                          position=part["centre"],
                                          wxyz=tinfo["wxyz"])

    with server.gui.add_folder("approach"):
        txt = server.gui.add_markdown(
            "**plate** %.3f, %.3f, %.3f m\n\n**obstacles** %s"
            % (*T_pelvis_plate[:3, 3], args.obstacles))
        if traj is not None:
            slider = server.gui.add_slider("step", min=0, max=len(traj) - 1,
                                           step=1, initial_value=0)
            playing = server.gui.add_checkbox("play", True)

            @slider.on_update
            def _(_evt):
                pose_robot(traj[int(slider.value)])
        else:
            server.gui.add_markdown("**no plan** -- showing the start pose")
            slider = playing = None
    del txt

    print("\n  open  http://localhost:%d   (ctrl-c to stop)\n" % args.port)
    try:
        while True:
            if traj is not None and playing is not None and playing.value:
                slider.value = (slider.value + 1) % len(traj)
                time.sleep(0.08)
            else:
                time.sleep(0.2)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
