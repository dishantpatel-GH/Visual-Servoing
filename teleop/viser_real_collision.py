#!/usr/bin/env python3
"""
viser_real_collision.py -- the COLLISION world, not the pretty one.

viser_real_scene.py draws what the camera saw. This draws what cuRobo actually
collides against, which is a different thing and the one that decides whether
a plan is safe:

    robot spheres   the 461-sphere model of the robot, posed at the measured
                    joint angles. The planner knows no other robot.
    ESDF voxels     the occupied voxels built from the head camera's depth,
                    after the robot has been masked out of it.
    table slab      one analytic cuboid standing in for the whole table.
    plate           where FoundationPose put it, for reference only -- it is
                    NOT an obstacle.

    ~/miniforge3/envs/curobo/bin/python teleop/viser_real_collision.py

Why the table slab exists
-------------------------
The head camera sees the table out to about +/-0.85 m either side, because
that is where its field of view ends, not where the table ends. The depth map
therefore reports free space beside the table, and a planner is perfectly
entitled to route the arm out through that "gap" and into the real table. No
amount of extra depth fixes it from this one viewpoint; the table has to be
declared to continue. --half-y and --x-far set how far.

Toggle each layer in the GUI panel.
"""

import argparse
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


def robot_spheres(masker, q):
    """
    The robot's collision spheres in the pelvis frame, as (N,4) xyz+radius.

    Taken from the RobotMasker's own kinematics rather than building a second
    one: it is already the full unlocked robot, and reusing it guarantees the
    spheres drawn here are exactly the spheres used to mask the depth.
    """
    import torch
    from curobo.types import JointState

    kin = masker.seg.kinematics
    names = list(kin.joint_names)
    qv = torch.tensor([[float(q.get(n, 0.0)) for n in names]],
                      dtype=torch.float32, device="cuda:0")
    out = kin.compute_kinematics(JointState.from_position(qv, joint_names=names))
    return out.robot_spheres.squeeze().view(-1, 4).detach().cpu().numpy()


def add_spheres(server, name, sph, color, opacity=0.55):
    """Draw (N,4) spheres with one batched call per distinct radius."""
    import trimesh
    unit = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    unit.visual.vertex_colors = np.tile(
        np.array(list(color) + [255], np.uint8), (len(unit.vertices), 1))
    pos = sph[:, :3].astype(np.float32)
    scl = sph[:, 3].astype(np.float32)
    h = server.scene.add_batched_meshes_trimesh(
        name, unit, batched_positions=pos,
        batched_wxyzs=np.tile(np.array([1.0, 0, 0, 0], np.float32),
                              (len(sph), 1)),
        batched_scales=scl)
    return h


def spheres_along(masker, q, names, traj):
    """Collision spheres for every step of a trajectory, in one batched FK."""
    import torch
    from curobo.types import JointState

    kin = masker.seg.kinematics
    jn = list(kin.joint_names)
    base = np.array([float(q.get(n, 0.0)) for n in jn])
    Q = np.tile(base, (len(traj), 1))
    for i, n in enumerate(jn):
        if n in names:
            Q[:, i] = traj[:, names.index(n)]
    qv = torch.tensor(Q, dtype=torch.float32, device="cuda:0")
    out = kin.compute_kinematics(JointState.from_position(qv, joint_names=jn))
    S = out.robot_spheres.detach().cpu().numpy()
    return S.reshape(len(traj), -1, 4)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--joints", default=DEF_JOINTS)
    p.add_argument("--capture", default=DEF_CAPTURE)
    p.add_argument("--plate", default=DEF_PLATE)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--half-y", type=float, default=1.2,
                   help="half width of the table slab, metres")
    p.add_argument("--x-far", type=float, default=1.5,
                   help="how far forward the table slab reaches, metres")
    p.add_argument("--thickness", type=float, default=0.10,
                   help="real table thickness, metres (measured: 10 cm)")
    p.add_argument("--plan", default=None, metavar="JSON",
                   help="a plan from viser_real_approach.py --plan-only; the "
                        "collision spheres are animated along it so you can "
                        "see the route against the geometry it was planned "
                        "against -- or NOT planned against")
    p.add_argument("--obstacle-margin", type=float, default=0.015,
                   help="grow every mapped surface, and the table boxes, by "
                        "this many metres")
    p.add_argument("--voxel-stride", type=int, default=1,
                   help="draw every Nth occupied voxel (3 is much lighter)")
    p.add_argument("--cam-offset", type=float, nargs=3, default=(0, 0, 0))
    p.add_argument("--port", type=int, default=8082)
    args = p.parse_args()

    import trimesh
    import viser

    from teleop import curobo_esdf as CE

    q = load_joints(args.joints)
    depth, K, colour, meta = load_capture(args.capture, args.frame)
    T_cam_plate, _ = load_plate(args.plate)
    T_pc, _, _ = head_cam_in_pelvis(q, args.cam_offset)
    T_pelvis_plate = T_pc @ T_cam_plate

    masker = CE.RobotMasker()
    qfull = dict(q)
    for j in masker.joint_names:
        qfull.setdefault(j, 0.0)
    depth_masked, robot_px = masker.mask(depth, K, T_pc, qfull)
    print("[mask]   %d pixels removed as robot" % int(robot_px.sum()))

    P = transform(T_pc, backproject(depth_masked, K, stride=2)[0])

    wings, tinfo = CE.table_extension(P, half_y=args.half_y,
                                      x_far=args.x_far,
                                      thickness=args.thickness,
                                      margin=args.obstacle_margin)
    print("[table]  plane tilt %.2f deg, %d inliers" % (tinfo["tilt_deg"],
                                                        tinfo["inliers"]))
    print("[table]  OBSERVED by the camera   x %.2f..%.2f   y %.2f..%.2f"
          % (*tinfo["observed_x"], *tinfo["observed_y"]))
    for part in tinfo["parts"]:
        print("[table]  wing %-16s dims %.2f x %.2f x %.2f  at %s"
              % (part["name"], *part["dims"], np.round(part["centre"], 2)))

    emap = CE.HeadCamEsdf(depth_masked.shape, offset=np.zeros(3),
                          centre=tuple(np.nanmean(P, axis=0)),
                          inflate=args.obstacle_margin)
    emap.integrate(depth_masked, K, T_pc)
    occ = emap.occupied_points(budget=300000)
    print("[esdf]   %d occupied voxels, %d surface samples drawn"
          % (emap.occupied_voxel_count(), len(occ[::args.voxel_stride])))

    sph = robot_spheres(masker, qfull)

    traj = plan = None
    sph_traj = None
    if args.plan:
        with open(args.plan) as f:
            plan = json.load(f)
        traj = np.asarray(plan["trajectory"], float)
        sph_traj = spheres_along(masker, qfull, plan["joint_names"], traj)
        print("[plan]   %s: %d steps, planned against obstacles=%s on %s"
              % (os.path.relpath(args.plan, ROOT), len(traj),
                 plan.get("obstacles"), plan.get("created")))
    print("[robot]  %d collision spheres, r %.1f-%.1f mm"
          % (len(sph), 1000 * sph[:, 3].min(), 1000 * sph[:, 3].max()))

    # ---- draw ---------------------------------------------------------------
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")
    server.scene.world_axes.visible = True

    h_sph = add_spheres(server, "/collision/robot_spheres", sph, (80, 150, 255))

    vox = occ[::args.voxel_stride]
    cube = trimesh.creation.box(extents=(0.01, 0.01, 0.01))
    cube.visual.vertex_colors = np.tile(
        np.array([235, 70, 70, 255], np.uint8), (len(cube.vertices), 1))
    h_vox = server.scene.add_batched_meshes_trimesh(
        "/collision/esdf", cube, batched_positions=vox.astype(np.float32),
        batched_wxyzs=np.tile(np.array([1.0, 0, 0, 0], np.float32),
                              (len(vox), 1)))

    slab_handles = []
    for part in tinfo["parts"]:
        box = trimesh.creation.box(extents=part["dims"])
        box.visual.vertex_colors = np.tile(
            np.array([235, 180, 60, 90], np.uint8), (len(box.vertices), 1))
        slab_handles.append(server.scene.add_mesh_trimesh(
            "/collision/" + part["name"], box, position=part["centre"],
            wxyz=tinfo["wxyz"]))

    P_cam, C = backproject(depth_masked, K, colour, 3)
    h_cloud = server.scene.add_point_cloud(
        "/depth", points=transform(T_pc, P_cam).astype(np.float32),
        colors=C if C is not None else (150, 150, 150), point_size=0.003)
    h_cloud.visible = False

    if os.path.exists(PLATE_MESH):
        mesh = trimesh.load(PLATE_MESH, force="mesh")
        mesh.visual.vertex_colors = np.tile(
            np.array([60, 230, 90, 255], np.uint8), (len(mesh.vertices), 1))
        server.scene.add_mesh_trimesh("/plate", mesh,
                                      position=T_pelvis_plate[:3, 3],
                                      wxyz=_wxyz(T_pelvis_plate[:3, :3]))

    with server.gui.add_folder("collision layers"):
        c1 = server.gui.add_checkbox("robot spheres (%d)" % len(sph), True)
        c2 = server.gui.add_checkbox("ESDF voxels (%d)" % len(vox), True)
        c3 = server.gui.add_checkbox("table wings (%d)" % len(slab_handles), True)
        c4 = server.gui.add_checkbox("raw depth cloud", False)
        for handles, chk in (([h_sph], c1), ([h_vox], c2),
                             (slab_handles, c3), ([h_cloud], c4)):
            def _mk(hs, c):
                @c.on_update
                def _(_e):
                    for h in hs:
                        h.visible = c.value
            _mk(handles, chk)
    server.gui.add_markdown(
        "**table seen by the camera** x %.2f..%.2f, y %.2f..%.2f\n\n"
        "**wings cover the rest** out to y +/-%.2f, x %.2f\n\n"
        "Only the UNSEEN table is boxed. The seen part stays as depth, so the "
        "fixture and plate standing on it are not swallowed."
        % (*tinfo["observed_x"], *tinfo["observed_y"], args.half_y, args.x_far))

    slider = playing = None
    if sph_traj is not None:
        with server.gui.add_folder("planned motion"):
            server.gui.add_markdown(
                "**%d steps**, goal %.0f mm / az %+.0f / el %+.0f\n\n"
                "planned against **%s**%s"
                % (len(traj), plan["key"]["range_mm"],
                   plan["key"]["azimuth_deg"], plan["key"]["elevation_deg"],
                   plan.get("obstacles"),
                   "  (the out-of-view table was NOT in that model)"
                   if "wing" not in json.dumps(plan)[:0] else ""))
            slider = server.gui.add_slider("step", min=0, max=len(traj) - 1,
                                           step=1, initial_value=0)
            playing = server.gui.add_checkbox("play", True)

            def _show(i):
                s_i = sph_traj[int(i)]
                h_sph.batched_positions = s_i[:, :3].astype(np.float32)
                h_sph.batched_scales = s_i[:, 3].astype(np.float32)

            @slider.on_update
            def _(_e):
                _show(slider.value)
            _show(0)

    print("\n  open  http://localhost:%d   (ctrl-c to stop)\n" % args.port)
    try:
        while True:
            if slider is not None and playing is not None and playing.value:
                slider.value = (slider.value + 1) % len(traj)
                time.sleep(0.09)
            else:
                time.sleep(0.3)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
