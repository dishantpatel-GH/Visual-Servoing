#!/usr/bin/env python3
"""
viser_real_scene.py -- the REAL robot's world in a browser: the robot at its
measured joint angles, the obstacles its own head camera can see, and the
tibial plate where FoundationPose found it.

Nothing here is simulated. Every number comes off the hardware:

    joint angles   robot/read_joint_state.py          (rt/lowstate, read-only)
    depth + colour scripts/capture_head_cam.py        (the head D435i)
    plate pose     third_party/FoundationPose/fp_headcam_tibial_plate.py

    ~/miniforge3/envs/curobo/bin/python teleop/viser_real_scene.py
    ... --no-mask        # show the arm in the cloud, to see what masking does
    ... --voxels         # the cuRobo ESDF the planner would actually query

Everything is drawn in the PELVIS frame, which is cuRobo's base frame, so what
you see is what the planner sees.

The one number that is NOT measured
-----------------------------------
The head camera's extrinsic. It is taken from the `d435_link` body in Unitree's
own G1 model -- a real mounting transform, not a guess -- and then moved by the
measured waist angles, since the camera rides on the torso. But it has never
been hand-eye calibrated on this robot, and `d435_link` is the camera body
frame while the plate pose is in the COLOUR optical frame, which on a D435i
sits roughly 15 mm to the side of it. So expect a couple of centimetres of
error between the plate drawn here and the real plate. --cam-offset nudges it.

That is the same error budget the visual servo already exists to absorb: this
view is for checking that the scene is sane and the plan is sensible, not for
open-loop accuracy.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DEF_JOINTS = os.path.join(ROOT, "data", "real_scene", "joint_state.json")
DEF_CAPTURE = os.path.join(ROOT, "data", "real_scene", "scene")
DEF_PLATE = os.path.join(ROOT, "data", "poses", "tibial_plate_head.json")
PLATE_MESH = os.path.join(ROOT, "perception", "assets", "tibial_plate_6.ply")
FIXTURE_MESH = os.path.join(ROOT, "perception", "assets", "tibial_fixture.ply")


# ---------------------------------------------------------------------------
# the measured world
# ---------------------------------------------------------------------------

def load_joints(path):
    with open(path) as f:
        d = json.load(f)
    print("[joints] %s, mode_machine %s, worst tremor %.3f deg"
          % (os.path.relpath(path, ROOT), d.get("mode_machine"),
             d.get("max_spread_deg", float("nan"))))
    return d["q"]


def load_capture(prefix, frame=0):
    import cv2
    prefix = prefix[:-4] if prefix.endswith(".npz") else prefix
    z = np.load(prefix + ".npz", allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    depth = z["depth"][frame].astype(np.float32) * float(meta["depth_scale"])
    K = np.asarray(z["K"], float)
    jpg = os.path.join(prefix + "_colour", "%03d.jpg" % frame)
    colour = cv2.imread(jpg) if os.path.exists(jpg) else None
    print("[depth]  %s frame %d, %dx%d, %.1f%% valid, %s"
          % (os.path.relpath(prefix, ROOT), frame, depth.shape[1],
             depth.shape[0], 100 * (depth > 0).mean(), meta["model"]))
    return depth, K, colour, meta


def load_plate(path):
    with open(path) as f:
        d = json.load(f)
    T = np.asarray(d["T_cam_obj"], float)
    st = d.get("stats", {})
    print("[plate]  %s at %s mm in the head camera frame; %s of %s poses "
          "agreed, spread %s mm"
          % (d.get("object"), d.get("position_mm"), st.get("inliers"),
             st.get("valid_poses"), st.get("translation_std_mm")))
    return T, d


def head_cam_in_pelvis(q, cam_offset=(0.0, 0.0, 0.0)):
    """
    Where the head camera is, in the pelvis frame, at the MEASURED joints.

    Uses MuJoCo only as a kinematics engine -- the link geometry is Unitree's,
    the joint values are the robot's. The camera hangs off the torso, so the
    waist angles matter and a fixed transform would be wrong.
    """
    import mujoco
    from teleop import approach_scene as AS

    model = mujoco.MjModel.from_xml_path(str(AS.BASE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    for name, v in q.items():
        try:
            data.qpos[model.jnt_qposadr[model.joint(name).id]] = float(v)
        except (KeyError, ValueError):
            pass
    mujoco.mj_forward(model, data)

    T_world_cam = AS.camera_pose(model, data, AS.HEAD_CAM)
    pid = model.body("pelvis").id
    T_world_pelvis = np.eye(4)
    T_world_pelvis[:3, :3] = data.xmat[pid].reshape(3, 3)
    T_world_pelvis[:3, 3] = data.xpos[pid]

    T = np.linalg.inv(T_world_pelvis) @ T_world_cam
    T[:3, 3] += np.asarray(cam_offset, float)
    return T, model, data


def backproject(depth, K, colour=None, stride=1, zmax=2.5):
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[::stride, ::stride]
    ok = (d > 0.05) & (d < zmax)
    u, v, d = u[ok].astype(np.float32), v[ok].astype(np.float32), d[ok]
    P = np.stack([(u - K[0, 2]) * d / K[0, 0],
                  (v - K[1, 2]) * d / K[1, 1], d], axis=1)
    if colour is None:
        return P, None
    c = colour[::stride, ::stride][ok][:, ::-1]      # BGR -> RGB
    return P, c.astype(np.uint8)


def transform(T, P):
    return P @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--joints", default=DEF_JOINTS)
    p.add_argument("--capture", default=DEF_CAPTURE)
    p.add_argument("--plate", default=DEF_PLATE)
    p.add_argument("--frame", type=int, default=0, help="which captured frame")
    p.add_argument("--stride", type=int, default=2,
                   help="point cloud decimation")
    p.add_argument("--no-mask", action="store_true",
                   help="do NOT remove the robot from the depth")
    p.add_argument("--voxels", action="store_true",
                   help="also draw the cuRobo ESDF's occupied voxels")
    p.add_argument("--cam-offset", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   metavar=("X", "Y", "Z"),
                   help="nudge the head camera extrinsic, metres, camera frame")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    import viser
    import trimesh
    from viser.extras import ViserUrdf
    from teleop import curobo_robot as CR

    q = load_joints(args.joints)
    depth, K, colour, meta = load_capture(args.capture, args.frame)
    T_cam_plate, plate_meta = load_plate(args.plate)
    T_pelvis_cam, model, data = head_cam_in_pelvis(q, args.cam_offset)
    print("[frame]  head camera in pelvis: t = %s m"
          % np.round(T_pelvis_cam[:3, 3], 4))

    # --- remove the robot from its own depth -------------------------------
    n_masked = 0
    if not args.no_mask:
        from teleop import curobo_esdf as CE
        masker = CE.RobotMasker()
        qfull = dict(q)
        for j in masker.joint_names:                 # Dex1 fingers are not on
            qfull.setdefault(j, 0.0)                 # rt/lowstate
        depth_masked, robot_px = masker.mask(depth, K, T_pelvis_cam, qfull)
        n_masked = int(robot_px.sum())
        print("[mask]   %d of %d valid pixels were the robot (%.1f%%)"
              % (n_masked, int((depth > 0).sum()),
                 100.0 * n_masked / max(int((depth > 0).sum()), 1)))
    else:
        depth_masked = depth

    P_cam, C = backproject(depth_masked, K, colour, args.stride)
    P = transform(T_pelvis_cam, P_cam)
    print("[cloud]  %d points in the pelvis frame" % len(P))

    T_pelvis_plate = T_pelvis_cam @ T_cam_plate
    print("[plate]  in the pelvis frame: t = %s m"
          % np.round(T_pelvis_plate[:3, 3], 4))

    # --- viser --------------------------------------------------------------
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")
    server.scene.world_axes.visible = True

    urdf = ViserUrdf(server, CR.URDF_OUT, root_node_name="/robot")
    names = urdf.get_actuated_joint_names()
    cfg = np.array([float(q.get(n, 0.0)) for n in names])
    urdf.update_cfg(cfg)
    missing = [n for n in names if n not in q]
    print("[robot]  %d actuated joints posed; %d not in lowstate (left at 0): %s"
          % (len(names), len(missing), missing))

    server.scene.add_point_cloud(
        "/depth", points=P.astype(np.float32),
        colors=C if C is not None else (150, 150, 150),
        point_size=0.004, point_shape="rounded")

    for name, mesh_path, T, colr in (
            ("/plate", PLATE_MESH, T_pelvis_plate, (60, 220, 90)),):
        if not os.path.exists(mesh_path):
            print("[mesh]   missing %s" % mesh_path)
            continue
        mesh = trimesh.load(mesh_path, force="mesh")
        mesh.visual.vertex_colors = np.tile(
            np.array(colr + (255,), np.uint8), (len(mesh.vertices), 1))
        server.scene.add_mesh_trimesh(name, mesh,
                                      position=T[:3, 3],
                                      wxyz=_wxyz(T[:3, :3]))
        server.scene.add_frame(name + "/axes", axes_length=0.05,
                               axes_radius=0.002)

    server.scene.add_frame("/head_cam", axes_length=0.08, axes_radius=0.003,
                           position=T_pelvis_cam[:3, 3],
                           wxyz=_wxyz(T_pelvis_cam[:3, :3]))
    h, w = depth.shape
    server.scene.add_camera_frustum(
        "/head_cam/frustum",
        fov=2 * np.arctan(h / (2 * K[1, 1])), aspect=w / h, scale=0.12,
        color=(255, 170, 0), position=(0, 0, 0), wxyz=(1, 0, 0, 0))

    if args.voxels:
        _add_voxels(server, depth_masked, K, T_pelvis_cam)

    print("\n  open  http://localhost:%d  (ctrl-c to stop)\n" % args.port)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


def _wxyz(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(np.asarray(R, float)).as_quat()
    return np.array([w, x, y, z])


def _add_voxels(server, depth, K, T_pelvis_cam):
    """The occupied ESDF voxels -- literally what the planner collides against."""
    import trimesh
    from teleop import curobo_esdf as CE

    centre = np.nanmean(
        transform(T_pelvis_cam, backproject(depth, K, stride=4)[0]), axis=0)
    m = CE.HeadCamEsdf(depth.shape, offset=np.zeros(3), centre=tuple(centre))
    m.integrate(depth, K, T_pelvis_cam)
    pts = m.occupied_points(budget=200000)
    print("[esdf]   %d occupied-surface samples" % len(pts))
    if len(pts):
        box = trimesh.creation.box(extents=(0.01, 0.01, 0.01))
        server.scene.add_batched_meshes_trimesh(
            "/esdf", box, batched_positions=pts.astype(np.float32),
            batched_wxyzs=np.tile(np.array([1.0, 0, 0, 0], np.float32),
                                  (len(pts), 1)))


if __name__ == "__main__":
    main()
