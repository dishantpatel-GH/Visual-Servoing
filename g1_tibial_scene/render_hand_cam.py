#!/usr/bin/env python3
"""Show the hand-facing camera: where it sits on the right gripper and what it sees,
in both keyframes (plate seated, and plate lifted for re-insertion).

    ~/miniforge3/envs/tv/bin/python g1_tibial_scene/render_hand_cam.py [--out DIR]

For each keyframe, writes to DIR (default g1_tibial_scene/renders/):
    {key}_hand_cam.png   the right_hand_cam image (848x480, D405 colour intrinsics)
    {key}_outside.png    the gripper from the robot's right, with the camera's view
                         drawn: optical axis in yellow, frustum edges in cyan
    {key}.png            the two side by side

It also prints, for a few points that matter for putting the plate back, the
pixel each lands on and whether the camera actually sees it. A point counts as
seen if nothing in the rendered depth lies more than 2 mm in front of it.
"""
import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SCENE = HERE / "scene.xml"
CAM = "right_hand_cam"

# (name, body whose frame the point is in, point in metres). Both bodies use the
# plate's CAD frame; on the fixture these are where the seated plate's points are.
POINTS = [
    ("stem tip",               "tibial_plate", (0.0, 0.0049, -0.0395)),
    ("stem front, mid-height", "tibial_plate", (0.0, 0.0140, -0.0300)),
    ("pocket rim, front",      "fixture",      (0.0, 0.0140, -0.0220)),
    ("pocket rim, back",       "fixture",      (0.0, -0.0030, -0.0220)),
    ("pocket floor",           "fixture",      (0.0, 0.0049, -0.0395)),
]


def intrinsics(model, cid):
    """fx, fy, cx, cy in OpenCV convention, from the compiled camera."""
    sens, res, ins = model.cam_sensorsize[cid], model.cam_resolution[cid], model.cam_intrinsic[cid]
    fx, fy = ins[0] / sens[0] * res[0], ins[1] / sens[1] * res[1]
    cx = res[0] / 2 - 0.5 - ins[2] / sens[0] * res[0]
    cy = res[1] / 2 - 0.5 - ins[3] / sens[1] * res[1]
    return fx, fy, cx, cy


def add_line(scn, a, b, rgba, width=2.0):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(a, float), np.asarray(b, float))
    scn.ngeom += 1


def draw_view(scn, model, data, reach=0.22):
    """Optical axis and the four frustum edges of the hand camera, `reach` metres long."""
    bid = model.body(f"{CAM}_optical").id
    o, R = data.xpos[bid], data.xmat[bid].reshape(3, 3)
    w, h = model.cam_resolution[model.camera(CAM).id]
    fx, fy, cx, cy = intrinsics(model, model.camera(CAM).id)
    add_line(scn, o, o + reach * R[:, 2], [1, 0.85, 0, 1], 3)
    for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
        d = R @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        add_line(scn, o, o + reach * d / np.linalg.norm(d), [0, 0.9, 1, 1])


def visibility(model, data, depth):
    bid = model.body(f"{CAM}_optical").id
    o, R = data.xpos[bid], data.xmat[bid].reshape(3, 3)
    fx, fy, cx, cy = intrinsics(model, model.camera(CAM).id)
    h, w = depth.shape
    rows = []
    for name, body, p in POINTS:
        b = model.body(body).id
        pw = data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.array(p)
        x, y, z = R.T @ (pw - o)
        u, v = fx * x / z + cx, fy * y / z + cy
        if z <= 0 or not (0 <= u < w and 0 <= v < h):
            rows.append(f"  {name:24s} out of frame")
            continue
        seen = depth[int(v), int(u)] > z - 0.002
        rows.append(f"  {name:24s} px ({u:5.0f}, {v:4.0f})  {z * 1000:5.0f} mm away  "
                    f"{'SEEN' if seen else 'hidden (something in front)'}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "renders")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    w, h = model.cam_resolution[model.camera(CAM).id]
    opt = mujoco.MjvOption()

    outside = mujoco.MjvCamera()
    outside.azimuth, outside.elevation, outside.distance = 90, -12, 0.62

    with mujoco.Renderer(model, h, w) as r:
        for key in ("home", "lifted"):
            mujoco.mj_resetDataKeyframe(model, data, model.key(key).id)
            mujoco.mj_forward(model, data)

            r.update_scene(data, camera=CAM)
            cam_img = r.render()[..., ::-1].copy()
            r.enable_depth_rendering()
            r.update_scene(data, camera=CAM)
            depth = r.render()
            r.disable_depth_rendering()

            tcp = data.site("right_tcp").xpos
            cam_pos = data.body(f"{CAM}_optical").xpos
            outside.lookat[:] = (tcp + cam_pos) / 2 - [0, 0, 0.03]
            r.update_scene(data, camera=outside, scene_option=opt)
            draw_view(r.scene, model, data)
            out_img = r.render()[..., ::-1].copy()

            for img, label in ((out_img, f"{key}: right gripper from the robot's right"),
                               (cam_img, f"{key}: {CAM}")):
                cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                            cv2.LINE_AA)
            cv2.imwrite(str(args.out / f"{key}_hand_cam.png"), cam_img)
            cv2.imwrite(str(args.out / f"{key}_outside.png"), out_img)
            cv2.imwrite(str(args.out / f"{key}.png"), np.hstack([out_img, cam_img]))
            print(f"{key}:")
            print("\n".join(visibility(model, data, depth)))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
