#!/usr/bin/env python3
"""Open scene.xml in the MuJoCo viewer, with a second window showing both wrist cameras.

    ~/miniforge3/envs/tv/bin/python g1_wristcam_scene/view_scene.py
    ~/miniforge3/envs/tv/bin/python g1_wristcam_scene/view_scene.py --snapshot out/   # no GUI

In the viewer, ] and [ cycle the view through the cameras (left_wrist_cam,
right_wrist_cam), the Control panel drives the position servos, and key 4 shows
the sites ({side}_tcp, {side}_wrist_cam_optical). Depth from --snapshot is planar
depth in metres.
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")  # cv2's Qt ships no Wayland plugin
import cv2  # noqa: E402
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

SCENE = Path(__file__).resolve().parent / "scene.xml"
CAMS = ("left_wrist_cam", "right_wrist_cam")     # window order: left image on the left
CAM_HZ = 30.0


def render_cams(renderer, data):
    frames = []
    for cam in CAMS:
        renderer.update_scene(data, camera=cam)
        frames.append(renderer.render()[..., ::-1])
    return np.hstack(frames)


def snapshot(model, data, out):
    out.mkdir(parents=True, exist_ok=True)
    w, h = model.cam_resolution[model.camera(CAMS[0]).id]
    with mujoco.Renderer(model, h, w) as r:
        for cam in CAMS:
            r.update_scene(data, camera=cam)
            cv2.imwrite(str(out / f"{cam}_rgb.png"), r.render()[..., ::-1])
            r.enable_depth_rendering()
            r.update_scene(data, camera=cam)
            depth = r.render()
            r.disable_depth_rendering()
            np.save(out / f"{cam}_depth.npy", depth)
            vis = np.clip(depth / 1.0, 0, 1)
            cv2.imwrite(str(out / f"{cam}_depth.png"),
                        cv2.applyColorMap((255 * (1 - vis)).astype(np.uint8), cv2.COLORMAP_JET))

    overview = mujoco.MjvCamera()
    overview.lookat[:] = [0.3, 0.0, 0.85]
    overview.distance, overview.azimuth, overview.elevation = 1.6, 140, -20
    opt = mujoco.MjvOption()
    opt.sitegroup[4] = 1
    with mujoco.Renderer(model, 720, 1280) as r:
        r.update_scene(data, camera=overview, scene_option=opt)
        cv2.imwrite(str(out / "overview.png"), r.render()[..., ::-1])
    print(f"Saved {', '.join(CAMS)} rgb/depth and overview.png to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, help="render images into this folder and exit")
    ap.add_argument("--no-cam-window", action="store_true")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    if args.snapshot:
        snapshot(model, data, args.snapshot)
        return

    w, h = model.cam_resolution[model.camera(CAMS[0]).id]
    renderer = None if args.no_cam_window else mujoco.Renderer(model, h, w)
    title = f"{' | '.join(CAMS)} ({w}x{h} each)"

    with mujoco.viewer.launch_passive(model, data) as viewer:
        wall0, sim0, next_cam = time.perf_counter(), data.time, 0.0
        while viewer.is_running():
            # Step until sim time catches up with wall time, then draw once.
            target = sim0 + (time.perf_counter() - wall0)
            with viewer.lock():
                while data.time < target:
                    mujoco.mj_step(model, data)
            viewer.sync()

            if renderer is not None and data.time >= next_cam:
                cv2.imshow(title, render_cams(renderer, data))
                cv2.waitKey(1)
                next_cam = data.time + 1.0 / CAM_HZ
            time.sleep(1.0 / 240)

    if renderer is not None:
        renderer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
