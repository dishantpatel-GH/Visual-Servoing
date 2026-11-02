#!/usr/bin/env python3
"""Render the VS scene from every camera to sim/renders/*.png"""
import os, numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
from pathlib import Path
from PIL import Image

ROOT = Path("/home/dishant/Documents/Mujoco_VS")
XML  = ROOT/"sim/g1_vs_scene.xml"
OUTD = ROOT/"sim/renders"; OUTD.mkdir(parents=True, exist_ok=True)

m = mujoco.MjModel.from_xml_path(str(XML)); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0) if m.nkey else mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)
print(f"model ok: nq={m.nq} nv={m.nv} nu={m.nu} ncam={m.ncam} nkey={m.nkey}")

def shot(name, cam, W, H, opt=None):
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    with mujoco.Renderer(m, height=H, width=W) as r:
        r.update_scene(d, camera=cid, scene_option=opt) if opt else r.update_scene(d, camera=cid)
        Image.fromarray(r.render()).save(OUTD/f"{name}.png")
    print(f"  {name}.png ({W}x{H})")

for c, W, H in [("overview",1280,960), ("front",1280,960),
                ("head_cam",640,480), ("wrist_cam_right",640,480), ("wrist_cam_left",640,480)]:
    shot(c, c, W, H)

# close-up of the wrist mount: the collar on the seam, the D405, and the green
# TCP site marking the centre of the pre-grasp volume
W = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = d.xpos[W] + d.xmat[W].reshape(3,3) @ np.array([0.10, 0.03, 0.0])
cam.distance, cam.azimuth, cam.elevation = 0.42, 60, -10
opt = mujoco.MjvOption(); opt.sitegroup[3] = 1
with mujoco.Renderer(m, height=720, width=960) as r:
    r.update_scene(d, camera=cam, scene_option=opt)
    Image.fromarray(r.render()).save(OUTD/"wrist_mount.png")
print("  wrist_mount.png (960x720)")

# depth from the wrist camera -- what FoundationPose actually consumes
cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam_right")
with mujoco.Renderer(m, height=480, width=640) as r:
    r.enable_depth_rendering(); r.update_scene(d, camera=cid)
    z = r.render()
valid = (z > 0.07) & (z < 0.50)        # D405 valid depth window
vis = np.zeros((*z.shape, 3), np.uint8)
zc = np.clip((z - 0.07)/(0.50 - 0.07), 0, 1)
vis[...,0] = (255*(1-zc)).astype(np.uint8); vis[...,2] = (255*zc).astype(np.uint8)
vis[~valid] = (40,40,40)
Image.fromarray(vis).save(OUTD/"wrist_cam_right_depth.png")
print(f"  wrist_cam_right_depth.png  ({100*valid.mean():.0f}% of pixels inside D405 7-50cm window)")
print("done ->", OUTD)
