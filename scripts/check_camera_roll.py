#!/usr/bin/env python3
"""
Assert the cameras are not upside down at the working pose.

Camera roll about the optical axis is a free choice (the D405 can be rotated in
its bracket), and getting it wrong is easy to miss until you look at a render.
This measures it: the camera's image-up axis, expressed in world coordinates,
must have a positive Z component -- horizon at the top of the frame, table
below, shadows falling downward.

Run after any change to the mount angle or the up vector.
"""
import sys
from pathlib import Path
import numpy as np, mujoco

XML = Path(__file__).parent.parent/"sim/g1_vs_scene.xml"
m = mujoco.MjModel.from_xml_path(str(XML)); d = mujoco.MjData(m)
if m.nkey: mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)

bad = 0
for nm in ("wrist_cam_right_site", "wrist_cam_left_site", "head_cam_site"):
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, nm)
    R = d.site_xmat[sid].reshape(3,3)
    up, view = R[:,1], -R[:,2]        # MuJoCo camera: +X right, +Y up, -Z view
    roll = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
    ok = up[2] > 0
    bad += not ok
    print(f"  {'OK  ' if ok else 'FAIL'} {nm:24s} roll {roll:6.1f} deg from vertical"
          f"   view {np.round(view,2)}")
print("upright" if not bad else f"{bad} camera(s) UPSIDE DOWN")
sys.exit(1 if bad else 0)
