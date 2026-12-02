#!/usr/bin/env python3
"""Draw where the hand camera's L and H are measured from, on the real gripper.

    ~/miniforge3/envs/tv/bin/python g1_tibial_scene/render_cam_dims.py [--pick D_mid] [--out FILE]

A side view from the robot's right, looking square onto the gripper's vertical
plane so L and H are drawn to the same scale, in the 'lifted' pose, with the robot
drawn see-through. It marks:
    gripper axis   x of right_dex1_base_link, the direction the jaws point
    Dex1 face      right_dex1_base_link origin, where the Dex1 bolts to the wrist
    notches        the tabs at the end of the Dex1's round neck (x 32.6..40 mm)
    mount base     10 mm wide on the neck, ending where the notches start
                   (x 22.6..32.6 mm), drawn orange
    mount centre   MOUNT_X along the axis, the middle of that base. L starts here.
    camera centre  middle of the D405 housing. L and H end here.
    L              along the gripper axis, mount centre -> camera centre
    H              square to the axis (gripper +z, "up" when the gripper is level),
                   axis -> camera centre
"""
import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

import build_scene as bs
import search_hand_cam as shc

HERE = Path(__file__).resolve().parent
BASE_HALF_YZ = (0.032, 0.034)     # drawn just around the Dex1 box (y +-29, z +-31 mm)


def add_geom(scn, gtype, size, pos, mat, rgba):
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1
    return g


def add_line(scn, a, b, rgba, width=4.0):
    g = add_geom(scn, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3), rgba)
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, np.asarray(a, float), np.asarray(b, float))


def project(scn, p, W, Hpx):
    """Pixel of world point p as rendered from scene `scn`. MuJoCo keeps a left and
    a right eye (scn.camera[0..1], IPD apart) and renders mono from their midpoint;
    the frustum width is filled in at draw time from the aspect ratio."""
    glcam = scn.camera[0]
    fwd, up = np.array(glcam.forward), np.array(glcam.up)
    right = np.cross(fwd, up)
    d = np.asarray(p) - (np.array(scn.camera[0].pos) + np.array(scn.camera[1].pos)) / 2
    x, y, z = d @ right, d @ up, d @ fwd
    half_h = (glcam.frustum_top - glcam.frustum_bottom) / 2
    half_w = half_h * W / Hpx
    u = W / 2 + (x / z * glcam.frustum_near) / half_w * W / 2
    v = Hpx / 2 - (y / z * glcam.frustum_near - (glcam.frustum_top + glcam.frustum_bottom) / 2) / half_h * Hpx / 2
    return int(round(u)), int(round(v))


def text(img, s, uv, color, dx=8, dy=-8, scale=0.7):
    u, v = uv[0] + dx, uv[1] + dy
    cv2.putText(img, s, (u, v), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 5, cv2.LINE_AA)
    cv2.putText(img, s, (u, v), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def mount_zoom(m, d, T_wd, out):
    """Top and side close-ups of the Dex1 neck with 1 mm ticks from the Dex1 face,
    the notches, the 10 mm base and its centre. A narrow field of view keeps it
    near-orthographic, so the ticks line up with the part at any height."""
    def w(p_mm):
        return T_wd[:3, :3] @ (np.asarray(p_mm, float) / 1000) + T_wd[:3, 3]

    R = T_wd[:3, :3]
    x0, xw, xm = bs.MOUNT_BASE_X0 * 1000, bs.MOUNT_BASE_W * 1000, bs.MOUNT_X * 1000
    fovy = m.vis.global_.fovy
    m.vis.global_.fovy = 8.0
    tiles = []
    W, Hp = 1400, 760
    try:
        with mujoco.Renderer(m, Hp, W) as r:
            for view in ("top", "side"):
                cam = mujoco.MjvCamera()
                if view == "top":       # looking down, wrist at the top of the image
                    cam.azimuth, cam.elevation = 180, -90
                    up, across = 2, 1   # ticks lie in the y direction, on top of the part
                else:                   # from the robot's right, level
                    cam.azimuth, cam.elevation = 90, 0
                    up, across = 1, 2
                cam.distance = 0.75
                cam.lookat[:] = w([30, 0, 0]) if view == "top" else w([30, 0, -5])
                opt = mujoco.MjvOption()
                opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = view == "side"
                r.update_scene(d, camera=cam, scene_option=opt)
                scn = r.scene

                def pt(x, s, h=40.0):
                    """Gripper-frame point: x along the axis, s across the view, h towards the viewer."""
                    p = np.zeros(3)
                    p[0], p[across], p[up] = x, s, h if view == "top" else -h
                    return w(p)

                # 1 mm ticks along the edge of the part, outside it.
                P = {}
                for x in range(-5, 61):
                    a, b = pt(x, -38), pt(x, -42 if x % 5 else -45)
                    add_line(scn, a, b, [1, 0, 0, 1] if x % 5 == 0 else [0, 0, 0, 1], 3 if x % 5 == 0 else 1.5)
                    P[x] = b
                # Dex1 face, notch zone, base, and the mount centre.
                add_line(scn, pt(0, -38), pt(0, 38), [1, 1, 1, 1], 2)
                for x in (bs.NOTCHES_X * 1000, x0):
                    add_line(scn, pt(x, -38), pt(x, 38), [0.4, 0.4, 0.4, 1], 2)
                add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [xw / 2000, *BASE_HALF_YZ], w([xm, 0, 0]), R,
                         [1, 0.5, 0, 0.35])
                add_line(scn, pt(xm, -38), pt(xm, 38), [1, 0, 0, 1], 4)                 # centre line across
                add_line(scn, pt(-5, 0), pt(60, 0), [1, 0, 0, 0.6], 2)                  # gripper axis
                add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.0022, 0, 0], pt(xm, 0), np.eye(3), [1, 0, 0, 1])
                img = r.render()[..., ::-1].copy()
                proj = lambda p: project(scn, p, W, Hp)
                for x in range(0, 61, 5):
                    text(img, f"{x}", proj(P[x]), (0, 0, 200), dx=-38 if view == "top" else -12,
                         dy=8 if view == "top" else 24, scale=0.6)
                # Short labels next to their lines: to the right of the part from above,
                # above it (staggered) from the side.
                labels = ((0, "Dex1 face (0 mm)", (60, 60, 60)),
                          (x0, f"base starts ({x0:.1f})", (0, 90, 200)),
                          (xm, f"MOUNT CENTRE ({xm:.1f} mm)", (0, 0, 230)),
                          (bs.NOTCHES_X * 1000, f"notches start ({bs.NOTCHES_X * 1000:.1f})", (60, 60, 60)))
                for i, (x, label, color) in enumerate(labels):
                    big = 0.8 if "CENTRE" in label else 0.6
                    if view == "top":       # beside the part, on the line's own row
                        text(img, label, proj(pt(x, 38)), color, dx=8, dy=6, scale=big)
                    else:                   # one row each under the header, at the line's column
                        u = proj(pt(x, 0))[0]
                        text(img, label, (u, 100 + 26 * i), color, dx=-20, dy=0, scale=big)
                text(img, f"{view} view, 1 mm ticks from the Dex1 face; the jaws are to the "
                          f"{'bottom' if view == 'top' else 'right'}", (10, 30), (0, 0, 0), 0, 0, 0.65)
                text(img, f"red dot + red line = mount centre, {xm:.1f} mm from the Dex1 face on the gripper axis "
                          f"(middle of the {xw:.0f} mm base, orange)", (10, 58), (0, 0, 230), 0, 0, 0.6)
                tiles.append(img)
    finally:
        m.vis.global_.fovy = fovy
    cv2.imwrite(str(out), np.vstack(tiles))
    print(f"Saved {out}")


def main():
    picks = {n: (L, H, p) for n, L, H, p in shc.PICKS}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pick", default="D_mid", choices=list(picks))
    ap.add_argument("--out", type=Path, help="default renders/cam_search/L_H_{pick}.png")
    args = ap.parse_args()
    args.out = args.out or HERE / "renders" / "cam_search" / f"L_H_{args.pick}.png"

    rig = shc.Rig()
    L_mm, H_mm, pitch = picks[args.pick]
    L, H = L_mm / 1000, H_mm / 1000
    pitch = rig.solve_pitch(L, H, False) if pitch is None else pitch
    rig.place(bs.hand_cam_T(L, H, pitch, False))
    rig.set_state("lifted")
    m, d = rig.m, rig.d

    T_wd = rig.world_T_dex1()

    def w(p_mm):                                    # dex1-frame mm -> world m
        return T_wd[:3, :3] @ (np.asarray(p_mm) / 1000) + T_wd[:3, 3]

    mx = bs.MOUNT_X * 1000
    pts = {
        "face": w([0, 0, 0]),
        "notch": w([36.3, 0, 24.5]),                # middle of the notch tabs, on top of the neck
        "mount": w([mx, 0, 0]),
        "foot": w([mx + L_mm, 0, 0]),
        "cam": w([mx + L_mm, 0, H_mm]),
        "tcp": w([bs.base.OFFSET_X * 1000, 0, 0]),
        "lens": rig.d.xpos[rig.cam_body].copy(),
    }

    W, Hpx = 1600, 900
    with mujoco.Renderer(m, Hpx, W) as r:
        # Looking straight along the gripper's y, so every marked point is at the same
        # depth: L and H come out at the same scale, as in a true side elevation.
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation = 90, 0                      # from the robot's right, level
        cam.lookat[:] = (pts["face"] + pts["cam"]) / 2 + [0.01, 0, -0.005]
        cam.distance = 0.30
        opt = mujoco.MjvOption()
        opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1
        r.update_scene(d, camera=cam, scene_option=opt)
        scn = r.scene

        R = T_wd[:3, :3]
        add_line(scn, w([-40, 0, 0]), w([mx + L_mm + 40, 0, 0]), [0.05, 0.05, 0.05, 1], 3)  # gripper axis
        # Mount base: 10 mm along the axis, drawn just around the Dex1 box it sits on.
        add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [bs.MOUNT_BASE_W / 2, *BASE_HALF_YZ],
                 pts["mount"], R, [1, 0.5, 0, 0.45])
        for k, rgba, rad in (("mount", [1, 0.1, 0.1, 1], 0.0045), ("cam", [0.1, 0.8, 0.1, 1], 0.0045),
                             ("face", [1, 1, 1, 1], 0.003), ("tcp", [0.2, 0.4, 1, 1], 0.003),
                             ("lens", [0.1, 0.8, 0.1, 1], 0.002), ("notch", [0.3, 0.3, 0.3, 1], 0.002)):
            add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [rad, 0, 0], pts[k], np.eye(3), rgba)
        add_line(scn, pts["mount"], pts["foot"], [1, 0.85, 0, 1], 5)                        # L
        add_line(scn, pts["foot"], pts["cam"], [1, 0, 1, 1], 5)                             # H
        add_line(scn, pts["cam"], pts["lens"], [0.1, 0.8, 0.1, 1], 3)
        img = r.render()[..., ::-1].copy()
        P = {k: project(scn, v, W, Hpx) for k, v in pts.items()}

    mid = lambda a, b: ((P[a][0] + P[b][0]) // 2, (P[a][1] + P[b][1]) // 2)
    text(img, f"L = {L_mm:.1f} mm (along the gripper axis)", mid("mount", "foot"), (0, 150, 220), dx=-150, dy=30)
    text(img, f"H = {H_mm:.0f} mm", mid("foot", "cam"), (200, 0, 200), dx=12, dy=8)
    text(img, "mount centre (L starts here)", P["mount"], (0, 0, 220), dx=-60, dy=-95)
    text(img, f"= Dex1 face + {mx:.1f} mm: middle of the 10 mm base (orange),", P["mount"], (0, 0, 220),
         dx=-60, dy=-70, scale=0.55)
    text(img, f"which covers {bs.MOUNT_BASE_X0 * 1000:.1f}-{(bs.MOUNT_BASE_X0 + bs.MOUNT_BASE_W) * 1000:.1f} mm, "
              f"up to the notches", P["mount"], (0, 0, 220), dx=-60, dy=-50, scale=0.55)
    text(img, "notches ->", P["notch"], (60, 60, 60), dx=-170, dy=-30, scale=0.55)
    text(img, "camera centre (housing middle)", P["cam"], (0, 140, 0), dx=-120, dy=-40)
    text(img, "lens", P["lens"], (0, 140, 0), dx=-50, dy=22, scale=0.55)
    text(img, "Dex1 face (bolts to wrist)", P["face"], (90, 90, 90), dx=-120, dy=45, scale=0.55)
    text(img, "TCP", P["tcp"], (220, 90, 40), dx=-20, dy=-14, scale=0.55)
    text(img, "gripper axis (jaws point this way) ->", (P["foot"][0] - 330, P["foot"][1] + 60), (60, 60, 60),
         dx=0, dy=0, scale=0.6)
    text(img, f"{args.pick}: L {L_mm:.1f} mm, H {H_mm:.0f} mm, pitch {pitch:.1f} deg  "
              f"(view from the robot's right, true scale)", (12, 36), (0, 0, 0), dx=0, dy=0, scale=0.75)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), img)
    print(f"Saved {args.out}")
    rig.set_state("lifted")
    mount_zoom(m, d, T_wd, args.out.parent / "mount_centre_zoom.png")


if __name__ == "__main__":
    main()
