#!/usr/bin/env python3
"""
The hand-facing D405 mount, measured off the STL the part was printed from.

    assets/Tibial_base_plate/camera_mount/Camara Holder (1).STL

This replaces the wrist bracket the old hand-eye in teleop/config_vs.py was
solved for. It is not a small move: the camera used to sit ON the wrist, 47 mm
behind the TCP; it now sits on a 250 mm arm reaching PAST the fingertips and
looks back down at the jaws. Nothing about the old extrinsic survives that.

WHERE THE NUMBERS COME FROM
Everything below is measured off the STL, not assumed, and _selfcheck() re-derives
each one and fails if the file stops agreeing -- so dropping in a new revision of
the mount is caught rather than silently believed. The three measurements:

  the gripper axis   the clamp's bore, which grips the Dex1's round neck. Fitting
                     it two independent ways (a circle through the bore wall, and
                     the largest circle that fits the gap between the clamp
                     halves) agrees to 0.03 mm across five slices, at a diameter
                     of 49.39 mm -- the O49 neck plus 0.39 mm of slip fit.
  the mount centre   the base band is exactly 10.000 mm thick, which is the "10 mm
                     base" the mount spot was defined by: it sits on the neck
                     ending where the notches start, so its centre is MOUNT_X =
                     27.6 mm from the Dex1 face.
  the camera         a 23.0 x 42.1 x 42.1 mm pocket cut into the head -- a D405 to
                     a tenth of a millimetre. Its centre is the housing centre and
                     the 23 mm axis is the optical axis.

The mount was clearly drawn to g1_tibial_scene/build_scene.hand_cam_T's
parameterisation: the measured optical axis matches that formula at 52.00 deg to
five decimals. The formula is repeated here rather than imported, because
g1_tibial_scene is the plate-in-fixture scene and is deliberately not wired into
the visual-servoing path.

    ~/miniforge3/envs/tv/bin/python teleop/hand_cam_mount.py     # re-derive and check
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MOUNT_STL = ROOT / "assets" / "Tibial_base_plate" / "camera_mount" / "Camara Holder (1).STL"

# --- measured off the STL (mm, in the STL's own frame) ------------------------
STL_AXIS_X, STL_AXIS_Y = 35.612, 32.676   # the gripper axis, from the O49.39 bore
STL_BASE_Z0, STL_BASE_Z1 = 4.0, 14.0      # the 10 mm base band, from the STL's min z
STL_BORE_DIA = 49.39
# The STL's axes map to right_dex1_base_link as dex1(X, Y, Z) = STL(z, x, y):
# the arm runs along the gripper axis, and the camera is above it.
R_DEX1_STL = np.array([[0.0, 0.0, 1.0],
                       [1.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0]])

# --- the mount, in build_scene's terms (metres / degrees) ---------------------
MOUNT_X = 0.0276          # mount centre from the Dex1 face, middle of the 10 mm base
L = 0.21208               # camera housing centre ahead of the mount centre
H = 0.079136              # ...and above the gripper axis
PITCH_DEG = 52.0          # optical axis below the gripper axis, looking back at the jaws
PORTRAIT = False
SIDE = 0.0                # on the gripper's centre plane

D405_SIZE = (0.042, 0.042, 0.023)
D405_CENTRE_TO_LENS = D405_SIZE[2] / 2 + 0.001

TCP_OFFSET_X = 0.1035     # TCP ahead of right_dex1_base_link, as view_camera.py uses

# Housing centreline -> the imager that actually measures, along the camera's own
# red (+X) axis. The STL locates the HOUSING, and D405_CENTRE_TO_LENS already
# walks that forward to the front face; this is the remaining sideways step to
# the sensor. Checked on the rig 2026-11-17 by eye: with it, the plate sits
# 7.8 / 10.1 mm off the two jaw pads instead of 1.0 mm INSIDE one of them.
#
# Apply it ONCE, here. Shifting the plate's own origin +8.75 mm along ITS red
# axis is the same correction over again -- in the TCP frame the two red axes are
# 178.3 deg apart, so either one moves the plate -8.75 mm along the jaws. That is
# also why it belongs in the hand-eye and NOT in the taught goal: the goal is
# measured in the sensor's frame and compared against live measurements in that
# same frame, so it never sees this number.
SENSOR_DX = -0.00875


def hand_cam_T_dex1(L=L, H=H, pitch_deg=PITCH_DEG, portrait=PORTRAIT, sensor_dx=None):
    """
    Optical frame (OpenCV: +Z forward, +X right, +Y down) in right_dex1_base_link.

    Same construction as g1_tibial_scene/build_scene.hand_cam_T, then stepped
    sideways by SENSOR_DX to the imager. The translation starts at the HOUSING
    centre, because that is what the mount locates, and ends where a pose from
    the camera is actually measured from.

    sensor_dx=0.0 gives the pure CAD housing geometry, which is what the
    placement checks in _selfcheck() need.
    """
    p = np.radians(pitch_deg)
    z_opt = np.array([-np.cos(p), 0.0, -np.sin(p)])   # back towards the jaws, and down
    y_opt = np.array([np.sin(p), 0.0, -np.cos(p)])    # image down = away from the hand
    x_opt = np.cross(y_opt, z_opt)
    if portrait:
        x_opt, y_opt = -y_opt, x_opt
    T = np.eye(4)
    T[:3, :3] = np.c_[x_opt, y_opt, z_opt]
    T[:3, 3] = np.array([MOUNT_X + L, SIDE, H]) + D405_CENTRE_TO_LENS * z_opt
    T[:3, 3] = T[:3, 3] + (SENSOR_DX if sensor_dx is None else sensor_dx) * x_opt
    return T


def T_tcp_cam(tcp_offset_x=TCP_OFFSET_X, **kw):
    """The optical frame in the TCP frame -- the hand-eye this mount implies."""
    T_tcp_in_dex1 = np.eye(4)
    T_tcp_in_dex1[0, 3] = tcp_offset_x
    return np.linalg.inv(T_tcp_in_dex1) @ hand_cam_T_dex1(**kw)


def T_dex1_stl(mesh):
    """
    Map the STL's millimetres into right_dex1_base_link metres.

    The z origin is taken from the mesh's own lowest point rather than stored
    absolutely, so a re-export that shifts the CAD origin still lands correctly;
    _selfcheck() is what catches a genuinely different part.
    """
    o = np.array([STL_AXIS_X, STL_AXIS_Y, mesh.bounds[0, 2] + (STL_BASE_Z0 + STL_BASE_Z1) / 2])
    T = np.eye(4)
    T[:3, :3] = R_DEX1_STL * 0.001
    T[:3, 3] = np.array([MOUNT_X, 0.0, 0.0]) - (R_DEX1_STL * 0.001) @ o
    return T


def mount_mesh_dex1():
    """The mount as a trimesh, placed in right_dex1_base_link metres."""
    import trimesh
    mesh = trimesh.load(str(MOUNT_STL))
    mesh.apply_transform(T_dex1_stl(mesh))
    return mesh


def describe():
    t = T_tcp_cam()[:3, 3] * 1000.0
    return (f"hand-cam mount: L {L*1000:.1f} mm ahead of the mount centre, "
            f"H {H*1000:.1f} mm up, pitch {PITCH_DEG:.1f} deg\n"
            f"  camera housing {(MOUNT_X+L)*1000:.1f} mm from the Dex1 face, "
            f"sensor {SENSOR_DX*1000:+.2f} mm along its red axis;\n"
            f"  optical origin in the TCP frame "
            f"[{t[0]:+.1f} {t[1]:+.1f} {t[2]:+.1f}] mm")


def _selfcheck():
    """
    Re-derive every constant above from the STL and compare.

    The constants are a reading of one file. If that file is replaced by a new
    revision of the mount -- a different arm length, a different pitch, a camera
    moved 10 mm -- nothing else in the pipeline would notice: the servo would
    simply aim at where the old camera used to be. This is what notices.
    """
    import trimesh
    print(describe())
    if not MOUNT_STL.exists():
        print(f"FAIL  {MOUNT_STL} is missing")
        return False
    mesh = trimesh.load(str(MOUNT_STL))
    z0 = mesh.bounds[0, 2]
    parts = sorted(mesh.split(only_watertight=False), key=lambda p: -abs(p.volume))
    checks = []

    # the 10 mm base band -> the mount centre
    band = [p for p in parts if abs(p.extents[2] - 10.0) < 0.1]
    if not band:
        print("FAIL  no 10 mm base band in the STL")
        return False
    bz = band[0].bounds[:, 2] - z0
    checks.append((f"base band {bz[0]:.2f}..{bz[1]:.2f} mm, {bz[1]-bz[0]:.3f} thick",
                   abs(bz[0] - STL_BASE_Z0) < 0.1 and abs(bz[1] - STL_BASE_Z1) < 0.1))

    # the bore -> the gripper axis. The largest circle that fits between the
    # clamp halves: no solver, and it fails loudly if the clamp changes size.
    sec = mesh.section(plane_origin=[0, 0, z0 + bz.mean()], plane_normal=[0, 0, 1])
    p2, T2 = sec.to_planar()
    B = np.vstack([np.array(q.exterior.coords) for q in p2.polygons_full]) + T2[:2, 3]
    gx, gy = np.meshgrid(np.arange(STL_AXIS_X - 4, STL_AXIS_X + 4, 0.05),
                         np.arange(STL_AXIS_Y - 4, STL_AXIS_Y + 4, 0.05))
    C = np.c_[gx.ravel(), gy.ravel()]
    clear = np.sqrt(((C[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(axis=1)
    k = int(np.argmax(clear))
    ax, dia = C[k], 2 * clear[k]
    checks.append((f"bore centre ({ax[0]:.3f}, {ax[1]:.3f}), dia {dia:.2f} mm",
                   abs(ax[0] - STL_AXIS_X) < 0.25 and abs(ax[1] - STL_AXIS_Y) < 0.25
                   and abs(dia - STL_BORE_DIA) < 0.5))

    # the D405 pocket -> L, H and the optical axis
    cam = min(parts, key=lambda p: abs(abs(p.volume) - 40044.0))
    obb = cam.bounding_box_oriented.primitive
    ext = np.sort(obb.extents)
    checks.append((f"camera pocket {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm",
                   abs(ext[0] - 23.0) < 0.5 and abs(ext[1] - 42.1) < 0.5
                   and abs(ext[2] - 42.1) < 0.5))
    ctr = obb.transform[:3, 3]
    j = int(np.argmin(np.abs(obb.extents - 23.0)))
    opt = obb.transform[:3, j] / np.linalg.norm(obb.transform[:3, j])
    if opt[1] > 0:
        opt = -opt                      # it looks down and back along the arm
    L_m, H_m = (ctr[2] - z0 - bz.mean()) / 1000.0, (ctr[1] - ax[1]) / 1000.0
    side_m = (ctr[0] - ax[0]) / 1000.0
    pitch = float(np.degrees(np.arctan2(-opt[1], -opt[2])))
    checks += [
        (f"L     {L_m*1000:7.2f} mm  (stored {L*1000:.2f})", abs(L_m - L) < 0.0005),
        (f"H     {H_m*1000:7.2f} mm  (stored {H*1000:.2f})", abs(H_m - H) < 0.0005),
        (f"pitch {pitch:7.2f} deg (stored {PITCH_DEG:.2f})", abs(pitch - PITCH_DEG) < 0.2),
        (f"side  {side_m*1000:+7.2f} mm off the centre plane", abs(side_m - SIDE) < 0.0005),
    ]

    # the optical axis the STL draws must be the one hand_cam_T builds
    want = hand_cam_T_dex1(sensor_dx=0.0)[:3, 2]
    got = R_DEX1_STL @ opt
    checks.append((f"optical axis {np.round(got, 4)} vs hand_cam_T {np.round(want, 4)}",
                   float(np.abs(got - want).max()) < 2e-3))

    # --- and the placement: the same mount, now in right_dex1_base_link ---
    placed = mount_mesh_dex1()
    pp = sorted(placed.split(only_watertight=False), key=lambda q: -abs(q.volume))
    pband = [q for q in pp if abs(q.extents[0] - 0.010) < 1e-4]
    if pband:
        x = pband[0].bounds[:, 0] * 1000
        checks.append((f"placed base band x {x[0]:.2f}..{x[1]:.2f} mm "
                       f"(the neck, ending at the notches)",
                       abs(x[0] - 22.6) < 0.05 and abs(x[1] - 32.6) < 0.05))
    sec2 = placed.section(plane_origin=[MOUNT_X, 0, 0], plane_normal=[1, 0, 0])
    q2, T23 = sec2.to_planar()
    pts2 = np.vstack([np.array(q.exterior.coords) for q in q2.polygons_full])
    P3 = (T23 @ np.c_[pts2, np.zeros(len(pts2)), np.ones(len(pts2))].T).T[:, 1:3]
    gy, gz = np.meshgrid(np.arange(-.005, .005, 4e-5), np.arange(-.005, .005, 4e-5))
    Cg = np.c_[gy.ravel(), gz.ravel()]
    cl = np.sqrt(((Cg[:, None, :] - P3[None, :, :]) ** 2).sum(-1)).min(axis=1)
    kk = int(np.argmax(cl))
    checks.append((f"clamp concentric with the neck: bore centre "
                   f"({Cg[kk,0]*1000:+.2f}, {Cg[kk,1]*1000:+.2f}) mm off the gripper "
                   f"axis, dia {2*cl[kk]*1000:.2f}",
                   float(np.abs(Cg[kk]).max()) * 1000 < 0.3))
    pocket = min(pp, key=lambda q: abs(abs(q.volume) - 40044e-9))
    oT = hand_cam_T_dex1(sensor_dx=0.0)
    along = float((oT[:3, 3] - pocket.bounds.mean(axis=0)) @ oT[:3, 2]) * 1000
    checks.append((f"lens {along - D405_SIZE[2]*500:+.2f} mm proud of the pocket's "
                   f"front face", abs(along - D405_CENTRE_TO_LENS * 1000) < 0.05))

    a, b = hand_cam_T_dex1(sensor_dx=0.0), hand_cam_T_dex1()
    step = b[:3, 3] - a[:3, 3]
    checks.append((f"sensor step {np.linalg.norm(step)*1000:.3f} mm, purely along "
                   f"the camera's red axis",
                   abs(np.linalg.norm(step) - abs(SENSOR_DX)) < 1e-9
                   and abs(step @ a[:3, 0] - SENSOR_DX) < 1e-9))

    for msg, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
    good = all(ok for _, ok in checks)
    print("SELFCHECK " + ("PASSED" if good else "FAILED"))
    return good


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selfcheck() else 1)
