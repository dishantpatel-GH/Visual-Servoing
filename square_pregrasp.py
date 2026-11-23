#!/usr/bin/env python3
"""
Square up the taught tibial-plate pre-grasp: make the jaws parallel to the
plate and centred on it, instead of wherever the teleop happened to leave them.

    python square_pregrasp.py              # show what it would change
    python square_pregrasp.py --write      # apply it (the old goal is backed up)
    python square_pregrasp.py --restore    # put the taught one back

Then review it the usual way:

    python view_camera_tibial_plate.py

WHAT IT CHANGES
Measured against the taught goal of 2026-11-17:

    plate X (red)   -> -Y_tcp (jaw close)   1.67 deg off
    plate Y (green) -> +X_tcp (approach)    6.59 deg off
    plate Z (blue)  -> +Z_tcp               6.73 deg off
    pads  +Y 7.75 mm, -Y 10.13 mm           1.19 mm off centre

The 6.6 deg is the one that matters. The pads are flat and the plate's gripped
sides are flat, so 6.6 deg of tilt across a 50 mm pad is ~5.8 mm of gap at one
end: the grasp is on an edge, not a face, and the plate can roll in the jaws.

The fix snaps the rotation to the nearest axis-aligned one -- each plate axis
onto the TCP axis it is already closest to -- and slides the plate along the
jaw-closing axis until both pads read the same. The approach depth and the
height are left exactly as taught: they were not the complaint, and the taught
values are the ones that have been grasping successfully.

THE COST, WHICH IS REAL
A taught goal is special. T_cam_obj was recorded with the plate physically in
the jaws, so driving the camera back to that number reproduces that physical
grasp EXACTLY, whatever the hand-eye is -- the error cancels because the goal
and the measurement come from the same camera.

A squared goal does not have that property. It is computed in the TCP frame
and converted through teleop/hand_cam_mount.py, which is CAD intent: the
mount's STL, not a calibration of the mount as printed, clamped and fitted.
So the grasp this actually produces is the ideal one pre-multiplied by
whatever the hand-eye is wrong by.

That is a straight trade: a KNOWN 6.6 deg and 1.2 mm error, for an UNKNOWN
hand-eye error. It is worth making only if the hand-eye is better than
6.6 deg, which is likely but has never been measured on this rig.

IT IS CHEAP TO CHECK, THOUGH. Drive to the new goal and look at the jaws
against the plate. Parallel and centred means the hand-eye was good enough.
Visibly worse than before means it was not -- `--restore` puts the taught
goal back, byte for byte.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from teleop import goals
from teleop import hand_cam_mount as mount
from teleop.make_g1_dex1_urdf import Q_OPEN, jaw_gap_mm

OBJECT = "tibial_plate"
MESH = ROOT / "perception/assets/tibial_plate_6.ply"
BACKUP = goals.goal_path(OBJECT).with_suffix(".json.taught")
AXES = ("X red  ", "Y green", "Z blue ")
TCP = ("X approach ", "Y jaw close", "Z          ")


def snap_rotation(R):
    """
    The axis-aligned rotation nearest to R: send each plate axis to whichever
    TCP axis it already points most nearly along.

    Done column by column, strongest first, so two plate axes can never be
    claimed by the same TCP axis -- which would not be a rotation at all. The
    result is checked for orthonormality and a +1 determinant before use.
    """
    R = np.asarray(R, float)
    order = np.argsort(-np.abs(R).max(axis=0))     # most decided column first
    out = np.zeros((3, 3))
    taken = set()
    for j in order:
        col = R[:, j].copy()
        for k in taken:
            col[k] = 0.0
        k = int(np.argmax(np.abs(col)))
        out[k, j] = 1.0 if col[k] >= 0 else -1.0
        taken.add(k)
    if abs(np.linalg.det(out) - 1.0) > 1e-9:
        raise SystemExit(f"snapped to a non-rotation (det {np.linalg.det(out)}); "
                         f"the taught grasp is too far from axis-aligned to square")
    return out


def describe(T, verts, tag):
    w = trimesh.transformations.transform_points(verts, T) * 1000.0
    lo, hi = w.min(axis=0), w.max(axis=0)
    gap = jaw_gap_mm(Q_OPEN)
    c_plus, c_minus = gap / 2 - hi[1], gap / 2 + lo[1]
    R = T[:3, :3]
    print(f"\n  --- {tag} ---")
    print(f"  CAD origin   X {T[0,3]*1000:+7.2f}   Y {T[1,3]*1000:+7.2f}   "
          f"Z {T[2,3]*1000:+7.2f} mm")
    for j in range(3):
        v = R[:, j]
        k = int(np.argmax(np.abs(v)))
        s = "+" if v[k] >= 0 else "-"
        ang = float(np.degrees(np.arccos(np.clip(abs(v[k]), -1.0, 1.0))))
        print(f"  plate {AXES[j]} -> {s}{TCP[k]}  {ang:5.2f} deg off")
    print(f"  grip width   {hi[1]-lo[1]:6.2f} mm")
    print(f"  pads         +Y {c_plus:+6.2f} mm   -Y {c_minus:+6.2f} mm   "
          f"-> off centre by {(c_plus-c_minus)/2:+.2f} mm")
    return c_plus, c_minus


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="apply it")
    ap.add_argument("--restore", action="store_true",
                    help="put the taught goal back from the backup")
    args = ap.parse_args()

    path = goals.goal_path(OBJECT)
    if args.restore:
        if not BACKUP.exists():
            sys.exit(f"no backup at {BACKUP}; nothing to restore")
        shutil.copyfile(BACKUP, path)
        print(f"restored the taught goal from {BACKUP.name}")
        return

    T_tcp_cam = mount.T_tcp_cam()
    G = goals.load_goal(OBJECT)
    T = T_tcp_cam @ G                       # the plate in the TCP frame, as taught
    verts = np.asarray(trimesh.load(str(MESH), force="mesh").vertices)

    R_new = snap_rotation(T[:3, :3])
    T_new = np.eye(4)
    T_new[:3, :3] = R_new
    T_new[:3, 3] = T[:3, 3]                 # depth and height stay as taught

    # Centre on the jaw-closing axis. With the rotation squared the plate's own
    # width lies along +/-Y_tcp, so this is one shift, not a search.
    w = trimesh.transformations.transform_points(verts, T_new)
    T_new[1, 3] -= 0.5 * (w[:, 1].max() + w[:, 1].min())

    print("Squaring the tibial-plate pre-grasp (TCP frame: +X approach, "
          "+Y jaws close)")
    describe(T, verts, "AS TAUGHT")
    cp, cm = describe(T_new, verts, "SQUARED")

    dR = T[:3, :3].T @ R_new
    ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1.0, 1.0))))
    dt = (T_new[:3, 3] - T[:3, 3]) * 1000.0
    print(f"\n  the change: {ang:.2f} deg of rotation, "
          f"{np.linalg.norm(dt):.2f} mm of translation "
          f"({dt[0]:+.2f}, {dt[1]:+.2f}, {dt[2]:+.2f})")
    print(f"  both pads now read {cp:.2f} mm")

    G_new = np.linalg.inv(T_tcp_cam) @ T_new
    if not args.write:
        print(f"\n  nothing written. --write applies it ({path.name} is backed up "
              f"to {BACKUP.name} first),")
        print(f"  then review with:  python view_camera_tibial_plate.py")
        return

    if not BACKUP.exists():
        shutil.copyfile(path, BACKUP)
        print(f"\n  taught goal backed up to {BACKUP.name}")
    else:
        print(f"\n  {BACKUP.name} already exists, keeping the original backup")
    meta = json.loads(path.read_text())
    goals.save_goal(OBJECT, G_new, extra={
        "squared_from": meta.get("saved"),
        "squared_rotation_deg": round(ang, 3),
        "squared_translation_mm": [round(float(x), 3) for x in dt],
        "note": "rotation snapped to the nearest axis-aligned grasp and centred "
                "between the jaws by square_pregrasp.py; this goal is derived "
                "through the CAD hand-eye and no longer cancels it the way a "
                "taught goal does. --restore undoes it.",
    })
    print(f"  written to {path.name}")
    print(f"\n  now:  python view_camera_tibial_plate.py")


if __name__ == "__main__":
    main()
