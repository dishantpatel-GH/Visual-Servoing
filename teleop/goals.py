#!/usr/bin/env python3
"""
Where each object's taught pre-grasp goal lives -- one file per object.

The goal is the only artefact in this pipeline that cannot be recomputed. Every
other number is either measured off the hardware or derived from a model; this
one is a human putting the gripper somewhere and saying "there". Teaching a
second object used to write the same data/teach/pregrasp_goal.json, so teaching
the plate silently destroyed the cube's goal, and the only symptom would have
been the cube runner driving to a pose taught for a different shape.

A goal is specific to (object, grasp), not to the robot: it is the object's pose
in the wrist-camera frame at the moment the gripper is where you want it. Two
objects cannot share one, and there is nothing in a bare 4x4 matrix that says
which object it belongs to -- which is why the object name goes INSIDE the file
as well as in its name, and why load_goal() refuses a file whose recorded name
disagrees with the one it was filed under.

Each runner names its object in a module CONSTANT, not a command-line flag, so
tibial_base_plate_VS.py cannot be pointed at the cube's goal by a typo.

    python teleop/goals.py        # list the registry and check what is taught
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEACH_DIR = ROOT / "data" / "teach"

# Every object we have a FoundationPose runner for. Teaching is independent of
# whether a VS runner exists yet, so this is the full list of trackable targets.
OBJECTS = {
    "cube":          "50 mm green cube            -- fp_realsense_direct.py",
    "tibial_plate":  "tibial base plate in fixture-- fp_realsense_tibial_plate.py",
    "tibial_fixture": "tibial plate's black fixture -- fp_realsense_tibial_fixture.py",
    "box":           "cardboard box               -- fp_realsense_box.py",
    "liner_fixture": "liner fixture               -- fp_realsense_liner_fixture.py",
    "screw":         "bone screw                  -- fp_realsense_screw.py",
}

# The single shared file every object used to overwrite. Named so the not-found
# error can point at it if it is still lying around after the migration.
LEGACY_FILE = TEACH_DIR / "pregrasp_goal.json"


def goal_path(obj):
    if obj not in OBJECTS:
        raise KeyError(f"unknown object {obj!r}; known: {', '.join(sorted(OBJECTS))}")
    return TEACH_DIR / f"pregrasp_goal_{obj}.json"


def taught_objects():
    """The objects that actually have a goal on disk, for error messages."""
    return sorted(o for o in OBJECTS if goal_path(o).exists())


def _check_pose(T, where):
    """
    Refuse a matrix that is not a rigid transform.

    A goal file is hand-made once and then trusted forever by a loop that moves
    a real arm, so a truncated write or a hand-edit is worth catching here
    rather than as a diverging servo.
    """
    T = np.asarray(T, float)
    if T.shape != (4, 4):
        raise SystemExit(f"{where}: T_cam_obj_star is {T.shape}, expected (4, 4)")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise SystemExit(f"{where}: bottom row is {T[3]}, expected [0 0 0 1]")
    R_ = T[:3, :3]
    if not np.allclose(R_ @ R_.T, np.eye(3), atol=1e-4):
        raise SystemExit(f"{where}: rotation block is not orthonormal")
    return T


def load_goal(obj):
    """The taught goal for `obj` as a 4x4 T_cam_obj_star, or exit explaining why not."""
    path = goal_path(obj)
    if not path.exists():
        done = taught_objects()
        hint = (f"\n  ({LEGACY_FILE.name} is still present -- that is the old "
                f"shared file, from before goals were split per object)"
                if LEGACY_FILE.exists() else "")
        raise SystemExit(
            f"No taught pre-grasp for {obj!r}.\n"
            f"  expected: {path}\n"
            f"  teach it: python teach_pregrasp.py {obj}\n"
            f"  taught so far: {', '.join(done) if done else 'nothing'}{hint}")
    with open(path) as f:
        data = json.load(f)
    named = data.get("object")
    if named is not None and named != obj:
        raise SystemExit(
            f"{path} says it was taught for {named!r}, not {obj!r}. "
            f"It has been copied or renamed; re-teach rather than guess which "
            f"name is the true one.")
    return _check_pose(data["T_cam_obj_star"], str(path))


def save_goal(obj, T, extra=None):
    """Write the goal for `obj`, stamped with the object it belongs to."""
    path = goal_path(obj)
    T = _check_pose(T, f"goal for {obj}")
    rec = {"object": obj,
           "saved": datetime.datetime.now().isoformat(timespec="seconds"),
           "description": OBJECTS[obj].strip()}
    rec.update(extra or {})
    rec["T_cam_obj_star"] = T.tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, indent=4)
    return path


def _selfcheck():
    """
    List the registry and load every goal that exists.

    This is the whole point of the module exercised without hardware: if a goal
    file is unreadable, mislabelled or not a rigid transform, the runner that
    needs it finds out at 200 Hz with the arm live. Here it costs a second.
    """
    print(f"teach dir: {TEACH_DIR}")
    width = max(len(o) for o in OBJECTS)
    ok = True
    for obj in sorted(OBJECTS):
        path = goal_path(obj)
        if not path.exists():
            print(f"  {obj:<{width}}  not taught        {OBJECTS[obj]}")
            continue
        try:
            T = load_goal(obj)
        except SystemExit as e:
            print(f"  {obj:<{width}}  BAD  {e}")
            ok = False
            continue
        t = T[:3, 3] * 1000.0
        print(f"  {obj:<{width}}  taught  cam xyz "
              f"[{t[0]:+7.1f} {t[1]:+7.1f} {t[2]:+7.1f}] mm  -> {path.name}")
    if LEGACY_FILE.exists():
        print(f"\n  WARNING  {LEGACY_FILE} still exists. That is the old shared "
              f"file; nothing reads it any more, so it can only mislead.")
    print("SELFCHECK " + ("PASSED" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selfcheck() else 1)
