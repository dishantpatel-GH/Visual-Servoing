#!/usr/bin/env python3
"""
check_self_collision.py -- which parts of the robot are touching, right now.

    ~/miniforge3/envs/curobo/bin/python scripts/check_self_collision.py
    ... --joints data/real_scene/joint_state.json
    ... --retract              # also search for the smallest move that clears it

"cuRobo cannot plan from this pose" is a useless error on its own. This names
the offending link pair and says by how many millimetres, using the same
collision spheres and the same self_collision_ignore list the planner uses,
so the answer is the planner's answer and not a second opinion.

Link poses come from MuJoCo at the measured joint angles; the spheres and the
ignore list come from the cuRobo config the planner is built from. A pair is
reported only if neither link ignores the other and they are not the same
link.

--retract then sweeps one right-arm joint at a time and reports the smallest
change that clears every overlap, which is what the approach needs before it
can plan at all.
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DEF_JOINTS = os.path.join(ROOT, "data", "real_scene", "joint_state.json")
ARM = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint",
       "right_shoulder_yaw_joint", "right_elbow_joint",
       "right_wrist_roll_joint", "right_wrist_pitch_joint",
       "right_wrist_yaw_joint"]


def load_cfg():
    import yaml
    from pathlib import Path
    from teleop import curobo_robot as CR
    cfg = yaml.safe_load(Path(CR.CONFIG_OUT).read_text())
    return cfg["robot_cfg"]["kinematics"] if "robot_cfg" in cfg else cfg["kinematics"]


def link_spheres(kin, use_world_buffer=True):
    """
    {link: (M,4) xyz+r in the LINK frame}.

    The buffer matters more than it looks. cuRobo inflates EVERY collision
    sphere by `collision_sphere_buffer` (25 mm here) -- its kinematics hands
    back radii of 26.8-89.7 mm where the config says 1.1-65.9 mm -- and the
    self-collision check sees those inflated spheres too. Scoring with only
    the small per-link `self_collision_buffer` therefore reports a pose as
    clear by 40 mm when the planner considers it 10 mm inside itself, which
    is exactly how this script first cleared a start pose that cuRobo refused.
    """
    per_link = kin.get("self_collision_buffer") or {}
    world = float(kin.get("collision_sphere_buffer") or 0.0)
    out = {}
    for link, lst in kin["collision_spheres"].items():
        rows = []
        for s in lst:
            r = float(s["radius"])
            if r <= 0:
                continue
            extra = world if use_world_buffer else float(per_link.get(link, 0.0))
            rows.append([*[float(v) for v in s["center"]], r + extra])
        if rows:
            out[link] = np.asarray(rows, float)
    return out


def world_spheres(model, data, mujoco, spheres):
    """Those spheres in the PELVIS frame at the current MuJoCo state."""
    pid = model.body("pelvis").id
    Rp = data.xmat[pid].reshape(3, 3)
    tp = data.xpos[pid]
    out = {}
    for link, S in spheres.items():
        try:
            bid = model.body(link).id
        except KeyError:
            continue
        R = data.xmat[bid].reshape(3, 3)
        t = data.xpos[bid]
        c_world = S[:, :3] @ R.T + t
        c_pel = (c_world - tp) @ Rp
        out[link] = np.column_stack([c_pel, S[:, 3]])
    return out


def overlaps(ws, ignore, worst=12):
    """Every colliding link pair, most overlapping first."""
    links = sorted(ws)
    rows = []
    for i, a in enumerate(links):
        ia = set(ignore.get(a) or [])
        for b in links[i + 1:]:
            if b in ia or a in set(ignore.get(b) or []):
                continue
            A, B = ws[a], ws[b]
            d = (np.linalg.norm(A[:, None, :3] - B[None, :, :3], axis=2)
                 - A[:, None, 3] - B[None, :, 3])
            m = float(d.min())
            rows.append((m, a, b))
    rows.sort()
    return rows[:worst], [r for r in rows if r[0] < 0]


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--joints", default=DEF_JOINTS)
    p.add_argument("--retract", action="store_true")
    p.add_argument("--max-deg", type=float, default=45.0)
    p.add_argument("--step-deg", type=float, default=3.0)
    p.add_argument("--self-buffer-only", action="store_true",
                   help="score with the small per-link self_collision_buffer "
                        "instead of the 25 mm collision_sphere_buffer cuRobo "
                        "actually inflates every sphere by")
    args = p.parse_args()

    import mujoco
    from teleop import approach_scene as AS

    with open(args.joints) as f:
        q = json.load(f)["q"]

    kin = load_cfg()
    ignore = kin.get("self_collision_ignore") or {}
    sph = link_spheres(kin, use_world_buffer=not args.self_buffer_only)
    print("%d links with spheres, %d ignore entries, buffer = %s"
          % (len(sph), len(ignore),
             "per-link self_collision_buffer" if args.self_buffer_only
             else "%.0f mm collision_sphere_buffer"
                  % (1000 * float(kin.get("collision_sphere_buffer") or 0))))

    model = mujoco.MjModel.from_xml_path(str(AS.BASE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    def pose(qd):
        for n, v in qd.items():
            try:
                data.qpos[model.jnt_qposadr[model.joint(n).id]] = float(v)
            except (KeyError, ValueError):
                pass
        mujoco.mj_forward(model, data)
        return world_spheres(model, data, mujoco, sph)

    ws = pose(q)
    top, bad = overlaps(ws, ignore)
    print("\nclosest link pairs at the MEASURED pose (negative = overlapping):")
    for m, a, b in top:
        flag = "  <-- COLLIDING" if m < 0 else ""
        print("   %+7.1f mm   %-28s %-28s%s" % (1000 * m, a, b, flag))
    print("\n%d colliding pair(s)" % len(bad))
    if not bad:
        print("the measured pose is self-collision free; if cuRobo still "
              "refuses it, the obstacle map is the cause, not the robot.")
        return

    if not args.retract:
        print("\nrun again with --retract to search for a way out")
        return

    print("\nsearching single-joint retracts (%.0f deg max, %.0f deg steps)"
          % (args.max_deg, args.step_deg))
    best = None
    for j in ARM:
        lo, hi = model.jnt_range[model.joint(j).id]
        for sign in (-1.0, +1.0):
            for k in np.arange(args.step_deg, args.max_deg + 1e-9,
                               args.step_deg):
                qd = dict(q)
                v = q[j] + sign * np.radians(k)
                if not (lo <= v <= hi):
                    break
                qd[j] = v
                _, b2 = overlaps(pose(qd), ignore)
                if not b2:
                    cand = (k, j, sign)
                    if best is None or k < best[0]:
                        best = cand
                    print("   %-32s %+5.0f deg  ->  clear" % (j, sign * k))
                    break
    if best is None:
        print("   no single joint clears it within %.0f deg; a combined move "
              "is needed" % args.max_deg)
    else:
        k, j, sign = best
        print("\nSMALLEST FIX: %s %+.0f deg" % (j, sign * k))


if __name__ == "__main__":
    main()
