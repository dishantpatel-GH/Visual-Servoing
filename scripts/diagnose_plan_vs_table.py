#!/usr/bin/env python3
"""
diagnose_plan_vs_table.py -- where does a trajectory hit the unseen table?

    ~/miniforge3/envs/curobo/bin/python scripts/diagnose_plan_vs_table.py \
        --plan data/real_scene/approach_plan.json

Takes a plan, rebuilds the table wings from the same depth capture, and walks
the robot's collision spheres along the trajectory testing them against each
wing analytically. Reports, per step, the worst clearance and which link and
which wing are responsible.

That answers two questions at once: whether a plan made WITHOUT the unseen
table actually goes through it, and -- if planning WITH the table fails --
which part of the arm is the one being stopped.

Needs no planner, so it is cheap and runs beside the viewers.
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from teleop.viser_real_scene import (            # noqa: E402
    DEF_CAPTURE, DEF_JOINTS, backproject, head_cam_in_pelvis, load_capture,
    load_joints, transform)


def box_clearance(P, R, c, half):
    """Signed distance from points P to an oriented box, per point."""
    Q = np.abs((P - c) @ R)                      # into the box frame
    outside = np.linalg.norm(np.maximum(Q - half, 0.0), axis=1)
    inside = -np.min(half - Q, axis=1)
    return np.where(outside > 0, outside, inside)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", default=os.path.join(
        ROOT, "data", "real_scene", "approach_plan.json"))
    p.add_argument("--joints", default=DEF_JOINTS)
    p.add_argument("--capture", default=DEF_CAPTURE)
    p.add_argument("--half-y", type=float, default=1.2)
    p.add_argument("--x-far", type=float, default=1.5)
    p.add_argument("--thickness", type=float, default=0.10)
    p.add_argument("--every", type=int, default=1)
    args = p.parse_args()

    import torch
    from curobo.types import JointState
    from teleop import curobo_esdf as CE

    q = load_joints(args.joints)
    depth, K, _, _ = load_capture(args.capture, 0)
    T_pc, _, _ = head_cam_in_pelvis(q)

    masker = CE.RobotMasker()
    qfull = dict(q)
    for j in masker.joint_names:
        qfull.setdefault(j, 0.0)
    dm, _ = masker.mask(depth, K, T_pc, qfull)
    P_pel = transform(T_pc, backproject(dm, K, stride=4)[0])

    wings, tinfo = CE.table_extension(P_pel, half_y=args.half_y,
                                      x_far=args.x_far,
                                      thickness=args.thickness)
    R = np.asarray(tinfo["R"]) if "R" in tinfo else None
    from scipy.spatial.transform import Rotation
    w = tinfo["wxyz"]
    Rw = Rotation.from_quat([w[1], w[2], w[3], w[0]]).as_matrix()
    print("table wings (pelvis frame), thickness %.0f mm:" % (1000 * args.thickness))
    for part in tinfo["parts"]:
        print("   %-18s dims %.2f x %.2f x %.2f  centre %s"
              % (part["name"], *part["dims"], np.round(part["centre"], 3)))

    with open(args.plan) as f:
        plan = json.load(f)
    traj = np.asarray(plan["trajectory"], float)
    names = plan["joint_names"]
    print("\nplan: %s, %d steps, obstacles=%s"
          % (os.path.relpath(args.plan, ROOT), len(traj), plan.get("obstacles")))

    # Per-link spheres by MuJoCo FK, NOT by trusting cuRobo's internal sphere
    # ordering. A first attempt mapped spheres to links by walking the config
    # dict in order; the count matched but the order did not, and the report
    # blamed torso_link for a clearance that changed every step -- impossible,
    # since the waist is locked. FK gives the label and the position together.
    import mujoco
    from teleop import approach_scene as AS
    from scripts.check_self_collision import load_cfg, world_spheres

    kcfg = load_cfg()
    buf = float(kcfg.get("collision_sphere_buffer") or 0.0)
    per_link = {}
    for link, lst in kcfg["collision_spheres"].items():
        rows = [[*[float(v) for v in sp["center"]], float(sp["radius"]) + buf]
                for sp in lst if float(sp["radius"]) > 0]
        if rows:
            per_link[link] = np.asarray(rows, float)
    print("%d links, %d spheres, world buffer %.0f mm"
          % (len(per_link), sum(len(v) for v in per_link.values()), 1000 * buf))

    model = mujoco.MjModel.from_xml_path(str(AS.BASE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    def spheres_at(q_arm):
        qd = dict(qfull)
        for i, n in enumerate(names):
            qd[n] = float(q_arm[i])
        for n, v in qd.items():
            try:
                data.qpos[model.jnt_qposadr[model.joint(n).id]] = float(v)
            except (KeyError, ValueError):
                pass
        mujoco.mj_forward(model, data)
        return world_spheres(model, data, mujoco, per_link)

    hdr = "%5s | %9s | %-22s %-18s" % ("step", "clear mm", "link", "wing")
    print("\n" + hdr)
    print("-" * len(hdr))
    worst_overall = (1e9, None, None, None)
    n_hit = 0
    steps = list(range(0, len(traj), args.every))
    for t in steps:
        ws = spheres_at(traj[t])
        best = (1e9, None, None)
        for part in tinfo["parts"]:
            c = np.asarray(part["centre"], float)
            half = np.asarray(part["dims"], float) / 2.0
            for link, S in ws.items():
                cl = box_clearance(S[:, :3], Rw, c, half) - S[:, 3]
                k = int(np.argmin(cl))
                if cl[k] < best[0]:
                    best = (float(cl[k]), link, part["name"])
        if best[0] < 0:
            n_hit += 1
        if best[0] < worst_overall[0]:
            worst_overall = (best[0], t, best[1], best[2])
        flag = "   <-- INSIDE THE TABLE" if best[0] < 0 else ""
        print("%5d | %+9.1f | %-22s %-18s%s"
              % (t, 1000 * best[0], best[1], best[2], flag))

    print("-" * len(hdr))
    print("%d of %d steps put some sphere inside an unseen-table wing"
          % (n_hit, len(steps)))
    c = 1000 * worst_overall[0]
    print("tightest: step %s, %s vs %s, %+.1f mm (%s)"
          % (worst_overall[1], worst_overall[2], worst_overall[3], c,
             "INSIDE the table" if c < 0 else "clear"))


if __name__ == "__main__":
    main()
