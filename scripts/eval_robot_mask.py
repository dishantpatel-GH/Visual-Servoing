#!/usr/bin/env python3
"""
eval_robot_mask.py -- score curobo_esdf.RobotMasker against ground truth.

    ~/miniforge3/envs/curobo/bin/python scripts/eval_robot_mask.py
    ... --poses 8          # more arm configurations
    ... --threshold 0.03   # try a tighter masking slop

Why this can be scored at all
-----------------------------
On the real robot there is no way to know which pixels were the arm, which is
exactly why the segmenter is needed. In MuJoCo there is: render the scene
twice, once complete and once with only the robot, and every pixel whose range
matches the robot's own range IS the robot. That is what
approach_scene.scene_points does to build obstacles, and it is exact.

So the sim gives a labelled image for free. Pose the arm somewhere the head
camera can see it, take the exact mask as truth, ask RobotSegmenter for its
mask from joint angles alone, and compare.

The two error directions are not equal:

    MISSED  robot pixels the segmenter left in the depth. These fuse into the
            obstacle map as the robot's own body and make the planner refuse
            its own start state. This number needs to be ~0.
    EXTRA   world pixels the segmenter deleted. Costly but safe -- it is a
            hole in the map, and the truncation in the TSDF already treats
            unobserved space conservatively. Some EXTRA is the price of
            getting MISSED to zero, because the collision spheres are a
            superset of the robot's true surface.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def truth_mask(AS, model, data, camera, w, h):
    """The exact robot mask, from two renders. Also returns the full depth."""
    full = AS.render_depth(model, data, camera, w, h, groups=None)
    own = AS.render_depth(model, data, camera, w, h, groups=set(AS.GROUP_ROBOT))
    is_robot = (np.isfinite(own) & (own < 3.0)
                & (np.abs(full - own) <= AS.ROBOT_DEPTH_TOL_M))
    return is_robot, full


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--poses", type=int, default=6,
                   help="how many random right-arm configurations to score")
    p.add_argument("--threshold", type=float, default=None,
                   help="RobotMasker distance_threshold in metres; default is "
                        "whatever RobotMasker itself uses, so this script "
                        "scores the shipped configuration unless told not to")
    p.add_argument("--sphere-buffer", type=float, default=None,
                   help="override the config's collision_sphere_buffer")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth-max", type=float, default=1.6)
    args = p.parse_args()

    import mujoco
    from teleop import approach_scene as AS
    from teleop import curobo_esdf as CE

    # AS.build(), not AS.BASE_XML. The two-render trick only works on a scene
    # where the world geoms have been moved into GROUP_WORLD; in the raw teleop
    # XML everything shares the robot's render groups, the robot-only render
    # draws the table too, and the "truth" mask comes back as 100% robot.
    from plan_trials_curobo import random_props
    fxy = (0.42, -0.16)
    props = random_props(np.random.default_rng(args.seed), fxy)
    path, _ = AS.build(fixture_xy=fxy, fixture_yaw=-90.0, props=props)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    cid = model.camera(AS.HEAD_CAM).id
    K = AS.intrinsics(float(model.cam_fovy[cid]), AS.CAM_W, AS.CAM_H)

    mkw = {} if args.threshold is None else {"distance_threshold": args.threshold}
    masker = CE.RobotMasker(sphere_buffer=args.sphere_buffer, **mkw)
    args.threshold = masker.distance_threshold
    offset = None
    try:
        from teleop import curobo_approach as CA
        offset = CA.pelvis_offset(AS.BASE_XML)
    except Exception as exc:
        sys.exit("could not get the pelvis offset: %s" % exc)
    print("masker: %d joints, distance_threshold %.0f mm, sphere buffer %s"
          % (len(masker.joint_names), 1000 * args.threshold,
             "config default" if args.sphere_buffer is None
             else "%.0f mm" % (1000 * args.sphere_buffer)))
    print("pelvis offset %s\n" % np.round(offset, 4))

    arm = [n for n in masker.joint_names if n.startswith("right_")
           and "dex1" not in n]
    adr = {n: model.jnt_qposadr[model.joint(n).id] for n in arm}
    lo = np.array([model.jnt_range[model.joint(n).id][0] for n in arm])
    hi = np.array([model.jnt_range[model.joint(n).id][1] for n in arm])
    rng = np.random.default_rng(args.seed)

    hdr = ("%-18s | %8s | %7s %7s | %7s %7s | %5s"
           % ("pose", "robot px", "MISSED", "of truth", "EXTRA", "of world",
              "IoU"))
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for i in range(args.poses):
        if i == 0:
            label = "home keyframe"
        else:
            q = lo + rng.random(len(arm)) * (hi - lo)
            # keep it in front of the body, where the head camera looks
            for n, v in zip(arm, q):
                data.qpos[adr[n]] = v
            label = "random %d" % i
        mujoco.mj_forward(model, data)

        truth, full = truth_mask(AS, model, data, AS.HEAD_CAM,
                                 AS.CAM_W, AS.CAM_H)
        depth = np.where(np.isfinite(full), full, 0.0).astype(np.float32)
        depth[depth > args.depth_max] = 0.0
        valid = depth > 0
        truth_v = truth & valid
        if truth_v.sum() < 200:
            rows.append((label, int(truth_v.sum()), None))
            print("%-18s | %8d | %s"
                  % (label, truth_v.sum(), "arm not in view, skipped"))
            continue

        T = AS.camera_pose(model, data, AS.HEAD_CAM)
        T_pelvis_cam = T.copy()
        T_pelvis_cam[:3, 3] -= offset

        qd = CE.joints_from_mujoco(model, data, masker.joint_names)
        _, pred = masker.mask(depth, K, T_pelvis_cam, qd)
        pred_v = pred & valid

        missed = int((truth_v & ~pred_v).sum())
        extra = int((pred_v & ~truth_v).sum())
        inter = int((truth_v & pred_v).sum())
        union = int((truth_v | pred_v).sum())
        world = int((valid & ~truth_v).sum())
        rows.append((label, int(truth_v.sum()), (missed, extra, inter, union)))
        print("%-18s | %8d | %7d %6.2f%% | %7d %6.2f%% | %5.3f"
              % (label, truth_v.sum(), missed,
                 100.0 * missed / max(truth_v.sum(), 1), extra,
                 100.0 * extra / max(world, 1), inter / max(union, 1)))

    print("-" * len(hdr))
    scored = [r for r in rows if r[2] is not None]
    if scored:
        tot_truth = sum(r[1] for r in scored)
        tot_missed = sum(r[2][0] for r in scored)
        print("over %d scored poses: %d of %d robot pixels missed (%.3f%%)"
              % (len(scored), tot_missed, tot_truth,
                 100.0 * tot_missed / max(tot_truth, 1)))
        print("MISSED is the number that matters -- those pixels become the")
        print("robot's own body in the obstacle map.")
    else:
        print("no pose put the arm in the head camera's view; nothing scored.")


if __name__ == "__main__":
    main()
