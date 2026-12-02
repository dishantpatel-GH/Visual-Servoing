#!/usr/bin/env python3
"""
Run the automatic approach on randomised scenes and record a video of each, so
the planner can be judged on more than the one layout it was written against.

    python plan_trials.py                       # 5 scenes, each with and without props
    python plan_trials.py --trials 8 --seed 7
    python plan_trials.py --no-video            # numbers only, much faster

Each trial randomises EVERYTHING that is not fixed by the robot: where the
fixture stands on the table, which way it faces, and how many props there are,
of what kind, what size and where. Every scene is then run twice -- once with
the props and once without, from the same fixture pose -- so the two videos
differ only in the clutter, and the clutter's effect can actually be seen.

WHAT TO WATCH FOR
    the wrist view at the end   the whole point: can the camera see the plate
    the mount during the move   the orange hulls are the part that reaches
                                270 mm out, and they are what comes closest
    the red boxes               what the planner knew about, built from the
                                head camera's depth -- not from the model. If
                                a prop has no red boxes on it, the planner was
                                blind to it, and that is a bug worth seeing.

Output goes to data/approach_trials/ (gitignored): one mp4 per run, plus
summary.json with every number the run produced.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import mujoco

from teleop import approach_scene as AS
from teleop import approach_ik as IK

OUT_DIR = ROOT / "data" / "approach_trials"
PANEL = (AS.CAM_W, AS.CAM_H)
FPS = 30

# Where the fixture may stand. Inside the table (x 0.23..0.67, y +/-0.45) and on
# the right arm's side of it, with a margin so the plate is never half off the
# edge. Deliberately WIDER than the region the planner was developed against:
# a trial set that only repeats the known-good layout proves nothing.
FIXTURE_X = (0.33, 0.58)
FIXTURE_Y = (-0.34, 0.04)

PROP_COUNT = (3, 6)
PROP_KEEP_OUT_M = 0.13      # props stay this far from the fixture centre
PROP_COLOURS = ["0.20 0.45 0.75 1", "0.75 0.65 0.25 1", "0.30 0.60 0.35 1",
                "0.60 0.25 0.55 1", "0.70 0.35 0.25 1", "0.35 0.35 0.70 1"]


def random_props(rng, fixture_xy):
    """Clutter on the table: random count, kind, size and place."""
    out, placed = [], []
    n = int(rng.integers(*PROP_COUNT))
    for i in range(n):
        for _ in range(60):                       # rejection-sample a free spot
            x = float(rng.uniform(0.27, 0.64))
            y = float(rng.uniform(-0.42, 0.34))
            if np.hypot(x - fixture_xy[0], y - fixture_xy[1]) < PROP_KEEP_OUT_M:
                continue
            if any(np.hypot(x - px, y - py) < 0.11 for px, py in placed):
                continue
            break
        else:
            continue
        placed.append((x, y))
        if rng.random() < 0.5:
            r = float(rng.uniform(0.018, 0.040))
            hl = float(rng.uniform(0.030, 0.095))
            size, kind, dz = (r, hl), "cylinder", hl
        else:
            hx = float(rng.uniform(0.025, 0.075))
            hy = float(rng.uniform(0.025, 0.055))
            hz = float(rng.uniform(0.010, 0.050))
            size, kind, dz = (hx, hy, hz), "box", hz
        out.append((f"prop_{i}", kind, size, (x, y, dz),
                    PROP_COLOURS[i % len(PROP_COLOURS)]))
    return out


def scene_camera(lookat, distance=1.5, azimuth=150.0, elevation=-22.0):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


def label(img, text, row=0, colour=(0, 255, 0), scale=0.62):
    import cv2
    for col, th in (((0, 0, 0), 4), (colour, 1)):
        cv2.putText(img, text, (12, 26 + 25 * row), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, col, th, cv2.LINE_AA)


def run_one(tag, fixture_xy, fixture_yaw, props, out_dir, make_video=True,
            hold_s=1.2, verbose=True):
    """One scene, planned and (optionally) filmed. Returns the record."""
    import cv2
    t_start = time.time()
    rec = {"tag": tag, "fixture_xy": list(fixture_xy), "fixture_yaw": fixture_yaw,
           "n_props": len(props)}

    # 1. the scene, and the head camera's view of it from the rest pose
    path, fr = AS.build(fixture_xy=tuple(fixture_xy), fixture_yaw=fixture_yaw,
                        props=props)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    q_rest = AS.rest_arm_q(model)
    AS.set_arm_q(model, data, q_rest)
    P, st = IK.scene_points(model, data)
    T_site0 = AS.pose(data.site("right_tcp").xpos, data.site("right_tcp").xmat)
    T_plate = fr["T_world_plate"]
    carve = [(T_plate[:3, 3], IK.PLATE_CARVE_M)]
    # The UNPRUNED set as well, because the two ways a prop can be missing from
    # the planner's world are completely different problems and must not be
    # reported as one. "The depth never saw it" is a bug -- the arm could drive
    # straight through it. "It was pruned because it is nowhere near the move"
    # is the pruning working. Comparing against the pruned set alone cannot
    # tell them apart, and would have cried wolf on every distant prop.
    allb, _ = IK.obstacle_boxes(P, exclude=carve, keep_near=None,
                                max_boxes=10 ** 6, floor_z=fr["table_top"] - 0.05)
    boxes, bst = IK.obstacle_boxes(
        P, exclude=carve, keep_near=(T_site0[:3, 3], T_plate[:3, 3]),
        floor_z=fr["table_top"] - 0.05)
    rec["points"], rec["boxes"] = st["points"], bst["boxes"]

    A = np.array([c for c, _ in allb]) if allb else np.zeros((0, 3))
    C = np.array([c for c, _ in boxes]) if boxes else np.zeros((0, 3))
    seen = []
    for name, _, size, (x, y, dz), _ in props:
        c = np.array([x, y, fr["table_top"] + dz])
        reach = float(max(size)) + 0.05
        d_all = float(np.linalg.norm(A - c, axis=1).min()) if len(A) else np.inf
        d_kept = float(np.linalg.norm(C - c, axis=1).min()) if len(C) else np.inf
        seen.append({"prop": name,
                     "seen_by_depth": bool(d_all < reach),
                     "kept_after_pruning": bool(d_kept < reach),
                     "nearest_voxel_m": d_all})
    rec["props_seen"] = seen
    rec["props_unseen"] = [p["prop"] for p in seen if not p["seen_by_depth"]]

    # 2. choose a pose and fly to it
    ik = IK.ApproachIK(boxes=boxes)
    best, tried = IK.search_viewing_pose(ik, T_plate, q_rest, verbose=verbose)
    rec["candidates"] = len(tried)
    if best is None:
        rec["ok"], rec["reason"] = False, "no pose found"
        rec["seconds"] = time.time() - t_start
        return rec
    res = ik.solve_via(best["target"], q_rest, record=True)
    r, az, el, roll = best["key"]
    rec.update(ok=bool(res["ok"]), range_mm=r * 1000, azimuth_deg=az,
               elevation_deg=el, roll_deg=roll,
               clearance_mm=res["path_clearance_m"] * 1000,
               clearance_at=res["path_clearance_at"],
               margin_rad=res["margin_rad"], tight_joint=res["tight_joint"],
               pos_err_mm=res["pos_err_m"] * 1000, rot_err_deg=res["rot_err_deg"],
               steps=len(res["traj"]))

    # 3. what the wrist camera actually sees from where the arm ended up --
    #    read off the model, not off the pose the search was aiming at
    path, fr = AS.build(fixture_xy=tuple(fixture_xy), fixture_yaw=fixture_yaw,
                        props=props, boxes=boxes)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    AS.set_arm_q(model, data, res["q"])
    T_opt = AS.pose(data.body("right_hand_cam_optical").xpos,
                    data.body("right_hand_cam_optical").xmat)
    f = AS.framing(np.linalg.inv(T_opt) @ fr["T_world_plate"])
    rec["sees_plate"] = bool(f["visible"])
    rec["plate_mm"] = [f["z_min"] * 1000, f["z_max"] * 1000]
    rec["frame_margin_px"] = f["margin_px"]
    rec["within_50cm"] = bool(f["z_max"] <= IK.RANGE_M[1])

    if not make_video:
        rec["seconds"] = time.time() - t_start
        return rec

    # 4. film it
    out_dir.mkdir(parents=True, exist_ok=True)
    vid = out_dir / f"{tag}.mp4"
    w, h = PANEL
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                             (2 * w, h))
    scene = mujoco.Renderer(model, height=h, width=w)
    wrist = mujoco.Renderer(model, height=h, width=w)
    cam = scene_camera(T_plate[:3, 3])
    for r_ in (scene, wrist):
        r_._scene_option.geomgroup[AS.GROUP_COLLISION] = 1
    try:
        traj = res["traj"] + [res["traj"][-1]] * int(hold_s * FPS)
        for i, q in enumerate(traj):
            AS.set_arm_q(model, data, q)
            mujoco.mj_forward(model, data)
            scene.update_scene(data, camera=cam)
            wrist.update_scene(data, camera="hand_cam")
            a = cv2.cvtColor(scene.render().copy(), cv2.COLOR_RGB2BGR)
            b = cv2.cvtColor(wrist.render().copy(), cv2.COLOR_RGB2BGR)
            frac = min(i, len(res["traj"]) - 1) / max(len(res["traj"]) - 1, 1)
            label(a, f"{tag}", 0)
            label(a, f"fixture ({fixture_xy[0]*1000:.0f}, {fixture_xy[1]*1000:.0f}) mm "
                     f"yaw {fixture_yaw:+.0f}   {len(props)} props   "
                     f"{len(boxes)} obstacle boxes", 1, (200, 200, 255))
            label(a, f"blind move {100*frac:3.0f}%   clears "
                     f"{res['path_clearance_m']*1000:.0f} mm", 2, (0, 220, 255))
            label(b, "WRIST D405 -- what the pick servo will get", 0)
            if i >= len(res["traj"]) - 1:
                label(b, ("plate IN VIEW " if f["visible"] else "PLATE NOT IN VIEW ")
                         + f"{f['z_min']*1000:.0f}-{f['z_max']*1000:.0f} mm", 1,
                      (0, 255, 0) if f["visible"] else (0, 0, 255))
            writer.write(np.hstack([a, b]))
    finally:
        writer.release()
        scene.close()
        wrist.close()
    rec["video"] = str(vid)
    rec["seconds"] = time.time() - t_start
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="no per-search output")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    results = []
    for t in range(args.trials):
        fx = float(rng.uniform(*FIXTURE_X))
        fy = float(rng.uniform(*FIXTURE_Y))
        yaw = float(rng.uniform(-180.0, 180.0))
        props = random_props(rng, (fx, fy))
        print(f"\n{'='*78}\nTRIAL {t}: fixture ({fx*1000:.0f}, {fy*1000:.0f}) mm, "
              f"yaw {yaw:+.0f} deg, {len(props)} props\n{'='*78}")
        for cond, pr in (("props", props), ("bare", [])):
            tag = f"trial{t}_{cond}"
            print(f"\n--- {tag} ---")
            r = run_one(tag, (fx, fy), yaw, pr, out,
                        make_video=not args.no_video, verbose=not args.quiet)
            results.append(r)
            if r["ok"]:
                print(f"[{tag}] OK  sees the plate: {r['sees_plate']}  "
                      f"{r['plate_mm'][0]:.0f}-{r['plate_mm'][1]:.0f} mm  "
                      f"clears {r['clearance_mm']:.0f} mm  ({r['seconds']:.0f} s)")
            else:
                print(f"[{tag}] FAILED: {r.get('reason','route did not arrive')} "
                      f"({r['seconds']:.0f} s)")
            (out / "summary.json").write_text(json.dumps(results, indent=1))

    print(f"\n{'='*78}\nSUMMARY\n{'='*78}")
    head = ("trial", "ok", "sees", "range mm", "clear mm", "margin", "boxes",
            "props the depth MISSED")
    print(f"{head[0]:16s} {head[1]:>3s} {head[2]:>5s} {head[3]:>10s} "
          f"{head[4]:>9s} {head[5]:>7s} {head[6]:>6s}  {head[7]}")
    for r in results:
        blind = r.get("props_unseen", [])
        pm = r.get("plate_mm")
        rng_s = f"{pm[0]:.0f}-{pm[1]:.0f}" if pm else "-"
        cl_s = f"{r['clearance_mm']:.0f}" if r.get("clearance_mm") is not None else "-"
        mg_s = f"{r['margin_rad']:.2f}" if r.get("margin_rad") is not None else "-"
        print(f"{r['tag']:16s} {('Y' if r.get('ok') else 'N'):>3s} "
              f"{('Y' if r.get('sees_plate') else 'N'):>5s} {rng_s:>10s} "
              f"{cl_s:>9s} {mg_s:>7s} {str(r.get('boxes', '-')):>6s}  "
              f"{','.join(blind) or '-'}")
    n_ok = sum(1 for r in results if r.get("ok") and r.get("sees_plate"))
    print(f"\n{n_ok}/{len(results)} runs ended with the plate in the wrist camera's view")
    print(f"videos and summary.json in {out}")


if __name__ == "__main__":
    main()
