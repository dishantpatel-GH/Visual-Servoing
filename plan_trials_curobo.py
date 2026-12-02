#!/usr/bin/env python3
"""
Run the cuRobo approach on randomised scenes and film each one.

    ~/miniforge3/envs/curobo/bin/python plan_trials_curobo.py
    ~/miniforge3/envs/curobo/bin/python plan_trials_curobo.py --trials 8 --seed 7
    ~/miniforge3/envs/curobo/bin/python plan_trials_curobo.py --no-video

RUN IN THE curobo ENV.

Every trial randomises everything that is not fixed by the robot: where the
fixture stands on the table, which way it faces, and how many props there are,
of what kind, what size and where. Each scene is run twice -- once with the
props and once without, from the same fixture pose -- so the two videos differ
only in the clutter and its effect can actually be seen.

WHAT TO WATCH FOR
    the wrist view at the end   the whole point: can the camera see the plate
    the mount during the move   the part that reaches 270 mm out, and the
                                first thing to hit anything
    the red boxes               what the planner knew about, built from the
                                head camera's depth, NOT from the model. A prop
                                with no red boxes on it is one the planner was
                                blind to, and that is worth seeing.

ONE PROCESS PER TRIAL, deliberately. cuRobo holds CUDA graphs that a `del` does
not release, so building ten solvers in one process walks into an out-of-memory
error that looks like a planning failure. A subprocess per trial also means one
crash cannot take the set down.

AND EVERY ENTRY POINT IS GUARDED BY __main__. PyTorch's inductor spawns compile
workers that RE-IMPORT the main module; without the guard the whole script runs
a second time and builds a second solver on the same GPU. That cost hours here:
it halved the apparent GPU memory and sent me tuning optimisers and trimming
collision spheres to fix a shortage that was self-inflicted. If a script in this
project touches torch, it needs the guard.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "data" / "approach_trials_curobo"
FPS = 30

FIXTURE_X = (0.33, 0.52)
FIXTURE_Y = (-0.30, 0.02)
PROP_COUNT = (3, 6)
PROP_KEEP_OUT_M = 0.13
PROP_COLOURS = ["0.20 0.45 0.75 1", "0.75 0.65 0.25 1", "0.30 0.60 0.35 1",
                "0.60 0.25 0.55 1", "0.70 0.35 0.25 1", "0.35 0.35 0.70 1"]


def random_props(rng, fixture_xy):
    out, placed = [], []
    for i in range(int(rng.integers(*PROP_COUNT))):
        for _ in range(60):
            x = float(rng.uniform(0.27, 0.62))
            y = float(rng.uniform(-0.40, 0.32))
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
            size, kind, dz = [r, hl], "cylinder", hl
        else:
            size = [float(rng.uniform(0.025, 0.075)), float(rng.uniform(0.025, 0.055)),
                    float(rng.uniform(0.010, 0.050))]
            kind, dz = "box", size[2]
        out.append([f"prop_{i}", kind, size, [x, y, dz],
                    PROP_COLOURS[i % len(PROP_COLOURS)]])
    return out


def label(img, text, row=0, colour=(0, 255, 0), scale=0.62):
    import cv2
    for col, th in (((0, 0, 0), 4), (colour, 1)):
        cv2.putText(img, text, (12, 26 + 25 * row), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, col, th, cv2.LINE_AA)


def verify_path(model, data, traj, arm="right"):
    """
    Sweep the planned trajectory in MuJoCo and measure how close the arm comes
    to the REAL table, fixture, plate and props -- the meshes, not the voxels
    the planner was given.

    This is the check the first round of trials did not have. Everything else
    reports what cuRobo believed, and cuRobo believes the scene it was handed;
    if that scene is missing the table, the report is confident and wrong. Here
    the geometry is MuJoCo's own, so it can disagree.
    """
    import mujoco
    from teleop import approach_scene as AS
    hand = AS.subtree_geoms(model, f"{arm}_elbow_link")
    world = [g for g in range(model.ngeom)
             if model.geom_group[g] == AS.GROUP_WORLD
             and (model.geom_contype[g] or model.geom_conaffinity[g])]
    if not hand or not world:
        return {"checked": False}
    ft = np.zeros(6)
    worst, where, at = np.inf, "", -1
    for i, q in enumerate(traj):
        AS.set_arm_q(model, data, q)
        mujoco.mj_forward(model, data)
        for h in hand:
            for o in world:
                v = mujoco.mj_geomDistance(model, data, h, o, 0.5, ft)
                if v < worst:
                    worst, where, at = v, (f"{model.geom(h).name or h} vs "
                                           f"{model.geom(o).name or o}"), i
    return {"checked": True, "min_clearance_m": float(worst), "at": where,
            "step": int(at), "n_steps": len(traj)}


def run_one(spec, out_dir, make_video=True, hold_s=1.2):
    """One scene: depth -> obstacles -> a pose -> a route -> a video."""
    import cv2
    import mujoco
    from teleop import approach_scene as AS
    from teleop import curobo_approach as CA

    t_start = time.time()
    tag = spec["tag"]
    props = [tuple(p[:2]) + (tuple(p[2]), tuple(p[3]), p[4]) for p in spec["props"]]
    fxy, yaw = tuple(spec["fixture_xy"]), spec["fixture_yaw"]
    rec = dict(spec)

    path, fr = AS.build(fixture_xy=fxy, fixture_yaw=yaw, props=props)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    q_rest = AS.rest_arm_q(model)
    AS.set_arm_q(model, data, q_rest)

    P, st = AS.scene_points(model, data)
    # Fill what the camera cannot see behind what it can -- see ray_extrude().
    P = AS.ray_extrude(P, st["T_world_cam"][:3, 3])
    T_site0 = AS.pose(data.site("right_tcp").xpos, data.site("right_tcp").xmat)
    T_plate = fr["T_world_plate"]
    carve = [(T_plate[:3, 3], AS.PLATE_CARVE_M)]
    # EVERYTHING THE DEPTH SEES, with no cap and no pruning.
    #
    # The first version of this kept the 90 voxels nearest the straight line to
    # the plate, a limit inherited from mink where each obstacle was a row in a
    # QP. The flat tabletop under that line filled the quota, so the table
    # EDGES and the props were thrown away -- 0 of 5 props survived in one
    # trial -- and the arm drove through them, because the planner had never
    # been told they were there. cuRobo has no such limit: all 770 voxels cost
    # 2.34 GiB of 7.6 and 121 s against 55 s. Paying that is not optional; a
    # planner that does not know about the table is not a planner.
    boxes, bst = AS.obstacle_boxes(P, exclude=carve, keep_near=None,
                                   max_boxes=None,
                                   floor_z=fr["table_top"] - 0.05,
                                   extrude_to=fr["table_top"] - 0.06)
    allb = boxes
    rec.update(points=st["points"], boxes=bst["boxes"])

    # Did the depth see each prop at all? Separate from "was it pruned as far
    # from the move" -- the first is a bug, the second is the pruning working.
    A = np.array([c for c, _ in allb]) if allb else np.zeros((0, 3))
    unseen = []
    for name, _, size, (x, y, dz), _ in props:
        c = np.array([x, y, fr["table_top"] + dz])
        d = float(np.linalg.norm(A - c, axis=1).min()) if len(A) else np.inf
        if d > max(size) + 0.05:
            unseen.append(name)
    rec["props_unseen"] = unseen

    # Two obstacle models over the SAME depth image, so a difference in the
    # verified clearance is attributable to the obstacle model and nothing
    # else. In esdf mode the cuboids above are still fitted, but only as
    # diagnostics (the props-seen check and the video overlay); the planner
    # never sees them.
    mode = spec.get("obstacles", "boxes")
    rec["obstacles"] = mode
    if mode == "esdf":
        from teleop import curobo_esdf as CE
        t_e = time.time()
        depth_h, K_h, T_h = CE.head_depth(model, data)
        emap = CE.HeadCamEsdf(depth_h.shape, CA.pelvis_offset(AS.BASE_XML))
        emap.integrate(depth_h, K_h, T_h)
        scene = emap.scene()
        rec["esdf_s"] = time.time() - t_e
        print(f"[esdf] depth -> TSDF -> ESDF in {rec['esdf_s']*1e3:.0f} ms "
              f"(vs {len(boxes)} cuboids)")
        app = CA.CuroboApproach(scene=scene)
    else:
        app = CA.CuroboApproach(boxes=boxes)
    out = CA.plan_approach(app, T_plate, q_rest, verbose=True)
    if out is None:
        rec.update(ok=False, reason="no pose found", seconds=time.time() - t_start)
        return rec
    r_, az, el = out["key"]
    rec.update(ok=True, range_mm=r_ * 1000, azimuth_deg=az, elevation_deg=el,
               roll_deg=out["roll_deg"], margin_rad=out["margin_rad"],
               n_eyes=out["n_eyes"], n_poses=out["n_poses"],
               n_reachable=out["n_reachable"], steps=out["plan"]["steps"],
               plan_source=out["plan"]["source"], plan_s=out["plan"]["seconds"],
               search_s=out["seconds"])

    # What the wrist camera really sees from where the arm ended up, read off
    # the MuJoCo model rather than the pose the search aimed at.
    path, fr = AS.build(fixture_xy=fxy, fixture_yaw=yaw, props=props, boxes=boxes)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    AS.set_arm_q(model, data, out["q"])
    T_opt = AS.pose(data.body("right_hand_cam_optical").xpos,
                    data.body("right_hand_cam_optical").xmat)
    f = AS.framing(np.linalg.inv(T_opt) @ fr["T_world_plate"])
    rec.update(sees_plate=bool(f["visible"]), frame_margin_px=f["margin_px"],
               plate_mm=[f["z_min"] * 1000, f["z_max"] * 1000],
               within_50cm=bool(f["z_max"] <= AS.RANGE_M[1]))

    v = verify_path(model, data, out["traj"])
    rec["path_check"] = v
    if v.get("checked"):
        rec["real_clearance_mm"] = v["min_clearance_m"] * 1000
        print(f"[verify] against MuJoCo's real geometry the path clears "
              f"{v['min_clearance_m']*1000:+.1f} mm at step {v['step']}/{v['n_steps']}"
              f"  ({v['at']})", flush=True)

    if make_video:
        out_dir.mkdir(parents=True, exist_ok=True)
        vid = out_dir / f"{tag}.mp4"
        w, h = AS.CAM_W, AS.CAM_H
        writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                                 (2 * w, h))
        scene = mujoco.Renderer(model, height=h, width=w)
        wrist = mujoco.Renderer(model, height=h, width=w)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = T_plate[:3, 3]
        cam.distance, cam.azimuth, cam.elevation = 1.5, 150.0, -22.0
        for r2 in (scene, wrist):
            r2._scene_option.geomgroup[AS.GROUP_COLLISION] = 1
        try:
            traj = list(out["traj"]) + [out["traj"][-1]] * int(hold_s * FPS)
            for i, q in enumerate(traj):
                AS.set_arm_q(model, data, q)
                mujoco.mj_forward(model, data)
                scene.update_scene(data, camera=cam)
                wrist.update_scene(data, camera="hand_cam")
                a = cv2.cvtColor(scene.render().copy(), cv2.COLOR_RGB2BGR)
                b = cv2.cvtColor(wrist.render().copy(), cv2.COLOR_RGB2BGR)
                frac = min(i, len(out["traj"]) - 1) / max(len(out["traj"]) - 1, 1)
                label(a, f"{tag}   cuRobo", 0)
                label(a, f"fixture ({fxy[0]*1000:.0f}, {fxy[1]*1000:.0f}) mm yaw "
                         f"{yaw:+.0f}   {len(props)} props   {len(boxes)} obstacle boxes",
                      1, (200, 200, 255))
                label(a, f"blind move {100*frac:3.0f}%   {r_*1000:.0f} mm away, "
                         f"az {az:+.0f} el {el:+.0f} roll {out['roll_deg']:+.0f}",
                      2, (0, 220, 255))
                label(b, "WRIST D405 -- what the pick servo will get", 0)
                if i >= len(out["traj"]) - 1:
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
    ap.add_argument("--spec", default=None, help="internal: run one trial from a file")
    ap.add_argument("--obstacles", choices=("boxes", "esdf"), default="boxes",
                    help="boxes: fit cuboids to the depth ourselves (1.9 s). "
                         "esdf: cuRobo's native TSDF/ESDF from the same depth "
                         "image (10 ms). See teleop/curobo_esdf.py")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.spec:                      # the child: one trial, then exit
        spec = json.loads(Path(args.spec).read_text())
        rec = run_one(spec, out, make_video=not args.no_video)
        Path(args.spec).with_suffix(".result.json").write_text(json.dumps(rec, indent=1))
        return

    rng = np.random.default_rng(args.seed)
    specs = []
    for t in range(args.trials):
        fx = float(rng.uniform(*FIXTURE_X))
        fy = float(rng.uniform(*FIXTURE_Y))
        yaw = float(rng.uniform(-180.0, 180.0))
        props = random_props(rng, (fx, fy))
        for cond, pr in (("props", props), ("bare", [])):
            specs.append({"tag": f"trial{t}_{cond}", "trial": t, "condition": cond,
                          "fixture_xy": [fx, fy], "fixture_yaw": yaw, "props": pr,
                          "obstacles": args.obstacles})

    results = []
    for i, spec in enumerate(specs):
        f = out / f"{spec['tag']}.spec.json"
        f.write_text(json.dumps(spec, indent=1))
        print(f"\n{'='*78}\n[{i+1}/{len(specs)}] {spec['tag']}: fixture "
              f"({spec['fixture_xy'][0]*1000:.0f}, {spec['fixture_xy'][1]*1000:.0f}) mm, "
              f"yaw {spec['fixture_yaw']:+.0f} deg, {len(spec['props'])} props\n{'='*78}",
              flush=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--spec", str(f),
               "--out", str(out)] + (["--no-video"] if args.no_video else [])
        subprocess.run(cmd, cwd=str(ROOT))
        rf = f.with_suffix(".result.json")
        if rf.exists():
            results.append(json.loads(rf.read_text()))
        else:
            results.append({**spec, "ok": False, "reason": "the trial crashed"})
        (out / "summary.json").write_text(json.dumps(results, indent=1))

    print(f"\n{'='*78}\nSUMMARY\n{'='*78}")
    hdr = ("trial", "ok", "sees", "plate mm", "margin", "boxes", "real mm", "s",
           "props the depth MISSED")
    print(f"{hdr[0]:16s} {hdr[1]:>3s} {hdr[2]:>5s} {hdr[3]:>10s} {hdr[4]:>7s} "
          f"{hdr[5]:>6s} {hdr[6]:>6s} {hdr[7]:>5s}  {hdr[8]}")
    for r in results:
        pm = r.get("plate_mm")
        rng_s = f"{pm[0]:.0f}-{pm[1]:.0f}" if pm else "-"
        mg = r.get("margin_rad")
        mg_s = f"{mg:.2f}" if mg is not None else "-"
        secs = r.get("seconds", 0.0)
        print(f"{r['tag']:16s} {('Y' if r.get('ok') else 'N'):>3s} "
              f"{('Y' if r.get('sees_plate') else 'N'):>5s} {rng_s:>10s} "
              f"{mg_s:>7s} {str(r.get('boxes', '-')):>6s} "
              f"{(f'{rc:.0f}' if (rc := r.get('real_clearance_mm')) is not None else '-'):>7s} {secs:5.0f}  "
              f"{','.join(r.get('props_unseen', [])) or '-'}")
    n = sum(1 for r in results if r.get("ok") and r.get("sees_plate"))
    print(f"\n{n}/{len(results)} runs ended with the plate in the wrist camera's view")
    print(f"videos and summary.json in {out}")


if __name__ == "__main__":
    main()
