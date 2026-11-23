#!/usr/bin/env python3
"""
Register the tibial plate on frames of a recording, the way the live runner's
search does, and track it for a while after each: does the first
identification lead to a pose on the plate? (fp_realsense_tibial_plate.py)

Runs in the FoundationPose container (GPU), on a record_d405.py recording with
depth (colour.mp4, depth_u16.raw, meta.json):

    docker exec -it foundationpose_vs bash -lc "cd third_party/FoundationPose && \\
        PYTHONPATH=/tmp/ul84 python ../../scripts/check_plate_registration.py \\
        ../../data/recordings/d405_20261103_154201 --yolo"

Per start frame: the detector's verdict, registration (hypotheses, seconds,
rim / notch on image edges, accepted or why not), then --track frames of
tracking -- how many passed the per-frame checks. With SAM2 labels for the
recording (data/plate_sam/<recording>/, perception/train_plate_yolo.py) each
pose is also scored: the share of the plate's projected top outline that
falls on the labelled plate (a pose on the plate: 0.9 or more).
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPDIR = os.path.join(ROOT, "third_party", "FoundationPose")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--starts", default="", help="comma-separated start frames (default: 12 spread out)")
    ap.add_argument("--track", type=int, default=30, help="frames tracked after each registration")
    ap.add_argument("--yolo", nargs="?", const="default", default=None,
                    help="find the plate with YOLO (optionally a weights path)")
    ap.add_argument("--save", help="write an image per registration and per scored tracked "
                                   "frame here: the pose's rim (green accepted / red rejected), "
                                   "the label's outline in magenta")
    a = ap.parse_args()

    sys.path.insert(0, FPDIR)
    argv = ["x"] + ([] if a.yolo is None else ["--yolo"] + ([] if a.yolo == "default" else [a.yolo]))
    sys.argv, keep = argv, sys.argv
    import fp_realsense_tibial_plate as P
    args = P.build_parser().parse_args(argv[1:])
    sys.argv = keep
    import trimesh
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr

    mesh = trimesh.load(args.mesh, force="mesh")
    geom = P.PlateGeometry(mesh, args.hull_planes)
    yolo = P.PlateYolo(args.yolo, args.yolo_conf, args.yolo_imgsz) if args.yolo else None
    metal = lambda patch: P.metal_mask(patch, args.metal_v_min, args.metal_s_max)  # noqa: E731
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                         symmetry_tfs=None, scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
                         debug=0, glctx=dr.RasterizeCudaContext())
    P.prune_hypotheses(est, args.facing_max)
    grid = est.rot_grid

    run = a.recording
    meta = json.load(open(os.path.join(run, "meta.json")))
    W, H = int(meta["width"]), int(meta["height"])
    K = np.asarray(meta["K"], float)
    depth = np.memmap(os.path.join(run, "depth_u16.raw"), np.uint16, "r").reshape(-1, H, W)
    cap = cv2.VideoCapture(os.path.join(run, "colour.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lab_dir = os.path.join(ROOT, "data", "plate_sam", os.path.basename(os.path.normpath(run)))

    def frame(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        dm = depth[i].astype(np.float32) * meta["depth_scale"]
        return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dm, np.where(
            (dm > args.z_min) & (dm < args.z_max), dm, 0.0)

    def on_plate(T, i):
        """Share of the projected top outline on the SAM2-labelled plate, or None."""
        p = os.path.join(lab_dir, f"{i:06d}.png")
        if not os.path.exists(p):
            return None
        lab = cv2.dilate(cv2.imread(p, cv2.IMREAD_GRAYSCALE), np.ones((7, 7), np.uint8)) > 0
        uv, _ = P.project(K, T, geom.rim_loops[0])
        sil = np.zeros((H, W), np.uint8)
        cv2.fillPoly(sil, [np.round(uv).astype(np.int32)], 1)
        return float(lab[sil > 0].mean()) if sil.any() else 0.0

    def dent_mid(poly_or_mask):
        """Midpoint of the lips of the deepest dent in an outline (px), or None."""
        if poly_or_mask.ndim == 2 and poly_or_mask.shape[1] != 2:
            cs = cv2.findContours(poly_or_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            if not cs:
                return None
            c = max(cs, key=cv2.contourArea)
        else:
            c = poly_or_mask.reshape(-1, 1, 2).astype(np.int32)
        cs_ = cv2.approxPolyDP(c, 1.0, True)
        try:
            d = cv2.convexityDefects(cs_, cv2.convexHull(cs_, returnPoints=False))
        except cv2.error:
            return None
        if d is None:
            return None
        s_, e_, _, _ = d[int(np.argmax(d[:, 0, 3])), 0]
        return 0.5 * (cs_[s_, 0] + cs_[e_, 0]).astype(float)

    def notch_on_plate(T, i):
        """
        Which way round: how far the pose's notch (the mouth of the projected top
        outline's dent) is from the labelled plate's dent, as a share of the
        plate's length in the image. The right way round they coincide (~0);
        turned 180 deg the pose's notch is on the far side (~0.5 or more). The
        label also covers the tray's side walls seen at a slant, so its dent is
        shallower than the outline's, but it is still where the notch is.
        None without a label.
        """
        p = os.path.join(lab_dir, f"{i:06d}.png")
        if not os.path.exists(p):
            return None
        lab = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        uv = P.project(K, T, geom.rim_loops[0])[0]
        a_, b_ = dent_mid(lab), dent_mid(np.round(uv))
        if a_ is None or b_ is None:
            return None
        return float(np.linalg.norm(a_ - b_) / max(np.ptp(uv, 0).max(), 1.0))

    def save(name, bgr, T, colour, text, i):
        if not a.save:
            return
        os.makedirs(a.save, exist_ok=True)
        im = bgr.copy()
        p = os.path.join(lab_dir, f"{i:06d}.png")
        if os.path.exists(p):
            cs = cv2.findContours(cv2.imread(p, cv2.IMREAD_GRAYSCALE), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_NONE)[0]
            cv2.drawContours(im, cs, -1, (255, 0, 255), 1)
        P.draw_rim(im, K, T, geom, colour)
        cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        cv2.imwrite(os.path.join(a.save, name), im)

    starts = ([int(s) for s in a.starts.split(",")] if a.starts else
              [int(v) // 2 * 2 for v in np.linspace(40, n - a.track - 2, 12)])
    n_ok = n_on = n_turned = 0
    for s in starts:
        bgr, rgb, dm, dfp = frame(s)
        mask, info = (P.detect_plate_yolo(bgr, dm, K, geom, args, yolo) if yolo is not None
                      else P.detect_plate(rgb, dm, K, geom, args))
        if mask is None:
            print(f"frame {s}: not found ({info['reason']})")
            continue
        r = P.register_plate(est, grid, rgb, dm, dfp, K, mask, geom, args, metal, fast=True)
        if not r["ok"] and r["fast"]:
            r = P.register_plate(est, grid, rgb, dm, dfp, K, mask, geom, args, metal, fast=False)
        v = r["verify"] or {}
        line = (f"frame {s}: {info['reason']}; registered from {r['n_hyp']} hypotheses in "
                f"{r['seconds']:.2f} s, rim {v.get('rim', float('nan')):.0%} notch "
                f"{v.get('notch', float('nan')):.0%}: {'ACCEPTED' if r['ok'] else 'rejected: ' + r['reason']}")
        save(f"{s:06d}_reg.jpg", bgr, r["T"], (0, 255, 0) if r["ok"] else (0, 0, 255),
             f"{s}: {'accepted' if r['ok'] else r['reason']}", s)
        nt = notch_on_plate(r["T"], s)
        way = "" if nt is None else f"; notch {'RIGHT way round' if nt < 0.3 else 'TURNED 180'} ({nt:.2f} of the plate from the label's)"
        if not r["ok"]:
            sc0 = on_plate(r["T"], s)
            print(line + (f"; the rejected pose on the labelled plate {sc0:.0%}" if sc0 is not None else "")
                  + way)
            continue
        n_ok += 1
        n_turned += nt is not None and nt >= 0.3
        line += way
        sc = [on_plate(r["T"], s)]
        good, t0 = 0, time.perf_counter()
        for i in range(s + 1, min(s + 1 + a.track, n)):
            bgr_i, rgb_i, dm_i, dfp_i = frame(i)
            T, q, _, _ = P.track_plate(est, rgb_i, dm_i, dfp_i, K, geom, args, metal)
            good += bool(q["ok"])
            if i % 10 == 0:
                sc.append(on_plate(T, i))
                save(f"{s:06d}_track_{i:06d}.jpg", bgr_i, T, (0, 255, 0) if q["ok"] else (0, 165, 255),
                     f"{i}: {'valid' if q['ok'] else q['reason']}; on plate "
                     + (f"{sc[-1]:.0%}" if sc[-1] is not None else "?"), i)
        sc = [x for x in sc if x is not None]
        n_on += bool(sc) and min(sc) >= 0.9
        print(line + f"; tracked {good}/{a.track} frames valid "
              f"({(time.perf_counter() - t0) / max(a.track, 1) * 1000:.0f} ms each)"
              + (f"; on the labelled plate {min(sc):.0%} (worst of {len(sc)})" if sc else ""))
        est.pose_last = None
    print(f"[check] {n_ok} of {len(starts)} registrations accepted; {n_on} checked on the labelled "
          f"plate; {n_turned} accepted the wrong way round")


if __name__ == "__main__":
    main()
