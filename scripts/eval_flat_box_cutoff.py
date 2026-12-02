#!/usr/bin/env python3
"""
Does the flat box runner register the box when only part of it is in the
image (fp_realsense_flat_box.py)?

Real frames of a capture where the whole box is in view (a published pose of
a --replay of it, 100% in frame) are registered as they are -- the reference
-- and then cropped so the image edge cuts the box down to a chosen share of
it in frame: from below (the head camera's usual case), from the left and from
the right. Cropping keeps the real pixels and depth; only the image ends
sooner (K moves with a left crop). Each crop is registered from scratch with
the runner's own detector, registration and checks (as fp_realsense_box.run()
does them), and the accepted pose compared with the reference: its centre (mm)
and its turn (deg, modulo the box's symmetries). Run with and without
--no-complete to see what the completed centres do.

    # in the FoundationPose container
    python scripts/eval_flat_box_cutoff.py --yolo runs/flat_box_yolo/nov27_heldout_mix/weights/best.pt
    python scripts/eval_flat_box_cutoff.py --frames 12 --shares 0.5 0.3

Reads data/replays/flat_box_<session><suffix>/telemetry.jsonl for the frames.
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="session_20261127_152123")
    ap.add_argument("--suffix", default="_yolo_new", help="the replay whose poses pick the frames")
    ap.add_argument("--yolo", default=None, help="weights (default: the runner's)")
    ap.add_argument("--frames", type=int, default=24, help="frames, spread over the capture")
    ap.add_argument("--shares", type=float, nargs="+", default=[0.5, 0.4, 0.3, 0.2],
                    help="share of the box left in frame by each crop")
    ap.add_argument("--sides", nargs="+", default=["bottom", "left", "right"])
    ap.add_argument("--min-in-frame", type=float, default=0.2)
    ap.add_argument("--wrong-mm", type=float, default=20.0, help="an accepted pose this far off is wrong")
    ap.add_argument("--wrong-deg", type=float, default=10.0)
    ap.add_argument("--verbose", action="store_true", help="every crop's outcome")
    ap.add_argument("--no-compare", action="store_true", help="skip the --no-complete pass")
    ap.add_argument("--dump", help="write the wrong poses (frame, side, share, T, T_ref) to this JSON")
    ap.add_argument("--only", nargs="*", type=int, help="only these frames")
    a = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, "third_party", "FoundationPose"))
    argv, sys.argv = sys.argv, [sys.argv[0]]
    import fp_realsense_flat_box  # noqa: F401  (gives the box runner the flat box)
    import fp_realsense_box as B
    import trimesh
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr
    sys.argv = argv

    cfg = B.build_parser().parse_args(["--yolo"] + ([a.yolo] if a.yolo else [])
                                      + ["--min-in-frame", str(a.min_in_frame)])
    mesh = trimesh.load(cfg.mesh, force="mesh")
    half, dims = mesh.extents / 2.0, B.DIMS
    shape, white = B.box_shape(half), B.appearance_fn(cfg)
    cfg.min_green = 0.0                                  # as run() does with YOLO
    square = dims[1] / dims[0] > 0.85
    syms3, syms4 = B.load_symmetries(cfg.symmetry)
    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                         symmetry_tfs=syms4, scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
                         debug=0, glctx=dr.RasterizeCudaContext())
    grid = est.rot_grid
    yolo = B.BoxYolo(cfg.yolo, cfg.yolo_conf, cfg.yolo_imgsz)

    import glob
    cap = glob.glob(os.path.join(ROOT, "data", "captures", "box_*", a.session))[0]
    src = B.Replay(cap)
    tel = os.path.join(ROOT, "data", "replays", f"flat_box_{a.session}{a.suffix}", "telemetry.jsonl")
    rows = [r for r in map(json.loads, open(tel))
            if r["valid"] and r.get("quality", {}).get("in_frame", 0) > 0.999]
    pick = [rows[int(i)] for i in np.linspace(0, len(rows) - 1, a.frames)]
    if a.only:
        pick = [r for r in pick if r["frame"] in a.only]
    dump = []

    def frame(i):
        src.order, src.pos = [i], 0
        return src.read()

    last = {}

    def register(fr):
        """(accepted, T, why) -- the runner's registration and checks, from scratch."""
        mask, det = B.detect_box_yolo(fr.bgr, fr.depth_m, fr.K, dims, cfg, yolo)
        last["geometry"] = det.get("plane") is not None and det.get("axis", -1) >= 0
        if mask is None:
            return False, None, "not detected: " + det["reason"]
        est.pose_last = None
        T, _, _ = B.register_box(est, grid, fr, mask, det, dims, cfg)
        if square:
            T_t, _, _ = B.turned_better(T, fr.K, fr.depth_m, dims, mask)
            T = T if T_t is None else T_t
        up = det["plane"][0] if det.get("plane") is not None else np.array([0.0, -1.0, 0.0])
        rgb = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2RGB)
        q = B.assess_box(T, fr.K, fr.depth_m, rgb, half, cfg, shape, white, need_outline=True,
                         up_cam=up)
        iou = B.yolo_iou(T, fr.K, fr.depth_m, half, mask, cfg)
        over = B.top_face_too_wide(T[:3, :3], mask, fr.depth_m, fr.K, dims, det, cfg.face_tol) \
            if q["ok"] else None                         # as run()'s register()
        if over is not None:
            return False, T, f"top face wider than the box ({over * 100:.1f} cm)"
        if not q["ok"]:
            return False, T, q["reason"]
        if iou < cfg.yolo_min_iou:
            return False, T, f"off YOLO's box (IoU {iou:.2f})"
        return True, T, "ok"

    def crop(fr, T, share, side):
        """The frame cut so `share` of T's silhouette stays in it."""
        H, W = fr.depth_m.shape
        C = (T[:3, :3] @ B.fp.box_corners(half).T + T[:3, 3:4]).T
        hull = cv2.convexHull(((C @ fr.K.T)[:, :2] / C[:, 2:3]).astype(np.float32))
        total = cv2.contourArea(hull)

        def kept(c):
            box = {"bottom": [[0, 0], [W, 0], [W, c], [0, c]],
                   "left": [[c, 0], [W, 0], [W, H], [c, H]],
                   "right": [[0, 0], [c, 0], [c, H], [0, H]]}[side]
            return cv2.intersectConvexConvex(hull, np.array(box, np.float32))[0] / total

        lo, hi = (0.0, float(H)) if side == "bottom" else (0.0, float(W))
        for _ in range(30):                              # the cut leaving `share`
            mid = 0.5 * (lo + hi)
            k = kept(mid)
            if side == "left":
                lo, hi = (mid, hi) if k > share else (lo, mid)
            else:
                lo, hi = (lo, mid) if k > share else (mid, hi)
        c = int(round(0.5 * (lo + hi)))
        K = fr.K.copy()
        if side == "bottom":
            b, d = fr.bgr[:c], fr.depth_m[:c]
        elif side == "left":
            b, d = fr.bgr[:, c:], fr.depth_m[:, c:]
            K[0, 2] -= c
        else:
            b, d = fr.bgr[:, :c], fr.depth_m[:, :c]
        if min(b.shape[:2]) < 64:
            return None
        return B.Frame(np.ascontiguousarray(b), np.ascontiguousarray(d), K, fr.t_capture, fr.index)

    def error(T, T_ref):
        dt = np.linalg.norm(T[:3, 3] - T_ref[:3, 3]) * 1000
        dr_ = min(np.degrees(B.fp.geodesic_angle(T[:3, :3] @ S @ T_ref[:3, :3].T)) for S in syms3)
        return dt, dr_

    refs = []
    for r in pick:
        fr = frame(r["frame"])
        ok, T, why = register(fr)
        if ok:
            refs.append((fr, T))
        print(f"[ref] frame {r['frame']}: " + (why if not ok else "registered") + (
            f", {error(T, np.array(r['T_cam_obj']))[0]:.1f} mm from the replay's pose" if ok else ""),
            flush=True)
    print(f"[ref] {len(refs)} of {len(pick)} frames registered whole")

    t0 = time.time()
    for complete in ((True,) if a.no_compare else (True, False)):
        cfg.no_complete = not complete
        print(f"\n== {'completed centres (complete_centres)' if complete else '--no-complete'}")
        for side in a.sides:
            for share in a.shares:
                res = []
                for fr, T_ref in refs:
                    c = crop(fr, T_ref, share, side)
                    if c is None:
                        continue
                    ok, T, why = register(c)
                    res.append((ok, why, *(error(T, T_ref) if ok else (np.nan, np.nan)),
                                last["geometry"]))
                    if ok and (res[-1][2] > a.wrong_mm or res[-1][3] > a.wrong_deg):
                        dump.append(dict(frame=fr.index, side=side, share=share, T=T.tolist(),
                                         T_ref=T_ref.tolist(), K=c.K.tolist(), H=int(c.depth_m.shape[0]),
                                         W=int(c.depth_m.shape[1]), complete=complete))
                    if a.verbose:
                        print(f"     frame {fr.index}: {'geometry' if last['geometry'] else 'own grid'}, "
                              + (f"accepted, {res[-1][2]:.1f} mm {res[-1][3]:.1f} deg" if ok else why))
                n = len(res)
                acc = [x for x in res if x[0]]
                det = sum(not x[1].startswith("not detected") for x in res)
                wrong = sum(x[2] > a.wrong_mm or x[3] > a.wrong_deg for x in acc)
                e = np.array([x[2] for x in acc]) if acc else np.array([np.nan])
                g = np.array([x[3] for x in acc]) if acc else np.array([np.nan])
                why = {}
                for x in res:
                    if not x[0]:
                        k = x[1].split(" (")[0].split(":")[0]
                        why[k] = why.get(k, 0) + 1
                geo = sum(x[4] for x in res)
                print(f"  {side:6s} {share:.0%} in frame: detected {det}/{n} (geometry {geo}), "
                      f"accepted {len(acc)}/{n}, wrong {wrong}; centre error median {np.nanmedian(e):.1f} p90 "
                      f"{np.nanpercentile(e, 90):.1f} mm, turn median {np.nanmedian(g):.1f} deg"
                      + (f"; refused: {why}" if why else ""), flush=True)
    print(f"\n[done] {time.time() - t0:.0f} s")
    if a.dump:
        json.dump(dump, open(a.dump, "w"))
        print(f"[dump] {len(dump)} wrong poses -> {a.dump}")


if __name__ == "__main__":
    main()
