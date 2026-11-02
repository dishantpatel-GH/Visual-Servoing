#!/usr/bin/env python3
"""
Do the published table edges move with the box? (fp_realsense_box.py, payload "table")

    ~/miniforge3/envs/tv/bin/python scripts/check_box_table_edges_follow.py <telemetry.jsonl> <capture dir> [step]

For published frames `step` apart (default 3), the camera's motion is measured
from the scene around the box: ORB features (the box masked out) matched
between the two frames, lifted with the depth, a rigid motion fitted by
RANSAC -- not the optical flow + PnP the tracker itself uses. The table did not move, so each
edge should move as the scene did; the box may not have. Over the pairs where
the box moved over 1.5 cm against the scene along an edge's outward
direction, it reports how far the edge moved against the scene, as a
fraction of the box's move: ~0 right (the edge stayed with the table), ~1
wrong (it rode with the box).
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ORB = None


def features(bgr, box_mask):
    """ORB features of the frame with the box (and a margin) left out."""
    global _ORB
    _ORB = _ORB or cv2.ORB_create(800)
    keep = cv2.dilate(box_mask.astype(np.uint8), np.ones((31, 31), np.uint8)) == 0
    kp, des = _ORB.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), keep.astype(np.uint8) * 255)
    return (np.array([k.pt for k in kp]), des) if des is not None and len(kp) >= 12 else None


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    Rm = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = Rm, cb - Rm @ ca
    return M


def camera_motion(fa, fb, da, db, K, lift, rng):
    """(M with X_b = M X_a) from matched ORB features, or None."""
    m = [x for x in cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(fa[1], fb[1]) if x.distance < 50]
    if len(m) < 12:
        return None
    A, oka = lift(fa[0][[x.queryIdx for x in m]], da, K)
    Bp, okb = lift(fb[0][[x.trainIdx for x in m]], db, K)
    A, Bp = A[oka & okb], Bp[oka & okb]
    if len(A) < 12:
        return None

    def inliers(M):
        return np.linalg.norm(A @ M[:3, :3].T + M[:3, 3] - Bp, axis=1) < 0.015 + 0.01 * Bp[:, 2]
    best, n_best = None, 0
    for _ in range(150):
        idx = rng.choice(len(A), 3, replace=False)
        inl = inliers(kabsch(A[idx], Bp[idx]))
        if inl.sum() > n_best:
            n_best, best = int(inl.sum()), inl
    if n_best < 12 or n_best < 0.35 * len(A):
        return None
    inl = inliers(kabsch(A[best], Bp[best]))
    return kabsch(A[inl], Bp[inl])


def main():
    tel, cap = sys.argv[1], sys.argv[2]
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    sys.path.insert(0, os.path.join(ROOT, "third_party", "FoundationPose"))
    argv, sys.argv = sys.argv, [sys.argv[0]]
    import fp_realsense_box as B
    sys.argv = argv
    half = B.DIMS / 2
    rows = {r["frame"]: r for r in map(json.loads, open(tel)) if r["valid"] and r.get("table")}
    rp = B.Replay(cap)
    rng = np.random.default_rng(0)
    cache = {}

    def feat(f):
        if f not in cache:
            rp.order, rp.pos = [f], 0
            fr = rp.read()
            T = np.array(rows[f]["T_cam_obj"])
            m = B.silhouette_mask(T, fr.K, half, fr.depth_m.shape[1], fr.depth_m.shape[0])
            cache.clear()
            cache[f] = (features(fr.bgr, m), fr.depth_m, fr.K)
        return cache[f]

    ratios, ex, all_ed, n_pairs, n_odo = [], [], [], 0, 0
    frames = sorted(rows)
    for f in frames:
        p = f - step
        if p not in rows:
            continue
        n_pairs += 1
        fa, da, K = feat(p)
        fb, db, _ = feat(f)
        cache[p] = (fa, da, K)
        if fa is None or fb is None:
            continue
        M = camera_motion(fa, fb, da, db, K, B._lift, rng)
        if M is None:
            continue
        n_odo += 1
        T, Tp = np.array(rows[f]["T_cam_obj"]), np.array(rows[p]["T_cam_obj"])
        box_rel = T[:3, 3] - (M[:3, :3] @ Tp[:3, 3] + M[:3, 3])
        for e in rows[f]["table"]["edges"]:
            o = np.array(e["outward"])
            for ep in rows[p]["table"]["edges"]:
                if o @ (M[:3, :3] @ np.array(ep["outward"])) > np.cos(np.deg2rad(10)):
                    b = float(box_rel @ o)
                    ed = float((np.array(e["p0"]) - (M[:3, :3] @ np.array(ep["p0"]) + M[:3, 3])) @ o)
                    all_ed.append(abs(ed))
                    if abs(b) > 0.015:
                        ratios.append(ed / b)
                        ex.append((f, e["seen"], round(b * 100, 1), round(ed * 100, 1)))
                    break
    a = np.array(all_ed or [np.nan]) * 1000
    print(f"{len(frames)} frames with the table published; {n_pairs} pairs {step} apart, "
          f"scene motion measured in {n_odo}; edges against the scene: moved median "
          f"{np.nanmedian(a):.1f} mm, p95 {np.nanpercentile(a, 95):.1f}, over 1 cm in "
          f"{np.mean(a > 10):.1%} of {len(all_ed)} readings")
    if not ratios:
        print("the box never moved over 1.5 cm against the scene with an edge published")
        return
    r = np.array(ratios)
    print(f"{len(r)} edge readings with the box moved > 1.5 cm against the scene: edge/box "
          f"median {np.median(r):+.2f} (p10 {np.percentile(r, 10):+.2f}, p90 {np.percentile(r, 90):+.2f}); "
          f"rode with the box (> half its move, its way) {np.mean(r > 0.5):.0%}, moved over half "
          f"as far the other way {np.mean(r < -0.5):.0%}")
    bad = [x for x, v in zip(ex, r) if v > 0.5]
    print("   rode with it (frame, seen, box cm, edge cm):", bad[:20])

if __name__ == "__main__":
    main()
