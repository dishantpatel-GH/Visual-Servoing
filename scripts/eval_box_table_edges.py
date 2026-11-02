#!/usr/bin/env python3
"""
Score the box tracker's table edges (fp_realsense_box.py, payload "table").

    ~/miniforge3/envs/tv/bin/python scripts/eval_box_table_edges.py <run dir> [name=capture dir ...]

<run dir>/<name>/telemetry.jsonl from --replay-out; the capture dir gives the
colour frames. Defaults: the six 2026-10-27 recordings and the four 2026-10-28 clips
(c145312 ...) under data/replays/table_eval/, those present.

Per recording:
  coverage   frames with a published pose / with the table published / with
             at least one edge; edges seen in the latest check vs held
  accuracy   for edges seen now and in view: where the strongest grey-level
             edge lies, along the edge's outward normal within 14 px of it
             (median, px; + = outward, off the table), and that in mm at the
             edge's depth. Independent of the depth the edge came from.
  stability  each edge in the box's frame (outward direction, offset from the
             box centre): its spread over the recording (std, mm). Meaningful
             only where the box stays put on the table: where it is moved
             (143717) the edges must stay with the table instead -- see
             scripts/check_box_table_edges_follow.py.
"""

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAP = os.path.join(ROOT, "data", "captures")
DEFAULT = {s: os.path.join(CAP, "box_20261027", f"session_20261027_{s}") for s in
           ("143432", "143508", "143534", "143634", "143659", "143717")}
for _c in ("145312", "145530", "145717", "145832"):
    DEFAULT["c" + _c] = os.path.join(CAP, "box_20261028", f"clip_20261028_{_c}", "raw")


def image_offset(gray, K, P0, P1, out, search=14):
    """Signed px from the edge to the strongest grey-level step across it (+ = outward)."""
    p = (K @ np.stack([P0, P1]).T).T
    if (p[:, 2] < 0.05).any():
        return []
    p = p[:, :2] / p[:, 2:]
    mid = (P0 + P1) / 2
    q = K @ (mid + 0.05 * out)
    pm = K @ mid
    v = p[1] - p[0]
    L = np.linalg.norm(v)
    if L < 20:
        return []
    v /= L
    nr = np.array([-v[1], v[0]])
    if (q[:2] / q[2] - pm[:2] / pm[2]) @ nr < 0:
        nr = -nr
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    H, W = gray.shape
    offs = []
    for s in np.linspace(0.1, 0.9, 15):
        c = p[0] + s * L * v
        if not (0 <= c[0] < W and 0 <= c[1] < H):
            continue
        best, bg = None, 0.0
        for o in range(-search, search + 1):
            x, y = int(round(c[0] + o * nr[0])), int(round(c[1] + o * nr[1]))
            if 0 <= x < W and 0 <= y < H:
                g = abs(gx[y, x] * nr[0] + gy[y, x] * nr[1])
                if g > bg:
                    bg, best = g, o
        if best is not None and bg > 40:
            offs.append(best)
    return offs


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "replays", "table_eval")
    pairs = dict(a.split("=", 1) for a in sys.argv[2:]) or DEFAULT
    sys.path.insert(0, os.path.join(ROOT, "third_party", "FoundationPose"))
    argv, sys.argv = sys.argv, [sys.argv[0]]
    import fp_realsense_box as B
    sys.argv = argv
    for name, cap in pairs.items():
        p = os.path.join(run, name, "telemetry.jsonl")
        if not os.path.exists(p):
            continue
        rows = [json.loads(line) for line in open(p)]
        rp = B.Replay(cap)
        n_valid = n_table = n_edge = n_seen = n_held = 0
        offs, offs_mm, clusters = [], [], []
        for k, r in enumerate(rows):
            if not r["valid"]:
                continue
            n_valid += 1
            tb = r.get("table")
            if not tb:
                continue
            n_table += 1
            n_edge += bool(tb["edges"])
            T = np.array(r["T_cam_obj"])
            for e in tb["edges"]:
                n_seen += e["seen"]
                n_held += not e["seen"]
                P0, P1, out = np.array(e["p0"]), np.array(e["p1"]), np.array(e["outward"])
                o_b = T[:3, :3].T @ out
                off = float(((P0 + P1) / 2 - T[:3, 3]) @ out)
                for c in clusters:
                    if c["dir"] @ o_b > np.cos(np.deg2rad(15)):
                        c["offs"].append(off)
                        break
                else:
                    clusters.append(dict(dir=o_b, offs=[off]))
                if e["seen"] and k % 5 == 0:
                    rp.order, rp.pos = [r["frame"]], 0
                    fr = rp.read()
                    g = cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                    o = image_offset(g, fr.K, P0, P1, out)
                    z = float((P0[2] + P1[2]) / 2)
                    offs += o
                    offs_mm += [v * z / fr.K[0, 0] * 1000 for v in o]
        o = np.array(offs or [np.nan])
        om = np.array(offs_mm or [np.nan])
        cl = sorted(clusters, key=lambda c: -len(c["offs"]))[:4]
        print(f"{name}: pose in {n_valid} frames; table published in {n_table}, with an edge in "
              f"{n_edge} ({n_edge / max(n_valid, 1):.0%}); edges seen now {n_seen}, held {n_held}")
        print(f"   accuracy: image edge {np.nanmedian(o):+.1f} px from the edge (p10 "
              f"{np.nanpercentile(o, 10):+.0f}, p90 {np.nanpercentile(o, 90):+.0f}), "
              f"{np.nanmedian(om):+.1f} mm; stability in the box frame: "
              + ", ".join(f"{len(c['offs'])} frames {np.median(c['offs']) * 100:.1f} cm "
                          f"+- {np.std(c['offs']) * 1000:.1f} mm" for c in cl))


if __name__ == "__main__":
    main()
