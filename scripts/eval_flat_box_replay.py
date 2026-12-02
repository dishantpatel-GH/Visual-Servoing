#!/usr/bin/env python3
"""
Score flat-box tracker replays (fp_realsense_flat_box.py --replay) against the
SAM2 labels of the 2026-11-17 captures (perception/train_flat_box_yolo.py sam).

    ~/miniforge3/envs/tv/bin/python scripts/eval_flat_box_replay.py [session ...]

Reads data/replays/flat_box_<session>[_yolo]/telemetry.jsonl (--suffix, default
"_yolo") and data/flat_box_sam/<session>/. Per session, on every 2nd frame:
  - the box in view (labelled): how often a pose was published; its visible
    outline's IoU with the label (fp_realsense_box.yolo_iou); poses under 0.7
    ("misplaced"), by frame range
  - no box in view (both SAM2 passes empty): poses published anyway
  - lying flat (the pose's Z within 15 deg of up): is its X the long side?
    The top face fitted as a rectangle on the depth inside the label; counted
    only where it reads as the whole face (24.5-27.2 x 27.5-29.7 cm -- a hand on
    the box makes it bigger) and its sides differ by 1.2 cm or more.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAM = os.path.join(ROOT, "data", "flat_box_sam")
SESSIONS = ("session_20261117_145244", "session_20261117_145741", "session_20261117_145920",
            "session_20261127_152123")


def capture_dir(sess):
    """data/captures/box_<day>/<session>, whichever day holds it."""
    import glob
    hits = glob.glob(os.path.join(ROOT, "data", "captures", "box_*", sess))
    if not hits:
        raise SystemExit(f"no capture folder for {sess}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", default=list(SESSIONS))
    ap.add_argument("--suffix", default="_yolo", help="replay folder suffix ('' for depth-only runs)")
    ap.add_argument("--from-frame", type=int, default=0, help="score frames from this one on")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(ROOT, "third_party", "FoundationPose"))
    argv, sys.argv = sys.argv, [sys.argv[0]]
    import fp_realsense_flat_box  # noqa: F401  (gives the box runner the flat box)
    import fp_realsense_box as B
    cfg = B.build_parser().parse_args([])
    sys.argv = argv
    half = B.DIMS / 2
    for sess in a.sessions:
        tel = os.path.join(ROOT, "data", "replays", f"flat_box_{sess}{a.suffix}", "telemetry.jsonl")
        if not os.path.exists(tel):
            print(f"{sess}: no replay at {tel}")
            continue
        rows = {r["frame"]: r for r in map(json.loads, open(tel))}
        st = {int(k): v for k, v in json.load(open(os.path.join(SAM, sess, "status.json"))).items()
              if not k.startswith("_")}
        rp = B.Replay(capture_dir(sess))
        n_box = n_pub = n_empty = n_empty_pub = 0
        ious, bad, spans = [], [], []
        cut = dict(n=0, pub=0, bad=0, inframe=[])    # the box running off the image
        for f, s in sorted(st.items()):
            r = rows.get(f)
            if r is None or f < a.from_frame:
                continue
            if s == "empty":
                n_empty += 1
                n_empty_pub += r["valid"]
                continue
            if s not in ("key", "agree", "single"):
                continue
            n_box += 1
            lab = cv2.imread(os.path.join(SAM, sess, f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
            is_cut = bool(lab[:2].any() or lab[-2:].any() or lab[:, :2].any() or lab[:, -2:].any())
            cut["n"] += is_cut
            if not r["valid"]:
                continue
            n_pub += 1
            cut["pub"] += is_cut
            rp.order, rp.pos = [f], 0
            fr = rp.read()
            T = np.array(r["T_cam_obj"])
            iou = B.yolo_iou(T, fr.K, fr.depth_m, half, lab, cfg)
            ious.append(iou)
            if iou < 0.7:
                bad.append(f)
            if is_cut:
                cut["bad"] += iou < 0.7
                cut["inframe"].append(r.get("quality", {}).get("in_frame", np.nan))
            up = np.array(r["up_cam"])
            if abs(T[:3, 2] @ up) < np.cos(np.deg2rad(15)):
                continue                                 # not lying flat
            if is_cut:
                continue                                 # the top face may run off the image
            P = B.back_project(fr.depth_m, fr.K)[(lab > 0) & (fr.depth_m > 0.1) & (fr.depth_m < 2.5)]
            top = P[(P - T[:3, 3]) @ up > 0.03]          # the top face
            if len(top) < 400:
                continue
            e1 = np.cross(up, [1.0, 0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(up, e1)
            Y = np.stack([(top - T[:3, 3]) @ e1, (top - T[:3, 3]) @ e2], 1).astype(np.float32)
            (_, (w, l), ang) = cv2.minAreaRect(Y)
            # only a clean read of the whole top face (a hand on it, or a label running
            # onto the background, makes it bigger), and only where the sides differ
            if not (0.245 < min(w, l) < 0.272 and 0.275 < max(w, l) < 0.297) or abs(w - l) < 0.012:
                continue
            th = np.deg2rad(ang) + (0 if w >= l else np.pi / 2)
            long_dir = np.cos(th) * e1 + np.sin(th) * e2
            x = T[:3, 0] - (T[:3, 0] @ up) * up
            x /= np.linalg.norm(x)
            spans.append((f, abs(x @ long_dir) > np.cos(np.deg2rad(45)), max(w, l), min(w, l)))
        iou = np.array(ious or [np.nan])
        runs = []
        for f in bad:
            if runs and f - runs[-1][1] <= 6:
                runs[-1][1] = f
            else:
                runs.append([f, f])
        print(f"{sess}: box in view {n_box} frames, pose published in {n_pub} ({n_pub / max(n_box, 1):.0%}); "
              f"outline IoU with the label median {np.nanmedian(iou):.2f}, p5 {np.nanpercentile(iou, 5):.2f}; "
              f"misplaced (< 0.7) {len(bad)} {runs[:10]}; no box in view {n_empty} frames, a pose "
              f"published in {n_empty_pub}")
        if cut["n"]:
            fr_ = np.array(cut["inframe"] or [np.nan])
            bins = [(0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)]
            print(f"   the box cut off by the image edge in {cut['n']} of them: a pose in {cut['pub']} "
                  f"({cut['pub'] / cut['n']:.0%}), misplaced {cut['bad']}; share of the box in frame "
                  f"for those poses: " + ", ".join(
                      f"{lo:.0%}-{min(hi, 1):.0%}: {int(((fr_ >= lo) & (fr_ < hi)).sum())}" for lo, hi in bins))
        if spans:
            sw = [(f, round(L * 100, 1), round(Sh * 100, 1)) for f, ok, L, Sh in spans if not ok]
            print(f"   lying flat, top face read cleanly in {len(spans)} poses: X along its long side in "
                  f"{len(spans) - len(sw)}, along the short side (long sides swapped) in {len(sw)}"
                  + (f": {sw[:10]}" if sw else ""))

if __name__ == "__main__":
    main()
