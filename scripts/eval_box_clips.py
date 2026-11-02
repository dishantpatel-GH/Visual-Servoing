#!/usr/bin/env python3
"""
Score box-tracker runs on the 2026-10-28 clips against their SAM2 labels.

    ~/miniforge3/envs/tv/bin/python scripts/eval_box_clips.py <run dir> [clip ...]

<run dir> holds <clip>/telemetry.jsonl, as fp_realsense_box.py --replay-out
writes them (data/replays/clips_yolo_heldout/), or the live recordings'
telemetry (it reads `clip_frame` when present, else `frame`). Labels are
data/box_yolo_sam/<clip>/ (perception/train_box_yolo.py sam), on every 2nd frame.

Per clip: frames with the box in view (SAM2 mask), how many got a published
pose, that pose's IoU with the mask (its silhouette less what is in front of
the box -- fp_realsense_box.yolo_iou), poses under 0.7 ("misplaced") by frame
range, and poses published where SAM2 saw no box.
"""

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "perception"))
import train_box_yolo as T            # noqa: E402

CLIPS = ("clip_20261028_145312", "clip_20261028_145530", "clip_20261028_145717",
         "clip_20261028_145832")
RAW = os.path.join(ROOT, "data", "captures", "box_20261028")    # hard links of ~/Videos/...


def main():
    run = sys.argv[1]
    clips = sys.argv[2:] or CLIPS
    B = T.box_lib()
    cfg = B.build_parser().parse_args([])
    for clip in clips:
        p = os.path.join(run, clip, "telemetry.jsonl")
        if not os.path.exists(p):
            print(f"{clip}: no telemetry in {run}")
            continue
        tel = {}
        for line in open(p):
            r = json.loads(line)
            tel[r.get("clip_frame", r["frame"])] = r
        st = {int(k): v for k, v in json.load(open(os.path.join(T.SAM_OUT, clip, "status.json"))).items()
              if not k.startswith("_")}
        rp = B.Replay(os.path.join(RAW, clip, "raw"))
        n_box = n_pub = n_empty_pub = 0
        ious, bad = [], []
        for f, s in sorted(st.items()):
            r = tel.get(f)
            if r is None:
                continue
            if s == "empty":
                n_empty_pub += r["valid"]
                continue
            if s not in ("agree", "key", "single"):
                continue
            n_box += 1
            if not r["valid"]:
                continue
            n_pub += 1
            rp.order, rp.pos = [f], 0
            fr = rp.read()
            sam = cv2.imread(os.path.join(T.SAM_OUT, clip, f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
            iou = B.yolo_iou(np.array(r["T_cam_obj"]), fr.K, fr.depth_m, T.HALF, sam, cfg)
            ious.append(iou)
            if iou < 0.7:
                bad.append(f)
        ious = np.array(ious) if ious else np.array([np.nan])
        runs = []
        for f in bad:
            if runs and f - runs[-1][1] <= 6:
                runs[-1][1] = f
            else:
                runs.append([f, f])
        print(f"{clip}: box in view {n_box} frames; pose published in {n_pub} "
              f"({n_pub / max(n_box, 1):.0%}); IoU with SAM2 median {np.nanmedian(ious):.2f} "
              f"p5 {np.nanpercentile(ious, 5):.2f}; misplaced (IoU < 0.7) {len(bad)} {runs[:12]}; "
              f"published with no box {n_empty_pub}")


if __name__ == "__main__":
    main()
